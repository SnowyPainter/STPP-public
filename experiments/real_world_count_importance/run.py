"""Measure real-world decision impact of history-conditional count errors."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
PSD_ROOT = ROOT / "external" / "point-set-diffusion-official"
EVENTFLOW_ROOT = ROOT / "external" / "eventflow-official"
sys.path[:0] = [str(ROOT), str(PSD_ROOT), str(EVENTFLOW_ROOT)]

from experiments.conditional_count_shrinkage.psd_compat import patch_empty_attention_assertion  # noqa: E402
from experiments.conditional_count_shrinkage.run import (  # noqa: E402
    BOUNDS,
    PSDBatch,
    build_psd,
    psd_loss,
    psd_sequence,
    set_seed,
)
from nn.transformer import make_model  # noqa: E402
from models.operators.boundary_state import fit_eventflow_activity_center  # noqa: E402

patch_empty_attention_assertion()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_sequences(dataset_cfg: dict, split: str) -> list[np.ndarray]:
    path = ROOT / dataset_cfg["path"]
    horizon = float(dataset_cfg["horizon"])
    if dataset_cfg["source"] == "parquet_magnitude":
        frame = pd.read_parquet(path, columns=["split", "seq_id", "t", "magnitude"])
        split_name = "valid" if split == "val" else split
        frame = frame[(frame["split"] == split_name) &
                      (frame["magnitude"] >= float(dataset_cfg["minimum_magnitude"]))]
        raw = [group["t"].to_numpy()[:, None] for _, group in frame.groupby("seq_id", sort=True)]
    elif dataset_cfg["source"] == "parquet_fixed_event_type":
        frame = pd.read_parquet(path, columns=["split", "seq_id", "t", "event_type"])
        split_name = "valid" if split == "val" else split
        frame = frame[frame["split"] == split_name]
        durations = frame.groupby("seq_id")["t"].max()
        eligible = durations[durations >= horizon].index
        frame = frame[(frame["seq_id"].isin(eligible)) &
                      (frame["event_type"] == dataset_cfg["event_type"])]
        raw = [group["t"].to_numpy()[:, None] for _, group in frame.groupby("seq_id", sort=True)]
    else:
        with (path / f"data_{split}.pkl").open("rb") as handle:
            raw = pickle.load(handle)
    sequences = []
    for record in raw:
        times = np.asarray(record, dtype=np.float32)[:, 0]
        times = times[(times >= 0) & (times <= horizon)] / horizon
        if len(times) >= 2:
            sequences.append(np.sort(times.astype(np.float32)))
    return sequences


def make_cases(sequences: list[np.ndarray], cutoff: float) -> list[dict]:
    cases = []
    recent_start = cutoff / 2
    for index, times in enumerate(sequences):
        history = times[times < cutoff]
        future = times[times >= cutoff]
        if not len(history):
            continue
        cases.append({
            "case": index,
            "full": times,
            "history": history,
            "future": future,
            "future_count": int(len(future)),
            "history_count": int(len(history)),
            "recent_count": int(np.sum(history >= recent_start)),
        })
    return cases


def validation_psd(model, cases, cfg, device, n_max):
    batch_size = int(cfg["training"]["batch_size"])
    values = []
    for start in range(0, len(cases), batch_size):
        chunk = [(case["history"], case["future"]) for case in cases[start:start + batch_size]]
        values.append(float(psd_loss(model, chunk, device, n_max)))
    return float(np.mean(values))


def train_psd(train, validation, cfg, checkpoint, seed, device):
    counts = np.array([len(case["full"]) for case in train])
    n_max = max(int(counts.max()), int(math.ceil(counts.mean() * 2)))
    set_seed(seed)
    model = build_psd(cfg, float(counts.mean()), n_max, device)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        return model.eval(), saved["summary"]
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    order = np.arange(len(train)); cursor = 0; best = float("inf"); stale = 0; best_state = None; trace = []
    for step in range(1, int(cfg["training"]["max_steps"]) + 1):
        batch_size = int(cfg["training"]["batch_size"])
        if cursor + batch_size > len(order):
            rng.shuffle(order); cursor = 0
        selected = order[cursor:cursor + batch_size]; cursor += batch_size
        chunk = [(train[i]["history"], train[i]["future"]) for i in selected]
        optimizer.zero_grad(set_to_none=True)
        loss = psd_loss(model, chunk, device, n_max)
        loss.backward(); torch.nn.utils.clip_grad_value_(model.parameters(), 2.0); optimizer.step()
        if step % int(cfg["training"]["validate_every"]) == 0:
            set_seed(900000 + seed)
            score = validation_psd(model, validation[:256], cfg, device, n_max)
            trace.append({"step": step, "loss": score})
            print(f"psd step={step} val={score:.6f}", flush=True)
            if score < best - float(cfg["training"]["min_delta"]):
                best = score; stale = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            if stale >= int(cfg["training"]["patience"]):
                break
            model.train()
    model.load_state_dict(best_state); model.eval()
    summary = {"seed": seed, "steps": trace[-1]["step"], "best_validation_loss": best, "n_max": n_max}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "summary": summary}, checkpoint)
    return model, summary


def pad_histories(histories, device):
    width = max(map(len, histories))
    values = torch.zeros(len(histories), width, device=device)
    mask = torch.zeros(len(histories), width, dtype=torch.bool, device=device)
    for row, history in enumerate(histories):
        values[row, :len(history)] = torch.as_tensor(history, device=device)
        mask[row, :len(history)] = True
    return values, mask


def count_logits(model, histories, cutoff, device):
    values, mask = pad_histories(histories, device)
    normalized = values * 2 - 1
    split = torch.full((len(histories),), cutoff * 2 - 1, device=device)
    return model.point_logits(normalized * mask, mask, split)


def train_eventflow(train, validation, cfg, checkpoint, seed, device):
    training_cutoffs = cfg.get("training_cutoffs")
    if training_cutoffs:
        earliest = min(float(value) for value in training_cutoffs)
        n_max = max(int(np.sum(case["full"] >= earliest)) for case in train + validation)
    else:
        n_max = max(case["future_count"] for case in train + validation)
    ecfg = cfg["eventflow"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    _, model = make_model(N=int(ecfg["layers"]), d_model=int(ecfg["d_model"]), d_ff=int(ecfg["d_ff"]),
                          h=int(ecfg["heads"]), dropout=float(ecfg["dropout"]), n_max=n_max)
    model = model.to(device)
    fit_eventflow_activity_center(
        model,
        [case["history"] * 2 - 1 for case in train],
        float(cfg["cutoff"]) * 2 - 1,
        device,
    )
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        return model.eval(), saved["summary"]
    optimizer = torch.optim.Adam(model.parameters(), lr=float(ecfg["learning_rate"]))
    rng = np.random.default_rng(seed); order = np.arange(len(train)); cursor = 0
    best = float("inf"); stale = 0; best_state = None; trace = []
    for step in range(1, int(ecfg["max_steps"]) + 1):
        batch_size = int(ecfg["batch_size"])
        if cursor + batch_size > len(order):
            rng.shuffle(order); cursor = 0
        chunk = [train[i] for i in order[cursor:cursor + batch_size]]; cursor += batch_size
        if training_cutoffs:
            selected_cutoffs = rng.choice(
                training_cutoffs, size=len(chunk), replace=True
            ).astype(np.float32)
            selected_histories = [
                case["full"][case["full"] < cutoff]
                for case, cutoff in zip(chunk, selected_cutoffs)
            ]
            target_values = [
                int(np.sum(case["full"] >= cutoff))
                for case, cutoff in zip(chunk, selected_cutoffs)
            ]
        else:
            selected_cutoffs = np.full(len(chunk), cfg["cutoff"], dtype=np.float32)
            selected_histories = [case["history"] for case in chunk]
            target_values = [case["future_count"] for case in chunk]
        target = torch.tensor(target_values, device=device)
        history, mask = pad_histories(selected_histories, device)
        history = history * 2 - 1
        optimizer.zero_grad(set_to_none=True)
        cutoff_tensor = torch.as_tensor(selected_cutoffs * 2 - 1, device=device)
        loss = model.loss(history * mask, mask, cutoff_tensor, target)
        loss.backward(); optimizer.step()
        if step % int(ecfg["validate_every"]) == 0:
            model.eval(); scores = []
            with torch.no_grad():
                for start in range(0, min(len(validation), 512), batch_size):
                    group = validation[start:start + batch_size]
                    out = count_logits(model, [case["history"] for case in group], cfg["cutoff"], device)
                    truth = torch.tensor([case["future_count"] for case in group], device=device)
                    scores.append(float(model.bceloss(out, torch.nn.functional.one_hot(truth, model.n_max + 1).float())))
            score = float(np.mean(scores)); trace.append({"step": step, "loss": score})
            print(f"eventflow step={step} val={score:.6f}", flush=True)
            if score < best - float(ecfg["min_delta"]):
                best = score; stale = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            if stale >= int(ecfg["patience"]):
                break
            model.train()
    model.load_state_dict(best_state); model.eval()
    summary = {"seed": seed, "steps": trace[-1]["step"], "best_validation_loss": best, "n_max": n_max}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "summary": summary}, checkpoint)
    return model, summary


@torch.no_grad()
def predict_psd(model, cases, cfg, seed, device):
    predictions = []
    number = int(cfg["evaluation"]["model_samples"])
    history_batch = int(cfg["evaluation"].get("history_batch", 1))
    for start in range(0, len(cases), history_batch):
        group = cases[start:start + history_batch]
        sequences = [psd_sequence(case["history"], 1.0) for case in group for _ in range(number)]
        condition = PSDBatch.from_sequence_list(sequences).to(device)
        total = len(sequences)
        set_seed(500000 + seed * 1000 + start)
        _, sample = model.conditional_generation(
            condition,
            torch.full((total, 1), 2 * cfg["cutoff"] - 1, device=device),
            torch.ones((total, 1), device=device),
        )
        counts = np.array([len(points) for points in sample.to_point_list()])
        for offset, case in enumerate(group):
            case_counts = counts[offset * number:(offset + 1) * number].astype(int)
            predictions.append(case_counts)
            print(f"eval psd case={start + offset} observed={case['future_count']} mean={case_counts.mean():.2f}", flush=True)
    return predictions


@torch.no_grad()
def predict_eventflow(model, cases, cfg, seed, device):
    predictions = []
    for start in range(0, len(cases), 64):
        group = cases[start:start + 64]
        out = count_logits(model, [case["history"] for case in group], cfg["cutoff"], device)
        probs = torch.softmax(out, dim=-1)
        for offset, probability in enumerate(probs):
            generator = torch.Generator(device=device).manual_seed(600000 + seed * 1000 + start + offset)
            sample = torch.multinomial(probability, int(cfg["evaluation"]["model_samples"]), replacement=True,
                                       generator=generator).cpu().numpy()
            predictions.append(sample.astype(int))
    return predictions


def assign_activity_bins(train, test, number):
    edges = np.quantile([case["recent_count"] for case in train], np.linspace(0, 1, number + 1))
    edges = np.unique(edges)
    return np.clip(np.digitize([case["recent_count"] for case in test], edges[1:-1], right=True), 0, len(edges) - 2)


def evaluate(dataset, model_name, train, test, samples, cfg, seed, out):
    observed = np.array([case["future_count"] for case in test])
    predicted_mean = np.array([sample.mean() for sample in samples])
    case_rows = []
    for case, sample, mean in zip(test, samples, predicted_mean):
        case_rows.append({"dataset": dataset, "model": model_name, "seed": seed, "case": case["case"],
                          "history_count": case["history_count"], "recent_count": case["recent_count"],
                          "observed_count": case["future_count"], "predicted_mean": mean,
                          "predicted_variance": sample.var()})
    write_csv(out / f"{model_name}_seed{seed}_cases.csv", case_rows)

    bins = assign_activity_bins(train, test, int(cfg["evaluation"]["activity_bins"]))
    calibration = []
    for activity_bin in sorted(set(bins)):
        selected = bins == activity_bin
        calibration.append({"dataset": dataset, "model": model_name, "seed": seed, "activity_bin": activity_bin,
                            "cases": int(selected.sum()), "recent_count_mean": np.mean([test[i]["recent_count"] for i in np.flatnonzero(selected)]),
                            "observed_mean": observed[selected].mean(), "predicted_mean": predicted_mean[selected].mean()})
    write_csv(out / f"{model_name}_seed{seed}_activity_calibration.csv", calibration)
    bin_observed = np.array([row["observed_mean"] for row in calibration])
    bin_predicted = np.array([row["predicted_mean"] for row in calibration])
    if len(calibration) >= 2 and np.std(bin_observed) > 0:
        activity_slope, activity_intercept = np.polyfit(bin_observed, bin_predicted, 1)
    else:
        activity_slope, activity_intercept = float("nan"), float("nan")

    decision = cfg.get("decision", "capacity" if dataset == "citibike" else "alert")
    if decision in {"aftershock_alert", "next_day_surge_alert", "alert"}:
        train_future = np.array([case["future_count"] for case in train])
        alarm_rows = []
        for quantile in cfg["evaluation"]["exceedance_quantiles"]:
            threshold = int(np.quantile(train_future, quantile, method="higher"))
            labels = observed >= threshold
            probabilities = np.array([(sample >= threshold).mean() for sample in samples])
            for alert_fraction in cfg["evaluation"]["alert_fractions"]:
                budget = max(1, int(math.ceil(len(test) * alert_fraction)))
                alerted = np.argsort(-probabilities)[:budget]
                hits = labels[alerted].sum(); positives = labels.sum()
                alarm_rows.append({"dataset": dataset, "decision": decision,
                                   "model": model_name, "seed": seed,
                                   "train_quantile": quantile, "count_threshold": threshold,
                                   "alert_fraction": alert_fraction,
                                   "positive_windows": int(positives),
                                   "miss_rate": 1 - hits / max(positives, 1),
                                   "false_alert_rate": 1 - hits / budget,
                                   "brier": np.mean((probabilities - labels.astype(float)) ** 2)})
        write_csv(out / f"{model_name}_seed{seed}_alarm_curve.csv", alarm_rows)

    if decision == "capacity":
        capacity_rows = []
        for underage in cfg["evaluation"]["underage_costs"]:
            target_quantile = underage / (underage + 1.0)
            capacity = np.array([np.quantile(sample, target_quantile, method="higher") for sample in samples])
            loss = underage * np.maximum(observed - capacity, 0) + np.maximum(capacity - observed, 0)
            capacity_rows.append({"dataset": dataset, "decision": decision,
                                  "model": model_name, "seed": seed,
                                  "underage_cost": underage, "overage_cost": 1.0,
                                  "target_quantile": target_quantile,
                                  "mean_capacity": capacity.mean(), "mean_loss": loss.mean(),
                                  "shortage_rate": np.mean(observed > capacity),
                                  "excess_rate": np.mean(observed < capacity)})
        write_csv(out / f"{model_name}_seed{seed}_capacity.csv", capacity_rows)

    return {"dataset": dataset, "model": model_name, "seed": seed, "cases": len(test),
            "observed_mean": observed.mean(), "predicted_mean": predicted_mean.mean(),
            "activity_bin_slope": activity_slope, "activity_bin_intercept": activity_intercept,
            "count_mae": np.mean(np.abs(predicted_mean - observed))}


def baseline_samples(train, test, number, seed):
    """Training-only marginal and nearest-history empirical forecasts."""
    rng = np.random.default_rng(seed)
    train_counts = np.array([case["future_count"] for case in train])
    marginal = [rng.choice(train_counts, size=number, replace=True) for _ in test]
    features = np.array([[case["history_count"], case["recent_count"]] for case in train], dtype=float)
    center = features.mean(0); scale = np.maximum(features.std(0), 1.0)
    features = (features - center) / scale
    neighbors = max(25, int(round(math.sqrt(len(train)))))
    conditional = []
    for case in test:
        query = (np.array([case["history_count"], case["recent_count"]]) - center) / scale
        distance = np.sum((features - query) ** 2, axis=1)
        nearest = np.argpartition(distance, min(neighbors, len(train) - 1))[:neighbors]
        conditional.append(rng.choice(train_counts[nearest], size=number, replace=True))
    return {"marginal_baseline": marginal, "history_knn_baseline": conditional}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset", choices=["earthquake", "citibike", "starcraft"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", choices=["psd", "eventflow"])
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    dcfg = cfg["datasets"][args.dataset]
    cfg["decision"] = dcfg.get("decision", "capacity" if args.dataset == "citibike" else "alert")
    cfg["training"].update(dcfg.get("training", {}))
    cfg["eventflow"].update(dcfg.get("eventflow", {}))
    cfg["cutoff"] = float(dcfg["cutoff"]) / float(dcfg["horizon"])
    cfg["evaluation"] = cfg["evaluation"]
    train = make_cases(load_sequences(dcfg, "train"), cfg["cutoff"])
    validation = make_cases(load_sequences(dcfg, "val"), cfg["cutoff"])
    test = make_cases(load_sequences(dcfg, "test"), cfg["cutoff"])
    device = torch.device("cuda" if cfg["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    out = ROOT / cfg["output_dir"] / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    models = [args.model] if args.model else ["psd", "eventflow"]
    summaries = []
    for baseline_name, samples in baseline_samples(train, test, int(cfg["evaluation"]["model_samples"]),
                                                    700000 + args.seed).items():
        summaries.append(evaluate(args.dataset, baseline_name, train, test, samples, cfg, args.seed, out))
    for model_name in models:
        checkpoint = out / "checkpoints" / f"{model_name}_seed{args.seed}.pt"
        if model_name == "psd":
            model, training = train_psd(train, validation, cfg, checkpoint, args.seed, device)
            samples = predict_psd(model, test, cfg, args.seed, device)
        else:
            model, training = train_eventflow(train, validation, cfg, checkpoint, args.seed, device)
            samples = predict_eventflow(model, test, cfg, args.seed, device)
        summary = evaluate(args.dataset, model_name, train, test, samples, cfg, args.seed, out)
        summary.update({f"training_{key}": value for key, value in training.items()})
        summaries.append(summary)
    write_csv(out / f"summary_seed{args.seed}.csv", summaries)
    (out / f"protocol_seed{args.seed}.json").write_text(json.dumps({"dataset": args.dataset,
        "train_cases": len(train), "validation_cases": len(validation), "test_cases": len(test),
        "cutoff_fraction": cfg["cutoff"], "config": cfg["evaluation"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
