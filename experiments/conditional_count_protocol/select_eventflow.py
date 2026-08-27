"""Compare EventFlow checkpoint selection by native, marginal, and conditional scores."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.real_world_count_importance import run as rw  # noqa: E402


def distribution_metrics(model, cases, cutoff, device):
    probabilities, all_logits, observed = [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(cases), 128):
            group = cases[start:start + 128]
            logits = rw.count_logits(model, [case["history"] for case in group], cutoff, device)
            all_logits.append(logits.cpu().numpy())
            probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
            observed.extend(case["future_count"] for case in group)
    probabilities = np.concatenate(probabilities)
    all_logits = np.concatenate(all_logits)
    observed = np.asarray(observed, dtype=int)
    support = np.arange(probabilities.shape[1])
    cdf = np.cumsum(probabilities, axis=1)
    outcomes = observed[:, None] <= support[None, :]
    hc_crps = float(np.mean(np.sum((cdf - outcomes) ** 2, axis=1)))
    marginal_cdf = probabilities.mean(0).cumsum()
    marginal_crps = float(np.mean(np.sum((marginal_cdf[None, :] - outcomes) ** 2, axis=1)))
    targets = np.eye(probabilities.shape[1], dtype=np.float32)[observed]
    native = float(np.mean(np.maximum(all_logits, 0) - all_logits * targets +
                           np.log1p(np.exp(-np.abs(all_logits)))))
    return {"native_loss": native, "marginal_crps": marginal_crps,
            "hc_crps": hc_crps}, probabilities, observed


def test_metrics(probabilities, observed, costs):
    support = np.arange(probabilities.shape[1])
    result = {"count_mae": float(np.mean(np.abs(probabilities @ support - observed)))}
    cdf = probabilities.cumsum(1)
    for underage in costs:
        target = float(underage) / (float(underage) + 1.0)
        capacity = np.argmax(cdf >= target, axis=1)
        loss = float(underage) * np.maximum(observed - capacity, 0) + np.maximum(capacity - observed, 0)
        result[f"capacity_loss_u{float(underage):g}"] = float(loss.mean())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    protocol = yaml.safe_load(args.config.read_text())
    source = yaml.safe_load((ROOT / protocol["source_config"]).read_text())
    dcfg = source["datasets"]["citibike"]
    cutoff = float(dcfg["cutoff"]) / float(dcfg["horizon"])
    train = rw.make_cases(rw.load_sequences(dcfg, "train"), cutoff)
    validation = rw.make_cases(rw.load_sequences(dcfg, "val"), cutoff)
    test = rw.make_cases(rw.load_sequences(dcfg, "test"), cutoff)
    ecfg = dict(source["eventflow"])
    ecfg.update(dcfg.get("eventflow", {}))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    n_max = max(case["future_count"] for case in train + validation)
    _, model = rw.make_model(N=int(ecfg["layers"]), d_model=int(ecfg["d_model"]),
                             d_ff=int(ecfg["d_ff"]), h=int(ecfg["heads"]),
                             dropout=float(ecfg["dropout"]), n_max=n_max)
    model = model.to(device)
    rw.fit_eventflow_activity_center(
        model, [case["history"] * 2 - 1 for case in train], cutoff * 2 - 1, device
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(ecfg["learning_rate"]))
    rng = np.random.default_rng(args.seed)
    order = np.arange(len(train)); cursor = 0; stale = 0
    best_native = float("inf"); best_states = {}; best_steps = {}; trace = []
    criteria = ["native_loss", "marginal_crps", "hc_crps"]

    for step in range(1, int(ecfg["max_steps"]) + 1):
        batch_size = int(ecfg["batch_size"])
        if cursor + batch_size > len(order):
            rng.shuffle(order); cursor = 0
        group = [train[index] for index in order[cursor:cursor + batch_size]]
        cursor += batch_size
        history, mask = rw.pad_histories([case["history"] for case in group], device)
        target = torch.tensor([case["future_count"] for case in group], device=device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        logits = rw.count_logits(model, [case["history"] for case in group], cutoff, device)
        loss = model.bceloss(logits, F.one_hot(target, model.n_max + 1).float())
        loss.backward(); optimizer.step()
        if step % int(ecfg["validate_every"]) != 0:
            continue
        metrics, _, _ = distribution_metrics(model, validation, cutoff, device)
        trace.append({"step": step, **metrics})
        print(f"seed={args.seed} step={step} " + " ".join(f"{key}={value:.5f}" for key, value in metrics.items()), flush=True)
        for criterion in criteria:
            if criterion not in best_steps or metrics[criterion] < trace[best_steps[criterion]][criterion]:
                best_steps[criterion] = len(trace) - 1
                best_states[criterion] = {key: value.detach().cpu().clone()
                                          for key, value in model.state_dict().items()}
        if metrics["native_loss"] < best_native - float(ecfg["min_delta"]):
            best_native = metrics["native_loss"]; stale = 0
        else:
            stale += 1
        if stale >= int(ecfg["patience"]):
            break

    out = ROOT / protocol["output_dir"] / "eventflow_selection" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trace).to_csv(out / "validation_trace.csv", index=False)
    results = []
    for criterion in criteria:
        model.load_state_dict(best_states[criterion]); model.eval()
        validation_metrics, _, _ = distribution_metrics(model, validation, cutoff, device)
        test_distribution, probabilities, observed = distribution_metrics(model, test, cutoff, device)
        row = {"seed": args.seed, "selection_criterion": criterion,
               "selected_step": trace[best_steps[criterion]]["step"]}
        row.update({f"validation_{key}": value for key, value in validation_metrics.items()})
        row.update({f"test_{key}": value for key, value in test_distribution.items()})
        row.update({f"test_{key}": value for key, value in
                    test_metrics(probabilities, observed, protocol["underage_costs"]).items()})
        results.append(row)
        torch.save({"state_dict": best_states[criterion], "selection": row}, out / f"best_{criterion}.pt")
    pd.DataFrame(results).to_csv(out / "selection_results.csv", index=False)
    (out / "protocol.json").write_text(json.dumps({"seed": args.seed, "train_cases": len(train),
        "validation_cases": len(validation), "test_cases": len(test), "criteria": criteria}, indent=2) + "\n")


if __name__ == "__main__":
    main()
