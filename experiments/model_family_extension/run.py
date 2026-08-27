"""Extend the conditional-count diagnostic to the official DeTPP/DEF model."""

from __future__ import annotations

import argparse
import functools
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HOTPP_ROOT = ROOT / "external" / "hotpp-official"
# The local assignment fallback must precede HoTPP on sys.path.
sys.path[:0] = [str(HERE), str(HOTPP_ROOT), str(ROOT)]

from hotpp.data import PaddedBatch  # noqa: E402
from hotpp.fields import PRESENCE_PROB  # noqa: E402
from hotpp.losses import (  # noqa: E402
    BinaryCrossEntropyLoss,
    CrossEntropyLoss,
    DetectionLoss,
    NextItemLoss,
    TimeMAELoss,
)
from hotpp.modules import NextKModule  # noqa: E402
from hotpp.nn import ConditionalHead, Embedder, GRU, RnnEncoder  # noqa: E402
from experiments.real_world_count_importance.run import (  # noqa: E402
    evaluate,
    load_sequences,
    make_cases,
    write_csv,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def padded(cases: list[dict], device: torch.device) -> PaddedBatch:
    lengths = torch.tensor([len(case["full"]) for case in cases], device=device)
    width = int(lengths.max())
    times = torch.zeros(len(cases), width, device=device)
    labels = torch.zeros(len(cases), width, dtype=torch.long, device=device)
    for row, case in enumerate(cases):
        times[row, : lengths[row]] = torch.as_tensor(case["full"], device=device)
    return PaddedBatch({"timestamps": times, "labels": labels}, lengths)


def build_model(config: dict, device: torch.device) -> NextKModule:
    maximum = int(config["max_queries"])
    next_item = NextItemLoss({
        "_presence": BinaryCrossEntropyLoss(),
        "timestamps": TimeMAELoss(delta="start", max_delta=1.0),
        "labels": CrossEntropyLoss(num_classes=1),
    })
    loss = DetectionLoss(
        next_item_loss=next_item,
        k=maximum,
        horizon=0.5,
        categorical_fields=("labels",),
        loss_subset=float(config["loss_subset"]),
        drop_partial_windows=False,
        next_item_adapter={"timestamps": "mode", "labels": "mean"},
    )
    embedder = Embedder(
        embeddings={"labels": {"in": 1, "out": 4}},
        numeric_values={"timestamps": "identity"},
        use_batch_norm=False,
    )
    encoder = RnnEncoder(
        embedder=embedder,
        rnn_partial=functools.partial(GRU, hidden_size=int(config["hidden_dim"])),
        max_time_delta=1.0,
    )
    head = functools.partial(
        ConditionalHead,
        k=maximum,
        query_size=int(config["query_dim"]),
        hidden_dims=[int(config["hidden_dim"])],
        use_batch_norm=False,
    )
    return NextKModule(seq_encoder=encoder, loss=loss, head_partial=head).to(device)


@torch.no_grad()
def validation_loss(model, cases, batch_size, device):
    model.eval()
    scores = []
    for start in range(0, min(len(cases), 512), batch_size):
        batch = padded(cases[start:start + batch_size], device)
        outputs, states = model(batch, return_states="full")
        losses, _ = model.compute_loss(batch, outputs, states)
        scores.append(float(sum(losses.values())))
    return float(np.mean(scores))


def train_model(train, validation, config, checkpoint, seed, device):
    set_seed(seed)
    model = build_model(config, device)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        return model.eval(), saved["summary"]
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    rng = np.random.default_rng(seed)
    order = np.arange(len(train)); cursor = 0
    best = float("inf"); stale = 0; best_state = None; last_step = 0
    batch_size = int(config["batch_size"])
    for step in range(1, int(config["max_steps"]) + 1):
        if cursor + batch_size > len(order):
            rng.shuffle(order); cursor = 0
        chosen = order[cursor:cursor + batch_size]; cursor += batch_size
        batch = padded([train[index] for index in chosen], device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        outputs, states = model(batch, return_states="full")
        losses, _ = model.compute_loss(batch, outputs, states)
        loss = sum(losses.values())
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % int(config["validate_every"]) == 0:
            score = validation_loss(model, validation, batch_size, device)
            print(f"detpp step={step} val={score:.6f}", flush=True)
            last_step = step
            if score < best - float(config["min_delta"]):
                best = score; stale = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            if stale >= int(config["patience"]):
                break
    if best_state is None:
        raise RuntimeError("training ended before the first validation")
    model.load_state_dict(best_state); model.eval()
    summary = {"seed": seed, "steps": last_step, "best_validation_loss": best,
               "max_queries": int(config["max_queries"]),
               "official_commit": "b1fcfbe36888e682dc69166a10fae432f53b0aef"}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "summary": summary}, checkpoint)
    return model, summary


@torch.no_grad()
def predict(model, cases, config, seed, device):
    result = []
    batch_size = int(config["batch_size"])
    sample_size = int(config["model_samples"])
    for start in range(0, len(cases), batch_size):
        group = cases[start:start + batch_size]
        histories = [{"full": case["history"]} for case in group]
        batch = padded(histories, device)
        indices = PaddedBatch(
            (batch.seq_lens - 1).unsqueeze(1),
            torch.ones(len(group), dtype=torch.long, device=device),
        )
        sequences = model.generate_sequences(batch, indices)
        # HoTPP exposes calibrated per-query odds. Convert to probabilities and
        # sample presence to retain a predictive count distribution.
        odds = sequences.payload[PRESENCE_PROB][:, 0]
        probabilities = (odds / (1 + odds)).clamp(0, 1)
        for offset, probability in enumerate(probabilities):
            generator = torch.Generator(device=device).manual_seed(800000 + seed * 1000 + start + offset)
            samples = torch.bernoulli(
                probability.expand(sample_size, -1), generator=generator
            ).sum(1).long().cpu().numpy()
            result.append(samples)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--dataset", choices=["earthquake", "citibike", "starcraft"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    dataset_config = config["datasets"][args.dataset]
    cutoff = float(dataset_config["cutoff"]) / float(dataset_config["horizon"])
    config["cutoff"] = cutoff
    config["decision"] = dataset_config["decision"]
    config["detpp"]["max_queries"] = int(dataset_config["max_queries"])
    train = make_cases(load_sequences(dataset_config, "train"), cutoff)
    validation = make_cases(load_sequences(dataset_config, "val"), cutoff)
    test = make_cases(load_sequences(dataset_config, "test"), cutoff)
    if args.smoke:
        train, validation, test = train[:256], validation[:64], test[:64]
        config["detpp"] = config["detpp"] | {"max_steps": 4, "validate_every": 2, "patience": 2}
    device = torch.device("cuda" if config["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    out = ROOT / config["output_dir"] / args.dataset
    suffix = "_smoke" if args.smoke else ""
    checkpoint = out / "checkpoints" / f"detpp_seed{args.seed}{suffix}.pt"
    model, training = train_model(train, validation, config["detpp"], checkpoint, args.seed, device)
    prediction_config = config["detpp"] | config["evaluation"]
    samples = predict(model, test, prediction_config, args.seed, device)
    summary = evaluate(args.dataset, "detpp", train, test, samples, config, args.seed, out)
    summary.update({f"training_{key}": value for key, value in training.items()})
    write_csv(out / f"summary_detpp_seed{args.seed}{suffix}.csv", [summary])
    (out / f"protocol_detpp_seed{args.seed}{suffix}.json").write_text(json.dumps({
        "dataset": args.dataset, "train_cases": len(train), "validation_cases": len(validation),
        "test_cases": len(test), "cutoff_fraction": cutoff,
        "official_repository": "https://github.com/ivan-chai/hotpp-benchmark",
        "official_commit": training["official_commit"],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
