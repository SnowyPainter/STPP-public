"""Unified EventFlow baseline/method benchmark from one configuration file."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.conditional_count_shrinkage import run_eventflow as synthetic  # noqa: E402
from experiments.conditional_count_shrinkage.processes import ProcessSpec  # noqa: E402
from experiments.real_world_count_importance import run as real  # noqa: E402
from models.operators.boundary_state import (  # noqa: E402
    install_eventflow_boundary_state,
    install_eventflow_boundary_activity_tilt,
    install_eventflow_centered_activity_tilt,
    install_eventflow_residual_boundary_state,
)

CONFIG = Path(__file__).with_name("config.yaml")
ORIGINAL_SYNTHETIC_FACTORY = synthetic.make_model
ORIGINAL_REAL_FACTORY = real.make_model
torch.set_float32_matmul_precision("high")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def use_variant(module, original_factory, variant: str) -> None:
    if variant == "eventflow":
        module.make_model = original_factory
        return

    installers = {
        "boundary_state": install_eventflow_boundary_state,
        "boundary_activity_tilt": install_eventflow_boundary_activity_tilt,
        "centered_activity_tilt": install_eventflow_centered_activity_tilt,
        "residual_boundary_state": install_eventflow_residual_boundary_state,
    }

    def factory(*args, **kwargs):
        generator, classifier = original_factory(*args, **kwargs)
        return generator, installers[variant](classifier)

    module.make_model = factory


def synthetic_config(cfg: dict) -> dict:
    section = cfg["hawkes"]
    return {
        "device": cfg["device"], "eventflow": cfg["eventflow"],
        "horizon": section["horizon"], "cutoff": section["cutoff"],
        "train_sequences": section["train_sequences"],
        "validation_sequences": section["validation_sequences"],
        "test_histories": section["test_histories"],
        "true_samples_per_history": section["true_samples_per_history"],
        "model_samples_per_history": section["model_samples_per_history"],
    }


def run_hawkes(cfg: dict, variant: str, seed: int, output: Path, device) -> None:
    use_variant(synthetic, ORIGINAL_SYNTHETIC_FACTORY, variant)
    synthetic.set_seed(seed)
    local = synthetic_config(cfg)
    spec = ProcessSpec(name="hawkes", rate=float(cfg["hawkes"]["rate"]),
                       alpha=float(cfg["hawkes"]["alpha"]), beta=float(cfg["hawkes"]["beta"]))
    checkpoint = output / "hawkes" / "checkpoints" / f"{variant}_seed{seed}.pt"
    model, training = synthetic.train_one(spec, seed, local, checkpoint, device)
    rows = []
    for index, history in enumerate(synthetic.choose_histories(spec, local, seed)):
        truth = synthetic.true_counts(spec, history, local, 400000 + seed * 1000 + index)
        variants, probabilities = synthetic.predicted_counts(
            model, history, local, 500000 + seed * 1000 + index, device
        )
        prediction = variants["categorical_sample"]
        rows.append({
            "dataset": "hawkes", "model": variant, "seed": seed, "history": index,
            "history_count": len(history), "observed_mean": truth.mean(),
            "predicted_mean": prediction.mean(),
            "count_mae": abs(prediction.mean() - truth.mean()),
            "count_wasserstein": wasserstein_distance(truth, prediction),
            "predictive_entropy": float(-(probabilities * np.log(np.maximum(probabilities, 1e-12))).sum()),
        })
    write_csv(output / "hawkes" / f"{variant}_seed{seed}_cases.csv", rows)
    summary = {
        "dataset": "hawkes", "model": variant, "seed": seed,
        "histories": len(rows),
        "observed_mean": np.mean([row["observed_mean"] for row in rows]),
        "predicted_mean": np.mean([row["predicted_mean"] for row in rows]),
        "conditional_count_mae": np.mean([row["count_mae"] for row in rows]),
        "count_wasserstein": np.mean([row["count_wasserstein"] for row in rows]),
    }
    write_csv(output / "hawkes" / f"{variant}_seed{seed}_summary.csv", [summary])
    (output / "hawkes" / f"{variant}_seed{seed}_training.json").write_text(
        json.dumps(training, indent=2) + "\n"
    )


def real_config(cfg: dict, dataset: str) -> dict:
    data = cfg["datasets"][dataset]
    return {
        "device": cfg["device"], "eventflow": cfg["eventflow"],
        "evaluation": cfg["evaluation"], "decision": data["decision"],
        "cutoff": float(data["cutoff"]) / float(data["horizon"]),
    }


def run_real(cfg: dict, dataset: str, variant: str, seed: int, output: Path, device) -> None:
    use_variant(real, ORIGINAL_REAL_FACTORY, variant)
    dcfg = cfg["datasets"][dataset]
    local = real_config(cfg, dataset)
    train = real.make_cases(real.load_sequences(dcfg, "train"), local["cutoff"])
    validation = real.make_cases(real.load_sequences(dcfg, "val"), local["cutoff"])
    test = real.make_cases(real.load_sequences(dcfg, "test"), local["cutoff"])
    destination = output / dataset
    checkpoint = destination / "checkpoints" / f"{variant}_seed{seed}.pt"
    model, training = real.train_eventflow(train, validation, local, checkpoint, seed, device)
    samples = real.predict_eventflow(model, test, local, seed, device)
    summary = real.evaluate(dataset, variant, train, test, samples, local, seed, destination)
    summary.update({f"training_{key}": value for key, value in training.items()})
    write_csv(destination / f"{variant}_seed{seed}_summary.csv", [summary])
    protocol = {
        "dataset": dataset, "model": variant, "seed": seed,
        "train_cases": len(train), "validation_cases": len(validation), "test_cases": len(test),
        "eventflow": cfg["eventflow"], "evaluation": cfg["evaluation"],
    }
    (destination / f"{variant}_seed{seed}_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", choices=["all", "hawkes", "earthquake", "citibike"], default="all")
    parser.add_argument(
        "--model",
        choices=["all", "eventflow", "boundary_state", "residual_boundary_state", "boundary_activity_tilt", "centered_activity_tilt"],
        default="all",
    )
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    datasets = ["hawkes", "earthquake", "citibike"] if args.dataset == "all" else [args.dataset]
    variants = cfg["models"] if args.model == "all" else [args.model]
    seeds = [args.seed] if args.seed is not None else [int(seed) for seed in cfg["seeds"]]
    output = ROOT / cfg["output_dir"]
    device = torch.device("cuda" if cfg["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    for dataset in datasets:
        for variant in variants:
            for seed in seeds:
                print(f"running dataset={dataset} model={variant} seed={seed}", flush=True)
                if dataset == "hawkes":
                    run_hawkes(cfg, variant, seed, output, device)
                else:
                    run_real(cfg, dataset, variant, seed, output, device)


if __name__ == "__main__":
    main()
