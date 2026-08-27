"""Aggregate StarCraft conditional-count results with replay-level bootstrap."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments.real_world_count_importance.run import load_sequences, make_cases  # noqa: E402


OUTPUT = HERE / "outputs" / "starcraft"
DETPP_OUTPUT = ROOT / "experiments" / "model_family_extension" / "outputs" / "starcraft"
SEEDS = (7, 17, 37)
MODELS = ("marginal_baseline", "history_knn_baseline", "psd", "eventflow", "detpp")


def write(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def cases(model: str, seed: int) -> pd.DataFrame:
    root = DETPP_OUTPUT if model == "detpp" else OUTPUT
    return pd.read_csv(root / f"{model}_seed{seed}_cases.csv").sort_values("case")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    dataset = config["datasets"]["starcraft"]
    cutoff = float(dataset["cutoff"]) / float(dataset["horizon"])
    train = make_cases(load_sequences(dataset, "train"), cutoff)
    test = make_cases(load_sequences(dataset, "test"), cutoff)
    edges = np.unique(np.quantile(
        [case["recent_count"] for case in train], np.linspace(0, 1, 6)
    ))
    bins = np.clip(np.digitize(
        [case["recent_count"] for case in test], edges[1:-1], right=True
    ), 0, len(edges) - 2)
    truth = np.asarray([case["future_count"] for case in test], dtype=float)
    rng = np.random.default_rng(20260824)
    rows = []
    for model in MODELS:
        predictions = np.stack([cases(model, seed).predicted_mean.to_numpy() for seed in SEEDS])
        prediction = predictions.mean(0)

        def statistics(indices):
            observed_bins, predicted_bins = [], []
            selected_bins = bins[indices]
            for activity_bin in range(len(edges) - 1):
                selected = selected_bins == activity_bin
                observed_bins.append(truth[indices][selected].mean())
                predicted_bins.append(prediction[indices][selected].mean())
            observed_bins = np.asarray(observed_bins)
            predicted_bins = np.asarray(predicted_bins)
            slope = np.polyfit(observed_bins, predicted_bins, 1)[0]
            observed_contrast = observed_bins[-1] - observed_bins[0]
            contrast_error = (predicted_bins[-1] - predicted_bins[0]) - observed_contrast
            return slope, contrast_error, observed_contrast

        slope, contrast_error, observed_contrast = statistics(np.arange(len(test)))
        bootstrap = []
        while len(bootstrap) < 10_000:
            indices = rng.integers(0, len(test), len(test))
            if len(np.unique(bins[indices])) == len(edges) - 1:
                bootstrap.append(statistics(indices))
        bootstrap = np.asarray(bootstrap)
        rows.append({
            "dataset": "starcraft", "model": model, "seeds": len(SEEDS), "cases": len(test),
            "observed_mean": truth.mean(), "predicted_mean": prediction.mean(),
            "predicted_mean_seed_sd": predictions.mean(1).std(ddof=1),
            "count_mae": np.abs(prediction - truth).mean(),
            "response_slope": slope,
            "response_slope_ci95_low": np.quantile(bootstrap[:, 0], 0.025),
            "response_slope_ci95_high": np.quantile(bootstrap[:, 0], 0.975),
            "contrast_error": contrast_error,
            "contrast_error_ci95_low": np.quantile(bootstrap[:, 1], 0.025),
            "contrast_error_ci95_high": np.quantile(bootstrap[:, 1], 0.975),
            "observed_contrast": observed_contrast,
            "observed_contrast_ci95_low": np.quantile(bootstrap[:, 2], 0.025),
            "observed_contrast_ci95_high": np.quantile(bootstrap[:, 2], 0.975),
            "bootstrap_repeats": len(bootstrap),
        })
    write(OUTPUT / "aggregate" / "model_summary.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
