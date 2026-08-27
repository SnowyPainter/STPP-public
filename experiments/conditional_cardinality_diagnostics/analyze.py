"""Robustness and uncertainty analysis for conditional cardinality response."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.real_world_count_importance.run import load_sequences, make_cases  # noqa: E402

MODELS = ("psd", "eventflow")
DATASETS = ("earthquake", "citibike")


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def training_edges(cases: list[dict], feature: str, bins: int) -> np.ndarray:
    edges = np.quantile([case[feature] for case in cases], np.linspace(0, 1, bins + 1))
    return np.unique(edges)


def assign(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(values, edges[1:-1], right=True), 0, len(edges) - 2)


def response(frame: pd.DataFrame, labels: np.ndarray) -> dict[str, float]:
    grouped = frame.assign(activity_bin=labels).groupby("activity_bin", sort=True)
    observed = grouped.observed_count.mean().to_numpy()
    predicted = grouped.predicted_mean.mean().to_numpy()
    slope, intercept = np.polyfit(observed, predicted, 1)
    observed_contrast = observed[-1] - observed[0]
    predicted_contrast = predicted[-1] - predicted[0]
    return {
        "effective_bins": len(observed),
        "slope": slope,
        "intercept": intercept,
        "observed_contrast": observed_contrast,
        "predicted_contrast": predicted_contrast,
        "contrast_ratio": predicted_contrast / observed_contrast if observed_contrast else np.nan,
    }


def bootstrap_response(frame: pd.DataFrame, labels: np.ndarray, repeats: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    bins = np.unique(labels)
    members = [np.flatnonzero(labels == value) for value in bins]
    slopes = np.empty(repeats)
    contrasts = np.empty(repeats)
    observed = frame.observed_count.to_numpy()
    predicted = frame.predicted_mean.to_numpy()
    for repeat in range(repeats):
        sampled = [rng.choice(index, size=len(index), replace=True) for index in members]
        truth = np.array([observed[index].mean() for index in sampled])
        forecast = np.array([predicted[index].mean() for index in sampled])
        if np.std(truth) == 0:
            slopes[repeat] = np.nan
            contrasts[repeat] = np.nan
        else:
            slopes[repeat] = np.polyfit(truth, forecast, 1)[0]
            observed_delta = truth[-1] - truth[0]
            contrasts[repeat] = ((forecast[-1] - forecast[0]) / observed_delta
                                 if observed_delta else np.nan)
    return slopes[np.isfinite(slopes)], contrasts[np.isfinite(contrasts)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10_000)
    args = parser.parse_args()
    source = ROOT / "experiments/real_world_count_importance/outputs"
    destination = Path(__file__).with_name("outputs")
    cfg = yaml.safe_load((ROOT / "experiments/real_world_count_importance/config.yaml").read_text())
    seeds = [int(seed) for seed in cfg["seeds"]]
    rng = np.random.default_rng(20260820)
    robustness, intervals, aggregate_intervals = [], [], []
    for dataset in DATASETS:
        dcfg = cfg["datasets"][dataset]
        cutoff = float(dcfg["cutoff"]) / float(dcfg["horizon"])
        train = make_cases(load_sequences(dcfg, "train"), cutoff)
        for feature in ("recent_count", "history_count"):
            for requested_bins in (3, 4, 5):
                edges = training_edges(train, feature, requested_bins)
                for model in MODELS:
                    model_frames = []
                    for seed in seeds:
                        frame = pd.read_csv(source / dataset / f"{model}_seed{seed}_cases.csv")
                        model_frames.append(frame)
                        labels = assign(frame[feature].to_numpy(), edges)
                        result = response(frame, labels)
                        robustness.append({
                            "dataset": dataset, "model": model, "seed": seed,
                            "activity_feature": feature, "requested_bins": requested_bins,
                            **result,
                        })
                        if feature == "recent_count" and requested_bins == 5:
                            slopes, contrasts = bootstrap_response(frame, labels, args.repeats, rng)
                            intervals.append({
                                "dataset": dataset, "model": model, "seed": seed,
                                "metric": "response_slope", "estimate": result["slope"],
                                "bootstrap_mean": slopes.mean(),
                                "ci95_low": np.quantile(slopes, 0.025),
                                "ci95_high": np.quantile(slopes, 0.975),
                                "repeats": args.repeats,
                            })
                    if feature == "recent_count" and requested_bins == 5:
                        stacked = pd.concat(model_frames, ignore_index=True)
                        averaged = stacked.groupby("case", as_index=False).agg(
                            {"recent_count": "first", "history_count": "first",
                             "observed_count": "first", "predicted_mean": "mean"}
                        )
                        labels = assign(averaged[feature].to_numpy(), edges)
                        result = response(averaged, labels)
                        slopes, contrasts = bootstrap_response(averaged, labels, args.repeats, rng)
                        for metric, estimate, values in [
                            ("response_slope", result["slope"], slopes),
                            ("active_quiet_contrast_ratio", result["contrast_ratio"], contrasts),
                        ]:
                            aggregate_intervals.append({
                                "dataset": dataset, "model": model, "metric": metric,
                                "estimate": estimate, "bootstrap_mean": values.mean(),
                                "ci95_low": np.quantile(values, 0.025),
                                "ci95_high": np.quantile(values, 0.975),
                                "repeats": args.repeats,
                            })
                            intervals.append({
                                "dataset": dataset, "model": model, "seed": seed,
                                "metric": "active_quiet_contrast_ratio",
                                "estimate": result["contrast_ratio"],
                                "bootstrap_mean": contrasts.mean(),
                                "ci95_low": np.quantile(contrasts, 0.025),
                                "ci95_high": np.quantile(contrasts, 0.975),
                                "repeats": args.repeats,
                            })
    write(destination / "robustness_by_seed.csv", robustness)
    data = pd.DataFrame(robustness)
    aggregate = []
    for keys, group in data.groupby(
        ["dataset", "model", "activity_feature", "requested_bins"], sort=False
    ):
        row = dict(zip(["dataset", "model", "activity_feature", "requested_bins"], keys))
        row["effective_bins"] = group.effective_bins.min()
        for metric in ("slope", "contrast_ratio"):
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_seed_sd"] = group[metric].std(ddof=1)
        aggregate.append(row)
    write(destination / "robustness_summary.csv", aggregate)
    write(destination / "bootstrap_intervals.csv", intervals)
    write(destination / "bootstrap_aggregate.csv", aggregate_intervals)


if __name__ == "__main__":
    main()
