"""Aggregate completed seeds and quantify uncertainty without selecting outcomes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ["marginal_baseline", "history_knn_baseline", "psd", "eventflow"]


def interval(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def seed_summary(root: Path, dataset: str, seeds: list[int]) -> list[dict]:
    frames = [pd.read_csv(root / dataset / f"summary_seed{seed}.csv") for seed in seeds]
    data = pd.concat(frames, ignore_index=True)
    rows = []
    for model, group in data.groupby("model", sort=False):
        row = {"dataset": dataset, "model": model, "seeds": len(group)}
        for column in ["predicted_mean", "activity_bin_slope", "count_mae"]:
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_seed_sd"] = group[column].std(ddof=1)
        row["observed_mean"] = group["observed_mean"].mean()
        rows.append(row)
    return rows


def paired_case_bootstrap(root: Path, dataset: str, seeds: list[int], repeats: int, rng) -> list[dict]:
    by_seed = {}
    for seed in seeds:
        by_seed[seed] = {}
        for model in MODELS:
            frame = pd.read_csv(root / dataset / f"{model}_seed{seed}_cases.csv").sort_values("case")
            by_seed[seed][model] = frame
    rows = []
    for model in ["psd", "eventflow"]:
        for reference in ["marginal_baseline", "history_knn_baseline"]:
            draws = []
            observed_differences = []
            for seed in seeds:
                candidate = by_seed[seed][model]
                baseline = by_seed[seed][reference]
                if not np.array_equal(candidate["case"].to_numpy(), baseline["case"].to_numpy()):
                    raise ValueError(f"case mismatch: {dataset} seed={seed} {model} vs {reference}")
                truth = candidate["observed_count"].to_numpy()
                delta = np.abs(candidate["predicted_mean"].to_numpy() - truth) - np.abs(
                    baseline["predicted_mean"].to_numpy() - truth)
                observed_differences.append(delta.mean())
                draws.append(delta)
            bootstrap = np.empty(repeats)
            for repeat in range(repeats):
                seed_means = []
                for delta in draws:
                    indices = rng.integers(0, len(delta), len(delta))
                    seed_means.append(delta[indices].mean())
                bootstrap[repeat] = np.mean(seed_means)
            mean, low, high = interval(bootstrap)
            rows.append({"dataset": dataset, "model": model, "reference": reference,
                         "metric": "count_mae_difference", "observed_difference": np.mean(observed_differences),
                         "bootstrap_mean": mean, "ci95_low": low, "ci95_high": high,
                         "probability_difference_gt_0": np.mean(bootstrap > 0), "bootstrap_repeats": repeats})
    return rows


def decision_summary(root: Path, dataset: str, seeds: list[int]) -> list[dict]:
    suffix = "capacity" if dataset == "citibike" else "alarm_curve"
    frames = []
    for seed in seeds:
        for model in MODELS:
            frame = pd.read_csv(root / dataset / f"{model}_seed{seed}_{suffix}.csv")
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    keys = ["model"] + (["train_quantile", "count_threshold", "alert_fraction"] if dataset == "earthquake"
                         else ["underage_cost", "target_quantile"])
    metrics = ["miss_rate", "false_alert_rate", "brier"] if dataset == "earthquake" else [
        "mean_capacity", "mean_loss", "shortage_rate", "excess_rate"]
    rows = []
    for values, group in data.groupby(keys, sort=False, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        row = {key: value for key, value in zip(keys, values)}
        row.update({"dataset": dataset, "seeds": len(group)})
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_seed_sd"] = group[metric].std(ddof=1)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).with_name("outputs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 37])
    parser.add_argument("--bootstrap-repeats", type=int, default=10000)
    parser.add_argument("--datasets", nargs="+", default=["earthquake", "citibike"])
    args = parser.parse_args()
    rng = np.random.default_rng(20260819)
    aggregate = args.root / "aggregate"
    summaries, uncertainty = [], []
    for dataset in args.datasets:
        summaries.extend(seed_summary(args.root, dataset, args.seeds))
        uncertainty.extend(paired_case_bootstrap(args.root, dataset, args.seeds, args.bootstrap_repeats, rng))
        write(aggregate / f"{dataset}_decision_summary.csv", decision_summary(args.root, dataset, args.seeds))
    write(aggregate / "model_summary.csv", summaries)
    write(aggregate / "paired_count_mae_bootstrap.csv", uncertainty)


if __name__ == "__main__":
    main()
