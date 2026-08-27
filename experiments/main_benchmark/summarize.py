"""Aggregate the unified benchmark without model- or seed-specific selection."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    root = HERE.parents[1] / cfg["output_dir"]
    seeds, models = cfg["seeds"], cfg["models"]
    rows = []
    for dataset in ["hawkes", "earthquake", "citibike"]:
        for model in models:
            frames = [pd.read_csv(root / dataset / f"{model}_seed{seed}_summary.csv") for seed in seeds]
            data = pd.concat(frames, ignore_index=True)
            metrics = (["conditional_count_mae", "count_wasserstein"] if dataset == "hawkes"
                       else ["count_mae", "predicted_mean"])
            row = {"dataset": dataset, "model": model, "seeds": len(data)}
            for metric in metrics:
                row[f"{metric}_mean"] = data[metric].mean()
                row[f"{metric}_seed_sd"] = data[metric].std(ddof=1)
            rows.append(row)
    write(root / "summary.csv", rows)

    for dataset, suffix, keys, metric in [
        ("citibike", "capacity", ["underage_cost"], "mean_loss"),
        ("earthquake", "alarm_curve", ["train_quantile"], "brier"),
    ]:
        frames = []
        for model in models:
            for seed in seeds:
                frame = pd.read_csv(root / dataset / f"{model}_seed{seed}_{suffix}.csv")
                frame = frame.drop_duplicates(keys + [metric])
                frames.append(frame)
        data = pd.concat(frames, ignore_index=True)
        output = []
        for values, group in data.groupby(["model"] + keys, sort=False):
            if not isinstance(values, tuple): values = (values,)
            row = dict(zip(["model"] + keys, values))
            row.update({"dataset": dataset, "seeds": group.seed.nunique(),
                        f"{metric}_mean": group[metric].mean(),
                        f"{metric}_seed_sd": group.groupby("seed")[metric].first().std(ddof=1)})
            output.append(row)
        write(root / f"{dataset}_downstream.csv", output)


if __name__ == "__main__":
    main()
