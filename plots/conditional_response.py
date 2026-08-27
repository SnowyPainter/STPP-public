"""Observed and generated future counts across recent-activity bins."""

from __future__ import annotations

import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COLORS, LABELS, ROOT, panel_label, save, set_style


def load(dataset: str, model: str) -> pd.DataFrame:
    base = (ROOT / "experiments" / "model_family_extension" / "outputs" / dataset
            if model == "detpp" else
            ROOT / "experiments" / "real_world_count_importance" / "outputs" / dataset)
    files = sorted(glob.glob(str(base / f"{model}_seed*_activity_calibration.csv")))
    if not files:
        raise FileNotFoundError(f"no activity files for {dataset}/{model}")
    data = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    return data.groupby("activity_bin", as_index=False).agg(
        recent=("recent_count_mean", "mean"),
        observed=("observed_mean", "mean"),
        predicted=("predicted_mean", "mean"),
        predicted_sd=("predicted_mean", "std"),
    )


def draw(ax, dataset: str, title: str) -> None:
    models = ["psd", "eventflow", "detpp"]
    frames = {model: load(dataset, model) for model in models}
    truth = frames["eventflow"]
    ax.plot(truth.recent, truth.observed, color=COLORS["truth"], marker="o",
            lw=2.4, label="Observed")
    for model in models:
        frame = frames[model]
        color = COLORS["def" if model == "detpp" else model]
        ax.plot(frame.recent, frame.predicted, color=color, marker="o",
                label=LABELS[model])
        sd = frame.predicted_sd.fillna(0).to_numpy()
        ax.fill_between(frame.recent, frame.predicted - sd, frame.predicted + sd,
                        color=color, alpha=0.12, linewidth=0)
    ax.set_title(title)
    ax.set_xlabel("Recent history count")
    ax.set_ylabel("Mean future count")
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)


def main() -> None:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), constrained_layout=True)
    draw(axes[0], "starcraft", "SC2EGSet")
    draw(axes[1], "citibike", "Citi Bike")
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    save(fig, "conditional_response")


if __name__ == "__main__":
    main()

