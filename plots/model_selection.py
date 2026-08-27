"""Metric-dependent rankings and downstream checkpoint selection."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COLORS, LABELS, ROOT, panel_label, save, set_style


def scatter(ax, data: pd.DataFrame, dataset: str, title: str) -> None:
    frame = data[(data.dataset == dataset) & (data.split == "test") &
                 data.model.isin(["psd", "eventflow", "detpp"])]
    for model, group in frame.groupby("model"):
        color = COLORS["def" if model == "detpp" else model]
        ax.scatter(group.marginal_crps, group.hc_crps, s=38, color=color,
                   label=LABELS[model], zorder=3)
        for row in group.itertuples():
            ax.annotate(str(row.seed), (row.marginal_crps, row.hc_crps),
                        xytext=(4, 3), textcoords="offset points", fontsize=6.5,
                        color=color)
    ax.set_title(title)
    ax.set_xlabel("Marginal CRPS")
    ax.set_ylabel("History-paired count CRPS")
    ax.grid(color=COLORS["light"], linewidth=0.8)


def checkpoint_panel(ax, data: pd.DataFrame) -> None:
    native = data.test_capacity_loss_u2_native.to_numpy()
    paired = data.test_capacity_loss_u2_hc.to_numpy()
    x = np.arange(len(data))
    for i in x:
        ax.plot([i, i], [native[i], paired[i]], color=COLORS["muted"], lw=1.5, zorder=1)
    ax.scatter(x - 0.08, native, color=COLORS["marginal"], marker="o", s=42,
               label="Native objective", zorder=3)
    ax.scatter(x + 0.08, paired, color=COLORS["conditional"], marker="D", s=38,
               label="Count CRPS", zorder=3)
    ax.set_xticks(x, [str(seed) for seed in data.seed])
    ax.set_xlabel("Seed")
    ax.set_ylabel("Capacity loss (underage 2)")
    ax.set_title("EventFlow checkpoint selection")
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
    ax.legend(loc="best")


def main() -> None:
    set_style()
    metrics = pd.read_csv(
        ROOT / "experiments/conditional_count_protocol/outputs/candidate_metrics.csv"
    )
    checkpoints = pd.read_csv(
        ROOT / "experiments/conditional_count_protocol/outputs/eventflow_checkpoint_selection.csv"
    ).sort_values("seed")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), constrained_layout=True)
    scatter(axes[0], metrics, "starcraft", "SC2EGSet rankings")
    scatter(axes[1], metrics, "citibike", "Citi Bike rankings")
    checkpoint_panel(axes[2], checkpoints)
    for label, ax in zip("abc", axes):
        panel_label(ax, label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    save(fig, "model_selection")


if __name__ == "__main__":
    main()

