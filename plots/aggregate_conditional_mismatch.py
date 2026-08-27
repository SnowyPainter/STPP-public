"""Concept figure: swapped history forecasts preserve the marginal exactly."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson

from common import COLORS, panel_label, save, set_style


def distribution_row(ax, y0: float, history: str, history_color: str,
                     mean: int, curve_color: str, decision: int) -> None:
    x = np.arange(0, 18)
    probability = poisson.pmf(x, mean)
    probability = probability / probability.max() * 0.22
    ax.text(0.02, y0 + 0.11, history, transform=ax.transAxes, color=history_color,
            fontweight="bold", va="center")
    ax.annotate("", xy=(0.33, y0 + 0.11), xytext=(0.23, y0 + 0.11),
                xycoords=ax.transAxes,
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.4})
    x_plot = 0.35 + 0.55 * x / x.max()
    ax.plot(x_plot, y0 + probability, color=curve_color, lw=2.2,
            transform=ax.transAxes, clip_on=False)
    ax.fill_between(x_plot, y0, y0 + probability, color=curve_color, alpha=0.13,
                    transform=ax.transAxes)
    ax.text(0.62, y0 + 0.25, rf"$E[N]={mean}$", transform=ax.transAxes,
            ha="center", fontsize=8)
    ax.text(0.62, y0 - 0.035, f"capacity = {decision}", transform=ax.transAxes,
            ha="center", fontsize=7.5, color="#555555")


def pairing_panel(ax, correct: bool) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0.57), 1, 0.39, transform=ax.transAxes,
                               facecolor="#FAFBFC", edgecolor=COLORS["muted"], lw=0.8))
    ax.add_patch(plt.Rectangle((0, 0.02), 1, 0.39, transform=ax.transAxes,
                               facecolor="#FAFBFC", edgecolor=COLORS["muted"], lw=0.8))
    if correct:
        distribution_row(ax, 0.64, "Quiet\nhistory", COLORS["psd"], 4, COLORS["psd"], 6)
        distribution_row(ax, 0.10, "Active\nhistory", COLORS["eventflow"], 10,
                         COLORS["eventflow"], 13)
    else:
        distribution_row(ax, 0.64, "Quiet\nhistory", COLORS["psd"], 10,
                         COLORS["eventflow"], 13)
        distribution_row(ax, 0.10, "Active\nhistory", COLORS["eventflow"], 4,
                         COLORS["psd"], 6)
        ax.text(0.5, 0.49, "FORECASTS SWAPPED", transform=ax.transAxes,
                ha="center", va="center", color="#B22222", fontsize=8,
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})


def main() -> None:
    set_style()
    x = np.arange(0, 18)
    quiet = poisson.pmf(x, 4)
    active = poisson.pmf(x, 10)
    pooled = 0.5 * quiet + 0.5 * active

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8),
                             gridspec_kw={"width_ratios": [1.08, 1.08, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.19, top=0.82, wspace=0.30)
    pairing_panel(axes[0], correct=True)
    axes[0].set_title("Correct history–forecast pairing", pad=11)
    panel_label(axes[0], "a")

    pairing_panel(axes[1], correct=False)
    axes[1].set_title("Wrong history–forecast pairing", pad=11)
    panel_label(axes[1], "b")

    ax = axes[2]
    ax.plot(x, pooled, color=COLORS["truth"], marker="o", label="Correct pairing")
    ax.plot(x, pooled, color=COLORS["conditional"], ls="--", lw=2.5,
            label="Wrong pairing")
    ax.set_title("What aggregate evaluation sees", pad=11)
    ax.set_xlabel("Future event count")
    ax.set_ylabel("Pooled probability")
    ax.set_xlim(0, 17)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.legend(loc="upper right")
    ax.text(0.53, 0.48, "Exactly the same\nmarginal distribution",
            transform=ax.transAxes, ha="center", va="center", fontsize=9,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92,
                  "pad": 2.0})
    ax.text(0.54, 0.13, "but capacities are assigned\nto the wrong histories",
            transform=ax.transAxes, ha="center", va="center", fontsize=8,
            color="#B22222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92,
                  "pad": 1.5})
    panel_label(ax, "c")
    save(fig, "aggregate_conditional_mismatch")


if __name__ == "__main__":
    main()
