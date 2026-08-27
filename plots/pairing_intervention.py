"""Construct-validity intervention preserving marginal counts."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import COLORS, ROOT, panel_label, save, set_style


def main() -> None:
    set_style()
    path = ROOT / "experiments/conditional_count_protocol/outputs/pairing_permutation.csv"
    data = pd.read_csv(path)
    data = data[data.model == "eventflow"].copy()
    data["percent"] = 100 * data.permuted_fraction

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.24, top=0.84, wspace=0.34)
    styles = {"citibike": ("Citi Bike", COLORS["psd"], "o"),
              "starcraft": ("SC2EGSet", COLORS["eventflow"], "s")}
    for dataset, (label, color, marker) in styles.items():
        frame = data[data.dataset == dataset]
        axes[0].plot(frame.percent, frame.marginal_crps, color=color, marker=marker,
                     label=label)
        axes[1].plot(frame.percent, frame.hc_crps, color=color, marker=marker,
                     label=label)

    city = data[data.dataset == "citibike"]
    axes[2].plot(city.percent, city.capacity_loss_u2, color=COLORS["conditional"],
                 marker="o")

    titles = ["Marginal CRPS", "History-paired count CRPS", "Capacity loss"]
    ylabels = ["Score (lower is better)", "Score (lower is better)",
               "Underage-2 loss"]
    for label, ax, title, ylabel in zip("abc", axes, titles, ylabels):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
        panel_label(ax, label)
    fig.supxlabel("Forecast ensembles reassigned across histories (%)", y=0.045)
    axes[0].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[0].legend(loc="best")
    axes[2].text(0.05, 0.92, "Citi Bike", transform=axes[2].transAxes,
                 va="top", color=COLORS["conditional"], fontweight="bold")
    save(fig, "pairing_intervention")


if __name__ == "__main__":
    main()
