"""Shared publication style and export helpers for manuscript figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "output"

COLORS = {
    "truth": "#171717",
    "psd": "#0072B2",
    "eventflow": "#D55E00",
    "def": "#009E73",
    "knn": "#CC79A7",
    "marginal": "#7A7A7A",
    "conditional": "#E69F00",
    "muted": "#B9BDC5",
    "light": "#EEF1F4",
}

LABELS = {
    "psd": "PSD",
    "eventflow": "EventFlow",
    "detpp": "DEF",
    "history_knn_baseline": "History KNN",
    "marginal_baseline": "Marginal bootstrap",
}


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, label: str) -> None:
    ax.text(-0.13, 1.06, label, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top", ha="left")


def save(fig: mpl.figure.Figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.pdf")
    fig.savefig(OUTPUT / f"{stem}.png", dpi=300)
    plt.close(fig)

