"""Draw the figure of the ten-scenario comparison (seed_sweep.py).

Reads results/seeds.csv and results/seeds_summary.csv and writes
results/seeds_figure.pdf, a vector figure for LaTeX. Both panels show paired
differences, dispatcher minus baseline: one light dot per scenario, and the
mean with its 95 % confidence interval.

Uses matplotlib, which is not a library of the demonstrator itself; the
figure is made after the simulations and does not affect them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

RESULTS_DIR: Path = Path("results")
DOT_COLOR: str = "#86b6ef"
MEAN_COLOR: str = "#184f95"
TEXT_COLOR: str = "#333333"
GRID_COLOR: str = "#e1e0d9"
PANELS: list[tuple[str, str, str]] = [
    (
        "censored_mean_time_in_system_min",
        "(a) Mean time in system",
        "Dispatcher minus baseline (min)",
    ),
    (
        "unserved_24.0t",
        "(b) Unserved heavy orders (over 7 t)",
        "Dispatcher minus baseline (orders)",
    ),
]


def draw_panel(
    ax: Axes, table: pd.DataFrame, summary: pd.DataFrame, measure: str
) -> None:
    """Draw the differences of one measure for every fleet size.

    Args:
        ax: Axes to draw on.
        table: Rows of seeds.csv.
        summary: Rows of seeds_summary.csv.
        measure: Column of seeds.csv to compare.
    """
    wide = table.pivot(index=["n_vehicles", "seed"], columns="policy", values=measure)
    diff = wide["dispatcher"] - wide["baseline"]
    part = summary[summary["measure"] == measure].sort_values("n_vehicles")
    sizes = [int(n) for n in part["n_vehicles"]]

    ax.axhline(0.0, color=TEXT_COLOR, linewidth=0.8, zorder=1)
    for x, n in enumerate(sizes):
        # Dots left of the mean, spread in seed order so that they do not overlap.
        values = diff.loc[n].sort_index().to_numpy(dtype=np.float64)
        offsets = np.linspace(-0.30, 0.02, len(values))
        ax.scatter(
            x + offsets, values, s=13, color=DOT_COLOR, linewidths=0, zorder=2,
            label="One scenario" if x == 0 else None,
        )
    mean = part["diff_mean"].to_numpy(dtype=np.float64)
    low = part["ci95_low"].to_numpy(dtype=np.float64)
    high = part["ci95_high"].to_numpy(dtype=np.float64)
    ax.errorbar(
        np.arange(len(sizes)) + 0.20, mean, yerr=np.vstack([mean - low, high - mean]),
        fmt="D", markersize=4.5, color=MEAN_COLOR, elinewidth=1.4, capsize=3,
        zorder=3, label="Mean, 95 % confidence interval",
    )
    ax.set_xticks(np.arange(len(sizes)), [str(n) for n in sizes])
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def main() -> None:
    """Read the two result files and write the figure."""
    table = pd.read_csv(RESULTS_DIR / "seeds.csv")
    summary = pd.read_csv(RESULTS_DIR / "seeds_summary.csv")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 9,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 5.6), layout="constrained")
    for ax, (measure, title, label) in zip(axes, PANELS, strict=True):
        draw_panel(ax, table, summary, measure)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_ylabel(label)
        ax.set_xlabel("Vehicles in the fleet")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(RESULTS_DIR / "seeds_figure.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
