"""Render the X5 pairwise report figures from the published aggregate scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

REPORTS = Path(__file__).resolve().parents[2] / "reports"
TABLES = REPORTS / "x5-comparison"
FIGURES = TABLES / "figures"
COLORS = ("#2f5296", "#a7471c")


def heatmaps(host, grid):
    hosts = ["CausalPFN", host]
    values = [grid.pivot(index="config", columns="reach", values=h).loc[grid.config.unique()] for h in hosts]
    gains = [v - v.loc["Original"] for v in values]
    limit = max(np.abs(v.values).max() for v in gains)
    fig, axes = plt.subplots(1, 4, figsize=(12, 7), layout="constrained", sharey=True)
    for ax, frame, h, kind in zip(axes, values + gains, hosts * 2, ["Score"] * 2 + ["Gain"] * 2, strict=True):
        absolute = kind == "Score"
        palette = plt.get_cmap("Blues" if absolute else "RdBu")
        norm = Normalize(0, max(v.values.max() for v in values)) if absolute else Normalize(-limit, limit)
        ax.imshow(frame, aspect="auto", cmap=palette, norm=norm)
        for (i, j), val in np.ndenumerate(frame.values):
            red, green, blue, _ = palette(norm(val))
            light = 0.21 * red + 0.72 * green + 0.07 * blue
            ax.text(
                j,
                i,
                f"{val:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if light < 0.54 else "#172027",
            )
        ax.set_title(f"{h}\n{kind}", fontsize=11)
        ax.set_xticks(range(len(frame.columns)), [f"{r:.0%}" for r in frame.columns])
        ax.set_yticks(range(len(frame)), frame.index)
        ax.set_xlabel("SMS reach")
        ax.tick_params(length=0)
    fig.suptitle("Incremental buyers per 1,000 SMS  ·  Gain relative to each model’s Original", fontsize=14)
    fig.savefig(FIGURES / f"{host.lower()}-grid.png", dpi=125, bbox_inches="tight")
    plt.close(fig)


def scatter(host, grid, validation, selected):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.15), layout="constrained")
    for ax, reach in zip(axes, (0.1, 0.3), strict=True):
        ax.set_title(f"{reach:.0%} SMS reach")
        for h, color, mark in zip(("CausalPFN", host), COLORS, ("o", "^"), strict=True):
            x = validation.query("host == @h and reach == @reach").set_index("config").validation_score
            y = grid[grid.reach.eq(reach)].set_index("config")[h].loc[x.index]
            winner = selected.query("host == @h and reach == @reach and selection == 'Best of 16'").iloc[0]
            ax.scatter(x, y, color=color, marker=mark, s=30, alpha=0.7, label=h)
            ax.scatter(x[winner.config], y[winner.config], marker="*", color=color, edgecolor="black", s=170)
            ax.annotate(
                winner.config,
                (x[winner.config], y[winner.config]),
                xytext=(-6, 8 if h == host else -14),
                textcoords="offset points",
                ha="right",
                color=color,
                fontsize=9,
                weight="bold",
            )
        ax.margins(x=0.13, y=0.22)
        ax.set_xlabel("Validation score")
        ax.set_ylabel("Evaluation score")
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Validation and evaluation scores  ·  Stars mark validation winners")
    fig.savefig(FIGURES / f"{host.lower()}-selection.png", dpi=125, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(REPORTS / "retailhero_abcd/kanite/grid.csv")
    validation = pd.read_csv(TABLES / "validation.csv")
    selected = pd.read_csv(TABLES / "selected.csv")
    for host in ("PTONet", "CHAUN", "KANITE"):
        heatmaps(host, grid)
        scatter(host, grid, validation, selected)
