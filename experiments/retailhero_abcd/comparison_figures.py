"""Refresh the historical pairwise figures or the corrected summary's report images."""

import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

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
            winner = selected.query("host == @h and reach == @reach and selection != 'Baseline'").iloc[0]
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
    fig.suptitle("Stars mark the best augmented CausalPFN and the selected challenger")
    fig.savefig(FIGURES / f"{host.lower()}-selection.png", dpi=125, bbox_inches="tight")
    plt.close(fig)


def export_corrected_summary(notebook, destination):
    """Copy the executed summary figures so the report displays the same charts."""
    cells = [c for c in json.loads(notebook.read_bytes())["cells"] if c["cell_type"] == "code"]
    figure_files = {
        "selection_figure": ("corrected-oof-selection.png",),
        "seed_gain_figure": ("corrected-oof-seed-gains-10pct.png", "corrected-oof-seed-gains-30pct.png"),
    }
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        staged = Path(tmp)
        for function, names in figure_files.items():
            outputs = [o for c in cells if f"{function}(" in "".join(c["source"]) for o in c["outputs"]]
            images = [o["data"]["image/png"] for o in outputs if "image/png" in o.get("data", {})]
            if len(images) != len(names):
                raise ValueError(f"Execute the summary notebook to produce {len(names)} {function} plots")
            for name, encoded in zip(names, images, strict=True):
                (staged / name).write_bytes(base64.b64decode("".join(encoded), validate=True))
        for path in staged.iterdir():
            path.replace(destination / path.name)


STABLE_FIGURES = {
    "baseline-overview": "stable-test-overview.png",
    "baseline-reach": "stable-test-reach.png",
    "pooled-policies": "stable-pooled-policies.png",
    "classical": "stable-versus-classical.png",
}
# The semester 1 summary shows a subset of the models, so its charts come from its own notebook.
SEMESTER_NOTEBOOK = "retailhero_semester_1_summary.ipynb"
SEMESTER_FIGURES = {
    "scoring": "semester-1-scoring.png",
    "glance": "semester-1-pooled-gains.png",
    "variants": "semester-1-causalpfn-features.png",
    "causalpfn-curves": "semester-1-scoring-causalpfn.png",
    "nets": "semester-1-ptonet-tabpfn-features.png",
    "ptonet-curves": "semester-1-scoring-ptonet.png",
    "tabpfn-curves": "semester-1-scoring-tabpfn.png",
    "llm": "semester-1-llm-alone.png",
    "classical": "semester-1-versus-classical.png",
    "model-curves": "semester-1-scoring-models.png",
    "reach": "semester-1-reach.png",
    "cohorts": "semester-1-customer-groups.png",
    "firmness": "semester-1-seeds.png",
    "cuped": "semester-1-cuped.png",
    "cuped-change": "semester-1-cuped-change.png",
}


def export_stable_summary(notebook, destination, figures=None):
    """Copy a notebook's charts of the latest run, so the report shows what the notebook executed."""
    figures = STABLE_FIGURES if figures is None else figures
    cells = {c["id"]: c for c in json.loads(notebook.read_bytes())["cells"] if c["cell_type"] == "code"}
    destination.mkdir(parents=True, exist_ok=True)
    for cell_id, name in figures.items():
        images = [o["data"]["image/png"] for o in cells[cell_id]["outputs"] if "image/png" in o.get("data", {})]
        if not images:
            raise ValueError(f"Execute {notebook.name} to produce the {cell_id} chart")
        (destination / name).write_bytes(base64.b64decode("".join(images[0]), validate=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected", action="store_true", help="Export the archived summary's figures")
    parser.add_argument("--stable", action="store_true", help="Export the model summary's figures")
    parser.add_argument("--semester", action="store_true", help="Export the semester 1 summary's figures")
    args = parser.parse_args()
    if args.semester:
        export_stable_summary(REPORTS.parent / "notebooks" / SEMESTER_NOTEBOOK, FIGURES, SEMESTER_FIGURES)
        return
    if args.stable:
        export_stable_summary(REPORTS.parent / "notebooks/retailhero_model_summary.ipynb", FIGURES)
        return
    if args.corrected:
        export_corrected_summary(REPORTS.parent / "notebooks/archive/retailhero_earlier_studies_summary.ipynb", FIGURES)
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(REPORTS / "retailhero_abcd/kanite/grid.csv")
    validation = pd.read_csv(TABLES / "validation.csv")
    selected = pd.read_csv(TABLES / "selected.csv")
    for host in ("PTONet", "CHAUN", "KANITE"):
        heatmaps(host, grid)
        scatter(host, grid, validation, selected)


if __name__ == "__main__":
    main()
