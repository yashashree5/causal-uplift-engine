"""Five-seed configuration views for the X5 notebooks, from published aggregate tables."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .chaun_config import CORE, SEEDS

STYLES = {
    "CausalPFN": ("#315792", "o", (-7, -16)),
    "PTONet": ("#16714a", "s", (7, -15)),
    "CHAUN": ("#8a448b", "D", (7, 7)),
    "KANITE": ("#ae4d20", "^", (-7, 8)),
}


def validation_figure(fits, chosen, models):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, reach in zip(axes, (0.1, 0.3), strict=True):
        xcol, ycol = [f"{part}_{reach:.0%}" for part in ("validation", "evaluation")]
        for h in models:
            source = fits.loc[fits.model.eq(h)].set_index(["configuration", "seed"], verify_integrity=True)
            complete = source.loc[pd.MultiIndex.from_product([CORE, SEEDS]), [xcol, ycol]]
            if len(complete) != len(source) or not np.isfinite(complete).all().all():
                raise ValueError(f"Incomplete five-seed scores for {h}")
            means = complete.groupby(level=0).mean()
            winners = chosen[(chosen.host == h) & (chosen.reach == reach) & (chosen.selection != "Baseline")]
            c = winners.config.item()
            x, y = means.loc[c]
            np.testing.assert_allclose([x, y], winners[["validation", "evaluation"]].iloc[0])
            color, marker, offset = STYLES[h]
            ax.scatter(means[xcol], means[ycol], color=color, marker=marker, s=30, alpha=0.67, label=h)
            ax.scatter(x, y, color=color, marker="*", s=165, edgecolors="#182533", zorder=3)
            ax.annotate(
                c,
                (x, y),
                xytext=offset,
                textcoords="offset points",
                color=color,
                ha="right" if offset[0] < 0 else "left",
                fontsize=9,
                weight="bold",
            )
        ax.set(title=f"{reach:.0%} SMS reach", xlabel="Mean validation yield", ylabel="Mean evaluation yield")
        ax.margins(x=0.16, y=0.22)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(models))
    return fig


def annotated_panels(panels, title, *, gains, width, height):
    """Draw comparable panels with one scale and labels on every cell."""
    columns = min(2, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(width * columns, height * rows), layout="constrained", squeeze=False
    )
    limit = max(float(np.abs(frame.to_numpy()).max()) for frame in panels.values()) or 1.0
    cmap = plt.get_cmap("RdBu" if gains else "Blues")
    norm = plt.Normalize(-limit if gains else 0, limit)
    for ax, (label, frame) in zip(axes.flat, panels.items(), strict=True):
        ax.imshow(frame, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(label)
        ax.set_xticks(range(frame.shape[1]), frame.columns, fontsize=8)
        ax.set_yticks(range(frame.shape[0]), frame.index, fontsize=8)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=4)
        for (i, j), v in np.ndenumerate(frame.to_numpy()):
            red, green, blue, _ = cmap(norm(v))
            color = "white" if 0.21 * red + 0.72 * green + 0.07 * blue < 0.5 else "#172430"
            ax.text(
                j, i, f"{v:+.1f}" if gains else f"{v:.1f}", color=color, ha="center", va="center", fontsize=8
            )
    fig.suptitle(title, fontsize=13)
    return fig


def seed_panels(scores, models, reach):
    panels = {}
    for h in models:
        subset = scores[(scores.model == h) & (scores.reach == reach)]
        values = subset.pivot(index="configuration", columns="seed", values="evaluation").reindex(
            index=CORE, columns=SEEDS
        )
        if len(subset) != values.size or not np.isfinite(values).all().all():
            raise ValueError(f"Expected 16 configurations and all five seeds for {h} at {reach:.0%}")
        gains = values.subtract(values.loc["Original"])
        gains["Mean"] = gains.mean(axis=1)
        panels[h] = gains
    return annotated_panels(
        panels,
        f"Per-seed gain over Baseline at {reach:.0%} reach · buyers per 1,000 SMS",
        gains=True,
        width=5.7,
        height=5.2,
    )


def score_panels(ranges, models, column):
    panels = {}
    for h in models:
        frame = (
            ranges[ranges.model.eq(h)]
            .pivot(index="configuration", columns="reach", values=column)
            .loc[list(CORE)]
        )
        frame.columns = [f"{r:.0%}" for r in frame.columns]
        panels[h] = frame
    title = "Five-seed mean evaluation yield" if column == "mean" else "Five-seed mean gain over Baseline"
    return annotated_panels(
        panels, title + " · buyers per 1,000 SMS", gains=column == "gain", width=5, height=5
    )


def gain_intervals(ranges, models, reach):
    fig, axes = plt.subplots(1, len(models), figsize=(10, 5), sharex=True, sharey=True, layout="constrained")
    for ax, model in zip(axes, models, strict=True):
        subset = ranges[(ranges.model == model) & (ranges.reach == reach)]
        data = subset.set_index("configuration").loc[list(CORE)]
        y = np.arange(len(data))
        color = STYLES[model][0]
        ax.hlines(y, data.gain_low_95, data.gain_high_95, color=color)
        ax.scatter(data.gain, y, color=color, s=24)
        ax.axvline(0, color="#677786", linewidth=1)
        ax.set(title=model, yticks=y, yticklabels=data.index, xlabel="Gain in buyers per 1,000 SMS")
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.suptitle(f"Gain over Baseline at {reach:.0%} reach with paired 95% intervals")
    return fig
