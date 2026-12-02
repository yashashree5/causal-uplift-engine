"""X5 notebook figures from the published per-seed and aggregate tables."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .chaun_config import CORE, SEEDS
from .ten_seed_extension import NEW

SEED_LABELS = {seed: f"Seed {number}" for number, seed in enumerate(SEEDS, start=1)}

STYLES = {
    "CausalPFN": ("#315792", "o", (-7, -16)),
    "PTONet": ("#16714a", "s", (7, -15)),
    "CHAUN": ("#8a448b", "D", (7, 7)),
    "KANITE": ("#ae4d20", "^", (-7, 8)),
}


def ten_seed_yields(scores, selections, models, reach):
    """Compare the validation choice with Original for each matched challenger seed."""
    seeds = [*SEEDS, *NEW]
    values = scores[scores.reach.eq(reach)].pivot(
        index=["model", "configuration"], columns="seed", values="evaluation"
    ).loc[:, seeds]
    choices = selections[selections.reach.eq(reach)].set_index("model", verify_integrity=True)
    x = np.arange(1, len(seeds) + 1)
    fig, axes = plt.subplots(
        len(models), 2, squeeze=False, sharex=True, sharey="col", figsize=(10, 2.0 * len(models) + 0.9),
        layout="constrained",
    )
    # Use all challengers at this reach to keep scales consistent across notebooks.
    chosen = np.stack([values.loc[(h, c)] for h, c in choices.ten_seed_choice.items()])
    original = np.stack([values.loc[(h, "Original")] for h in choices.index])
    gain_limit = max(1, np.abs(chosen - original).max()) * 1.1
    for (absolute, gain), model in zip(axes, models, strict=True):
        choice = choices.at[model, "ten_seed_choice"]
        baseline = values.loc[(model, "Original")]
        selected = values.loc[(model, choice)]
        color = STYLES[model][0]
        absolute.vlines(x, baseline, selected, color="#98a2ad", linewidth=1.4)
        absolute.scatter(x, baseline, facecolor="white", edgecolor="#394552", s=60)
        absolute.scatter(x, selected, color=color, s=22)
        absolute.set(
            ylabel=f"{model} · {choice}",
            ylim=(min(original.min(), chosen.min()) - 5, max(original.max(), chosen.max()) + 5),
        )
        gain.axhline(0, color="#677786", linewidth=1)
        gain.vlines(x, 0, selected - baseline, color=color)
        gain.scatter(x, selected - baseline, color=color, s=20)
        gain.set_ylim(-gain_limit, gain_limit)
        for axis in (absolute, gain):
            axis.set_xticks(x)
            axis.grid(axis="y", alpha=0.16)
            axis.set_axisbelow(True)
    axes[0, 0].set_title("Evaluation yield")
    axes[0, 1].set_title("Gain over the same seed’s Original")
    for axis in axes[-1]:
        axis.set_xlabel("Training seed number")
    fig.suptitle(f"Historical ten-seed evaluation at {reach:.0%} reach · incremental buyers per 1,000 SMS")
    return fig


def selected_policy_gains(selected, challenger):
    """Plot the published differences between validation-selected policies."""
    challengers = selected.loc[selected.selection.eq("Best of 16")]
    rows = challengers.loc[challengers.host.eq(challenger)].set_index("reach").loc[[0.1, 0.3]]
    fig, ax = plt.subplots(figsize=(8.6, 2.6), layout="constrained")
    y = np.arange(len(rows))
    color, marker, _ = STYLES[challenger]
    ax.axvline(0, color="#677786", linewidth=1)
    ax.hlines(y, rows.low_95, rows.high_95, color=color, linewidth=2)
    ax.scatter(rows.gain, y, color=color, marker=marker, zorder=3)
    # Include every challenger so the same difference spans the same distance in each notebook.
    ax.update_datalim([(challengers.low_95.min(), 0), (challengers.high_95.max(), 1)])
    ax.autoscale_view()
    labels = [
        f"{reach:.0%} reach   {challenger} {row.config} vs CausalPFN {row.reference_config}"
        for reach, row in rows.iterrows()
    ]
    ax.set(yticks=y, yticklabels=labels, ylim=(1.5, -0.5), xlabel="Difference in buyers per 1,000 SMS")
    ax.set_title("Historical five-seed gain over augmented CausalPFN · paired 95% intervals")
    ax.grid(axis="x", alpha=0.2)
    return fig


def component_intervals(effects, models, reach):
    """Show the two published ways of measuring each block's contribution."""
    at_reach = effects.loc[effects.reach.eq(reach)]
    labels = ["A   History encoder", "B   TabPFN uplift", "C   Qwen3 8B uplift", "D   Fixed formulas"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, effect in zip(axes, ("Marginal", "Full minus removal"), strict=True):
        ax.axvline(0, color="#677786", linewidth=1)
        for model, offset in zip(models, (-0.14, 0.14), strict=True):
            rows = at_reach[(at_reach.model == model) & (at_reach.effect == effect)]
            rows = rows.set_index("component", verify_integrity=True).loc[list("ABCD")]
            y = np.arange(4) + offset
            color, marker, _ = STYLES[model]
            ax.hlines(y, rows.low_95, rows.high_95, color=color)
            ax.scatter(rows.gain, y, color=color, marker=marker, label=model, s=25, zorder=3)
        ax.set(title=effect, yticks=range(4), yticklabels=labels, xlabel="Gain in buyers per 1,000 SMS")
        ax.grid(axis="x", alpha=0.2)
    axes[0].update_datalim([(at_reach.low_95.min(), 0), (at_reach.high_95.max(), 3)])
    axes[0].autoscale_view()
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.suptitle(f"Historical five-seed component gains at {reach:.0%} SMS reach · paired 95% intervals")
    return fig


def _validation_scores(fits, chosen, model, reach):
    columns = [f"{part}_{reach:.0%}" for part in ("validation", "evaluation")]
    source = fits.loc[fits.model.eq(model)].set_index(["configuration", "seed"], verify_integrity=True)
    complete = source.loc[pd.MultiIndex.from_product([CORE, SEEDS]), columns]
    if len(complete) != len(source) or not np.isfinite(complete).all().all():
        raise ValueError(f"Incomplete five-seed scores for {model}")
    means = complete.groupby(level=0).mean().set_axis(["validation", "evaluation"], axis=1)
    winner = chosen[(chosen.host == model) & (chosen.reach == reach) & (chosen.selection != "Baseline")]
    config = winner.config.item()
    np.testing.assert_allclose(means.loc[config], winner[["validation", "evaluation"]].iloc[0])
    return means, config


def validation_figure(fits, chosen, models):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, reach in zip(axes, (0.1, 0.3), strict=True):
        for h in models:
            means, c = _validation_scores(fits, chosen, h, reach)
            x, y = means.loc[c]
            color, marker, offset = STYLES[h]
            ax.scatter(means.validation, means.evaluation, color=color, marker=marker, s=30, alpha=0.67, label=h)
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
        ax.set(title=f"{reach:.0%} SMS reach", xlabel="Validation yield", ylabel="Evaluation yield")
        ax.margins(x=0.16, y=0.22)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle("Historical five-seed validation and evaluation · incremental buyers per 1,000 SMS")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(models))
    return fig


def validation_by_model(fits, chosen, models):
    """Compare configurations in one panel per model, on equal axes within each reach."""
    fig, axes = plt.subplots(2, len(models), figsize=(11, 6.5), layout="constrained", squeeze=False)
    for row, reach in zip(axes, (0.10, 0.30), strict=True):
        panels = [_validation_scores(fits, chosen, model, reach) for model in models]
        values = np.concatenate([means.to_numpy().ravel() for means, _ in panels])
        low = 10 * np.floor((values.min() - 2) / 10)
        high = 10 * np.ceil((values.max() + 2) / 10)
        ticks = np.arange(np.ceil(low / 20) * 20, high + 1, 20)
        for ax, model, (means, config) in zip(row, models, panels, strict=True):
            color = STYLES[model][0]
            others = means.drop(config)
            equality, = ax.plot([low, high], [low, high], "--", linewidth=1, color="#87929d")
            dots = ax.scatter(others.validation, others.evaluation, s=25, color="#758495", alpha=0.73)
            x, y = means.loc[config]
            star = ax.scatter(x, y, marker="*", s=155, color=color, edgecolors="#172430", linewidths=0.8, zorder=3)
            ax.set_title(f"{model}   ·   {reach:.0%} reach", loc="left", color=color, weight="bold", fontsize=11)
            ax.text(0.02, 0.96, f"{config}   {x:.1f} → {y:.1f}", transform=ax.transAxes,
                    va="top", fontsize=10, weight="bold")
            ax.set(xlim=(low, high), ylim=(low, high), xticks=ticks, yticks=ticks, aspect="equal")
            ax.grid(alpha=0.15)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend([star, dots, equality], ["Validation-selected", "Other configuration", "Equal yield"],
               loc="outside upper center", ncol=3, frameon=False)
    fig.supxlabel("Validation yield · incremental buyers per 1,000 SMS", fontsize=11)
    fig.supylabel("Evaluation yield · incremental buyers per 1,000 SMS", fontsize=11)
    return fig


def annotated_panels(panels, title, *, gains, limit, width, height, max_columns=2):
    """Draw panels with a shared scale, labeling measured cells and shading missing ones."""
    columns = min(max_columns, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(width * columns, height * rows), layout="constrained", squeeze=False
    )
    limit = limit or 1.0
    cmap = plt.get_cmap("RdBu" if gains else "Blues").with_extremes(bad="#ebedf0")
    norm = plt.Normalize(-limit if gains else 0, limit)
    for ax, (label, frame) in zip(axes.flat, panels.items(), strict=True):
        ax.imshow(frame, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(label)
        ax.set_xticks(range(frame.shape[1]), frame.columns, fontsize=8)
        ax.set_yticks(range(frame.shape[0]), frame.index, fontsize=8)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=4)
        for (i, j), v in np.ndenumerate(frame.to_numpy()):
            if np.isnan(v):
                continue
            red, green, blue, _ = cmap(norm(v))
            color = "white" if 0.21 * red + 0.72 * green + 0.07 * blue < 0.5 else "#172430"
            ax.text(
                j, i, f"{v:+.1f}" if gains else f"{v:.1f}", color=color, ha="center", va="center", fontsize=8
            )
    fig.suptitle(title, fontsize=13)
    return fig


def seed_panels(scores, models, reach):
    at_reach = scores[scores.reach.eq(reach)]
    all_scores = at_reach.pivot(index=["model", "seed"], columns="configuration", values="evaluation")
    limit = all_scores.sub(all_scores["Original"], axis=0).abs().max().max()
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
        panels[h] = gains.rename(columns=SEED_LABELS)
    return annotated_panels(
        panels,
        f"Historical evaluation · per-seed gain over Original at {reach:.0%} reach · buyers per 1,000 SMS",
        gains=True,
        limit=limit,
        width=5.7,
        height=5.2,
    )


def score_panels(ranges, models, column):
    if column not in ("mean", "gain"):
        raise ValueError("Choose 'mean' for evaluation yield or 'gain' for the difference from Baseline.")
    panels = {}
    for h in models:
        frame = (
            ranges[ranges.model.eq(h)]
            .pivot(index="configuration", columns="reach", values=column)
            .loc[list(CORE)]
        )
        frame.columns = [f"{r:.0%}" for r in frame.columns]
        panels[h] = frame
    title = "five-seed mean evaluation yield" if column == "mean" else "five-seed mean gain over Original"
    return annotated_panels(
        panels, "Historical " + title + " · buyers per 1,000 SMS", gains=column == "gain",
        limit=ranges[column].abs().max(), width=5, height=5,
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
    fig.suptitle(f"Historical five-seed gain over Original at {reach:.0%} reach · paired 95% intervals")
    return fig
