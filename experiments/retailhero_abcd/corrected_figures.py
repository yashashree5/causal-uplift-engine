"""Plots for the five-fold X5 policy selection and its matched training seeds."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .chaun_config import CORE
from .notebook_grid import STYLES, annotated_panels

HOSTS = ("PTONet", "CHAUN")
REACHES = (0.10, 0.30)


def _yield_grid(scores, host):
    rows = scores.loc[scores.host.eq(host)]
    grid = rows.pivot(index="configuration", columns="reach", values="oof_yield").reindex(
        index=CORE, columns=REACHES
    )
    if not np.isfinite(grid.to_numpy()).all():
        raise ValueError(f"Expected held-out yields for all 16 configurations at both reaches for {host}")
    return grid


def configuration_yields(scores, host):
    """Show how the same configuration's mean yield and yield rank vary with SMS reach."""
    grid = _yield_grid(scores, host)
    ranks = grid.rank(ascending=False, method="min").astype(int)
    table = grid.rename(columns={r: f"{r:.0%} yield" for r in REACHES}).copy()
    for reach in REACHES:
        table[f"{reach:.0%} rank"] = ranks[reach]
    table["Rank improvement at 30%"] = ranks[0.10] - ranks[0.30]
    return table.rename_axis(columns=None)


def component_effects(scores, host):
    """Eight paired point differences per component and reach, including its full-model contrast."""
    grid = _yield_grid(scores, host)
    records = []
    for component in "ABCD":
        for included in CORE:
            if included == "Original" or component not in included:
                continue
            excluded = included.replace(component, "") or "Original"
            change = grid.loc[included] - grid.loc[excluded]
            for reach, gain in change.items():
                records.append((component, excluded, included, reach, gain))
    return pd.DataFrame(records, columns=["component", "without", "with", "reach", "gain"])


def component_figure(scores, host):
    """Describe how the feature's paired contribution varies with the other inputs present."""
    effects = component_effects(scores, host)
    groups = list("ABCD")
    labels = ["A · Basket history", "B · TabPFN", "C · Qwen3 8B", "D · Loyalty formulas"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharex=True, sharey=True, layout="constrained")
    for ax, reach in zip(axes, REACHES, strict=True):
        at_reach = effects[effects.reach.eq(reach)]
        ax.axvline(0, color="#758391", linestyle="--", linewidth=0.9)
        for y, component in enumerate(groups):
            rows = at_reach[at_reach.component.eq(component)]
            other = rows.loc[rows["with"].ne("ABCD"), "gain"]
            full_contrast = rows.loc[rows["with"].eq("ABCD"), "gain"].item()
            ax.hlines(y, rows.gain.min(), rows.gain.max(), linewidth=1.1, color="#cad3db")
            contexts = ax.scatter(other, np.full(len(other), y), marker="o", color="#8795a3", s=21,
                                  label="Other feature sets", zorder=2)
            full = ax.scatter(full_contrast, y, marker="s", s=49, facecolor="white", edgecolor="#273746",
                              linewidth=1.5, label="ABCD minus this feature", zorder=3)
            mean = ax.scatter(rows.gain.mean(), y, marker="D", s=37, color=STYLES[host][0],
                              label="Mean of eight pairs", zorder=4)
        ax.set(yticks=range(4), yticklabels=labels, ylim=(3.6, -0.6))
        ax.set_xlabel("Change in incremental buyers per 1,000 SMS", fontsize=9)
        ax.set_title(f"{reach:.0%} reach", loc="left", fontsize=11, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(f"Effect of adding one feature to {host} across eight matched pairs", fontsize=12)
    fig.legend(handles=[contexts, full, mean], loc="outside lower center", ncol=3,
               frameon=False, fontsize=9)
    return fig


def checkpoint_figure(reach_scores, scores, hosts=HOSTS, *, seed_count=10):
    """Compare inner tuning yield with outer holdout yield; stars use the published policy decision."""
    keys = ["host", "configuration", "reach", "seed"]
    selected = scores[scores.selected].set_index(["host", "reach"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([hosts, CORE, REACHES, range(1, seed_count + 1)], names=keys)
    columns = ["inner_tune_yield", "oof_yield"]
    measured = reach_scores[reach_scores.host.isin(hosts) & reach_scores.reach.isin(REACHES)]
    data = measured.set_index(keys, verify_integrity=True)[columns].reindex(expected)
    if len(measured) != len(expected) or not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"Expected inner and outer scores for {seed_count} seeds in every configuration")
    means = data.groupby(level=["host", "reach", "configuration"]).mean()
    fig, axes = plt.subplots(
        len(hosts), 2, squeeze=False, figsize=(8.5, 3.5 * len(hosts) + 0.6), layout="constrained"
    )
    for col, reach in enumerate(REACHES):
        at_reach = means.xs(reach, level="reach")
        lo = 5 * np.floor((at_reach.to_numpy().min() - 2) / 5)
        hi = 5 * np.ceil((at_reach.to_numpy().max() + 2) / 5)
        for row, host in enumerate(hosts):
            ax = axes[row, col]
            host_means = at_reach.loc[host]
            winner = selected.loc[(host, reach), "configuration"]
            other = host_means.drop(winner)
            inner, outer = host_means.loc[winner, ["inner_tune_yield", "oof_yield"]]
            line, = ax.plot([lo, hi], [lo, hi], "--", linewidth=0.9, color="#7b8995", label="Equal yield")
            dots = ax.scatter(other.inner_tune_yield, other.oof_yield, color="#6e8091", s=31, alpha=0.75,
                              label="Other configurations")
            star = ax.scatter(inner, outer, marker="*", s=165, color=STYLES[host][0],
                              edgecolors="#263746", linewidths=0.7, zorder=3, label="Selected on outer folds")
            ax.set_title(f"{host} · {reach:.0%} reach\n{winner} · {inner:.1f} inner, {outer:.1f} outer",
                         fontsize=10, loc="left")
            ax.set(aspect="equal", xlim=(lo, hi), ylim=(lo, hi))
            if row == len(hosts) - 1:
                ax.set_xlabel("Inner tuning yield · buyers per 1,000 SMS", fontsize=9)
            if col == 0:
                ax.set_ylabel("Outer held-out yield · buyers per 1,000 SMS", fontsize=9)
            ax.grid(alpha=0.16)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=[star, dots, line], loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    return fig


def selection_figure(scores, hosts=HOSTS):
    """Compare estimated gains and one-sided simultaneous lower bounds used for selection."""
    scores = scores.set_index(["host", "reach", "configuration"], verify_integrity=True)
    fig, axes = plt.subplots(
        1, len(hosts) * len(REACHES), squeeze=False, sharex=True, sharey=True,
        figsize=(5.7 * len(hosts), 5.4), layout="constrained",
    )
    y = np.arange(len(CORE))
    panels = [(host, reach) for host in hosts for reach in REACHES]
    for ax, (host, reach) in zip(axes[0], panels, strict=True):
        rows = scores.xs((host, reach), level=("host", "reach")).loc[list(CORE)]
        selected = rows.index[rows.selected].item()
        color = STYLES[host][0]
        additions = rows.index != "Original"
        ax.axvline(0, color="#526272", linestyle="--", linewidth=0.9)
        ax.hlines(y[additions], rows.simultaneous_lower[additions], rows.gain[additions],
                  color="#97a5b0", linewidth=1.4)
        ax.scatter(rows.simultaneous_lower[additions], y[additions], marker="|",
                   color="#4e6273", s=44, linewidths=1.3)
        ax.scatter(rows.gain, y, color="#53697a", s=22, zorder=3)
        ax.scatter(rows.at[selected, "gain"], rows.index.get_loc(selected), marker="*",
                   color=color, edgecolor="#172430", linewidth=0.65, s=130, zorder=4)
        ax.set_title(f"{host} · {reach:.0%} reach\nSelected {selected}",
                     loc="left", fontsize=11, color=color, weight="bold")
        ax.set(yticks=y, yticklabels=CORE, ylim=(len(CORE) - 0.4, -0.6))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.14)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0, 0].set_ylabel("Configuration")
    fig.suptitle("Five-fold policy selection\nGain over Original in incremental buyers per 1,000 SMS",
                 fontsize=13)
    handles = [
        Line2D([], [], linestyle="none", marker="o", color="#53697a", label="Estimated gain"),
        Line2D([], [], linestyle="none", marker="|", markersize=10, color="#4e6273",
               label="Adjusted 95% lower bound"),
        Line2D([], [], linestyle="none", marker="*", markersize=12, color="#344351", label="Selected"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
               fontsize=9 if len(hosts) > 1 else 8)
    return fig


def seed_gain_figure(fold_scores, reach, hosts=HOSTS, *, seed_count=10):
    """Plot each seed's fold-weighted gain over its own Original using a complete matched grid."""
    seeds = range(1, seed_count + 1)
    folds = range(1, 6)
    keys = ["host", "reach", "seed", "fold"]
    wide = fold_scores.pivot(index=keys, columns="configuration", values="oof_yield")
    expected = pd.MultiIndex.from_product(
        [fold_scores.host.unique(), REACHES, seeds, folds], names=keys
    )
    wide = wide.reindex(index=expected, columns=CORE)
    if len(fold_scores) != wide.size or not np.isfinite(wide.to_numpy()).all():
        raise ValueError(f"Expected complete scores for all 16 configurations, {seed_count} seeds and five folds")
    sizes = fold_scores[["fold", "customers"]].drop_duplicates().set_index("fold", verify_integrity=True)
    if not (sizes.customers > 0).all():
        raise ValueError("Each outer fold must have a positive customer count")
    weights = sizes.customers / sizes.customers.sum()
    paired = wide.sub(wide["Original"], axis=0)
    gains = paired.mul(weights, axis=0, level="fold").groupby(level=["host", "reach", "seed"]).sum()
    panels = {}
    limit = gains.abs().to_numpy().max()
    for host in hosts:
        frame = gains.xs((host, reach), level=("host", "reach")).T.loc[list(CORE), list(seeds)]
        frame.columns = [f"Seed {seed}" for seed in frame.columns]
        frame["Mean"] = frame.mean(axis=1, skipna=False)
        panels[host] = frame
    caption = "Incremental buyers per 1,000 SMS"
    fig = annotated_panels(
        panels, f"Out-of-fold gain over Original at {reach:.0%} reach\n{caption} · {seed_count} seeds",
        gains=True, limit=limit, width=8.2 if seed_count > 5 else 5.4, height=5.0,
        max_columns=1 if seed_count > 5 else 2,
    )
    for ax, host in zip(fig.axes, hosts, strict=True):
        ax.set_title(host, color=STYLES[host][0], weight="bold", fontsize=11)
        ax.axvline(len(panels[host].columns) - 1.5, color="#4e6273", linewidth=0.9)
    return fig


def fold_gain_figure(fold_scores, host, additions):
    """Show the matched gain for each observed seed and its mean within every customer fold."""
    host_rows = fold_scores.loc[fold_scores.host.eq(host)]
    colors = ["#0072B2", "#D55E00", "#009E73", "#8856A7", "#795548",
              "#A73763", "#046C70", "#9A761F", "#44577C", "#507830"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "p", "<", ">"]
    seeds = sorted(host_rows.seed.unique())
    if seeds not in (list(range(1, 6)), list(range(1, 11))):
        raise ValueError(f"Expected five or ten numbered seeds for {host}")
    offsets = np.linspace(-0.28, 0.28, len(seeds))
    mean_label = "Ten-seed mean" if len(seeds) == 10 else "Five-seed mean"
    folds = range(1, 6)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.4, 4.3), layout="constrained")
    for ax, reach in zip(axes, REACHES, strict=True):
        addition = additions.loc[reach]
        paired = host_rows.loc[host_rows.reach.eq(reach)].pivot(
            index=["fold", "seed"], columns="configuration", values="oof_yield"
        )
        gains = (paired[addition] - paired["Original"]).unstack("seed").loc[folds, seeds]
        if not np.isfinite(gains.to_numpy()).all():
            raise ValueError(f"Incomplete seed or fold scores for {host} at {reach:.0%} reach")
        ax.axhline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for seed, offset in zip(seeds, offsets, strict=True):
            ax.scatter(gains.index + offset, gains[seed], marker=markers[seed-1], color=colors[seed-1], s=34,
                       edgecolors="white", linewidths=0.5, zorder=3, label=f"Seed {seed}")
        ax.hlines(gains.mean(axis=1), gains.index - 0.31, gains.index + 0.31,
                  color="#273746", linewidth=2, zorder=2, label=mean_label)
        ax.set_title(f"{reach:.0%} reach · {addition}", loc="left", color=STYLES[host][0], weight="bold")
        ax.set(xticks=list(folds), xlim=(0.52, 5.48), xlabel="Held-out customer fold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Gain over Original\n(incremental buyers per 1,000 SMS)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6,
               frameon=False, fontsize=9)
    return fig
