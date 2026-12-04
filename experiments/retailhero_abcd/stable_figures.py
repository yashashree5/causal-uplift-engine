"""Tables and plots of the stable X5 study for the notebooks: out-of-fold selection, test claims and seed spread.

The stable study fits PTONet and CHAUN with one loss-based checkpoint rule on ten seeds, adds CausalPFN as a third host,
ranks customers by the average of their ten seed ranks, and confirms preregistered claims on 40,008 test customers.
Qini is the primary measure. Its intervals come from the joint customer-and-seed bootstrap. Yield intervals use the
customer-only bootstrap because rebuilding the ensemble from resampled seeds shifts top-k yields away from the point
estimate.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.lines import Line2D

from .notebook_grid import STYLES, annotated_panels

# CORE is the list of reported configurations: Original and every combination of the reported feature blocks.
from .stable_reported import REPORTED as CORE

HOSTS = ("PTONet", "CHAUN", "CausalPFN")
# KANITE was fitted and scored with the study's code after the study's test results were known. It is not part of
# the preregistered comparison, so the study's own tables keep the three hosts above.
KANITE = "KANITE"
# TabPFN, X Learner and DA Learner were added after a review of the study, in the same design.
ADDED = ("TabPFN", "X Learner", "DA Learner")
CLASSICAL = ("X Learner", "DA Learner")
ALL_HOSTS = ("PTONet", "CHAUN", KANITE, "CausalPFN", *ADDED)
EXTRA_TABLES = (("stable-kanite-", (KANITE,)), ("stable-added-", ADDED))
SINGLE_FIT = ("CausalPFN", "Qwen3 8B")  # Fitted once, so there is no seed-by-seed comparison.
TEN_SEEDS = tuple(host for host in ALL_HOSTS if host not in SINGLE_FIT)
STYLES = {**STYLES, "TabPFN": ("#0e7f86", "v", (7, 7)), "X Learner": ("#b23a5c", "X", (7, 7)),
          "DA Learner": ("#4a4f57", "h", (7, 7))}
MEASURES = {"qini": "Qini", "yield_10": "10% yield", "yield_30": "30% yield"}
INTERVAL = {"qini": "joint", "yield_10": "customer", "yield_30": "customer"}
QINI_UNIT = "Incremental buyers per 1,000 customers above random targeting"


def read_table(tables, name):
    """One published table of the stable study with the rows of the models fitted after it appended.

    Their tables are published beside the study's as ``stable-kanite-...`` and ``stable-added-...`` with the same
    columns.
    """
    frame = pd.read_csv(Path(tables) / name)
    parts = [frame]
    for prefix, hosts in EXTRA_TABLES:
        extra = Path(tables) / name.replace("stable-", prefix, 1)
        if not extra.is_file():
            raise FileNotFoundError(f"No {extra.name} beside {name}")
        more = pd.read_csv(extra)
        more = more[more.host.isin(hosts)]
        if "configuration" in more.columns:  # A stored score used alone as a ranking is not one of a model's policies.
            more = more[more.configuration.isin(CORE)]
        if "rule" in frame.columns and "rule" not in more.columns:
            more = more.assign(rule="Lowest tune loss")
        if set(more.columns) != set(frame.columns):
            raise ValueError(f"{extra.name} has other columns: {sorted(set(more.columns) ^ set(frame.columns))}")
        parts.append(more[frame.columns])
    return pd.concat(parts, ignore_index=True)


def _label(row):
    left = f"{row.host} {row.configuration}"
    right = (f"{row.reference_host} {row.reference}" if row.reference_host != row.host else row.reference)
    return f"{left} vs {right}"


def oof_selection(scores):
    """For each host and measure: Original's ensemble value, the leading addition and the selected policy."""
    joint = scores[scores.bootstrap.eq("joint")]
    rows = []
    for (host, measure), group in joint.groupby(["host", "measure"], sort=False):
        group = group.set_index("configuration", verify_integrity=True)
        leader = group.drop("Original").gain.idxmax()
        rows.append({
            "Model": host, "Measure": MEASURES[measure], "Original": group.at["Original", "value"],
            "Leading addition": leader, "Its gain": group.at[leader, "gain"],
            "Adjusted 95% lower bound": group.at[leader, "simultaneous_lower"],
            "Selected": group.index[group.selected].item(),
        })
    table = pd.DataFrame(rows)
    table["Measure"] = pd.Categorical(table.Measure, list(MEASURES.values()), ordered=True)
    table["Model"] = pd.Categorical(table.Model, [h for h in ALL_HOSTS if table.Model.eq(h).any()], ordered=True)
    return table.sort_values(["Measure", "Model"]).set_index(["Measure", "Model"])


def claims_table(claims):
    """The preregistered claims with their test gain, interval, seed agreement and Holm-adjusted p-value."""
    rows = []
    for row in claims.itertuples():
        kind = INTERVAL[row.measure]
        rows.append({
            "Family": f"{row.family.capitalize()} · {MEASURES[row.measure]}", "Claim": row.claim,
            "Comparison": _label(row), "Gain": row.gain,
            "95% interval": f"{getattr(row, f'{kind}_low'):+.2f} to {getattr(row, f'{kind}_high'):+.2f}",
            "Seeds better": "one fit" if row.host == "CausalPFN" else f"{row.seeds_better}/10",
            "Unadjusted p": getattr(row, f"{kind}_p"), "Holm p": row.holm_p, "Confirmed": "Yes" if row.confirmed else "No",
        })
    return pd.DataFrame(rows).set_index(["Family", "Comparison"])


def claims_figure(claims, family="primary"):
    """Forest plot of one claim family with its two-sided 95% bootstrap intervals."""
    rows = claims[claims.family.eq(family)].reset_index(drop=True)
    measure = rows.measure.unique().item()
    kind = INTERVAL[measure]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.6, 0.48 * len(rows) + 1.5), layout="constrained")
    ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
    for i, row in rows.iterrows():
        color = STYLES[row.host][0]
        ax.hlines(i, row[f"{kind}_low"], row[f"{kind}_high"], color=color, linewidth=2, alpha=0.55)
        ax.scatter(row.gain, i, color=color, marker=STYLES[row.host][1], s=48, zorder=3,
                   edgecolors="white", linewidths=0.6)
        note = f"Holm p {row.holm_p:.2f}" if row.holm_p < 1 else "Holm p 1"
        ax.annotate(note, (1, i), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color="#4e6273")
    ax.set(yticks=y, yticklabels=[_label(r) for r in rows.itertuples()], ylim=(len(rows) - 0.5, -0.5))
    unit = QINI_UNIT if measure == "qini" else "Incremental buyers per 1,000 SMS"
    ax.set_xlabel(f"Test gain in {MEASURES[measure]} · {unit.lower()}", fontsize=9)
    ax.set_title(f"Preregistered {family} claims on 40,008 test customers\n"
                 f"Point gain and {kind}-bootstrap 95% interval · Holm-adjusted p at right",
                 loc="left", fontsize=11)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return fig


def transfer_table(scores, test_scores, measure="qini", hosts=HOSTS):
    """Pair every addition's out-of-fold gain over its host's Original with its gain on the test customers."""
    oof = scores[scores.bootstrap.eq("joint") & scores.measure.eq(measure) & scores.configuration.ne("Original")
                 & scores.host.isin(hosts)]
    test = test_scores[test_scores.measure.eq(measure) & test_scores.reference_host.eq(test_scores.host)
                       & test_scores.reference.eq("Original") & test_scores.configuration.ne("Original")]
    kind = INTERVAL[measure]
    test = test[["host", "configuration", "gain", f"{kind}_low", f"{kind}_high"]].rename(
        columns={"gain": "test_gain", f"{kind}_low": "test_low", f"{kind}_high": "test_high"})
    paired = oof[["host", "configuration", "gain", "simultaneous_lower"]].rename(columns={"gain": "oof_gain"})
    paired = paired.merge(test, on=["host", "configuration"], validate="one_to_one")
    if len(paired) != len(hosts) * (len(CORE) - 1):
        raise ValueError(f"Expected {len(CORE) - 1} additions for each of the {len(hosts)} models")
    return paired


def _panels(count, columns=4, width=11.4, height=4.2, **kwargs):
    """A grid of panels with at most ``columns`` in a row; the panels beyond ``count`` are hidden."""
    columns = min(columns, count)
    rows = (count + columns - 1) // columns
    fig, grid = plt.subplots(rows, columns, figsize=(width, height * rows), layout="constrained", squeeze=False,
                             **kwargs)
    for ax in grid.flat[count:]:
        ax.set_visible(False)
    return fig, list(grid.flat[:count])


def transfer_figure(scores, test_scores, measure="qini", hosts=HOSTS):
    """Does an addition's out-of-fold gain predict its test gain? One panel per host."""
    paired = transfer_table(scores, test_scores, measure, hosts)
    lo = np.floor(min(paired.oof_gain.min(), paired.test_gain.min())) - 0.5
    hi = np.ceil(max(paired.oof_gain.max(), paired.test_gain.max())) + 0.5
    fig, axes = _panels(len(hosts), height=4.2 if len(hosts) <= 4 else 3.4, sharex=True, sharey=True)
    for ax, host in zip(axes, hosts, strict=True):
        rows = paired[paired.host.eq(host)]
        color, marker, _ = STYLES[host]
        ax.axhline(0, color="#8a97a3", linewidth=0.8)
        ax.axvline(0, color="#8a97a3", linewidth=0.8)
        ax.plot([lo, hi], [lo, hi], "--", color="#7b8995", linewidth=0.9)
        ax.scatter(rows.oof_gain, rows.test_gain, color=color, marker=marker, s=34, zorder=3,
                   edgecolors="white", linewidths=0.5)
        for row in rows.itertuples():
            ax.annotate(row.configuration, (row.oof_gain, row.test_gain), xytext=(4, 3),
                        textcoords="offset points", fontsize=8, color="#273746")
        ax.set_title(host, loc="left", color=color, weight="bold", fontsize=10)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Test gain over Original", fontsize=9)
    fig.supxlabel("Out-of-fold gain over Original · the dashed line marks equal gains", fontsize=9)
    fig.suptitle(f"{MEASURES[measure]} gain of each of the {len(CORE) - 1} additions, out of fold and on test",
                 fontsize=11)
    return fig


def test_gain_figure(test_scores, claims, host, measures=("qini", "yield_30")):
    """Every addition against the host's own Original on the test customers; outlined points are preregistered."""
    claimed = set(claims.loc[claims.host.eq(host) & claims.reference_host.eq(host)
                             & claims.reference.eq("Original"), "configuration"])
    color, marker, _ = STYLES[host]
    fig, axes = plt.subplots(1, len(measures), figsize=(4.6 * len(measures) + 0.6, 5.2), sharey=True,
                             layout="constrained", squeeze=False)
    additions = [c for c in CORE if c != "Original"]
    y = np.arange(len(additions))
    for ax, measure in zip(axes[0], measures, strict=True):
        kind = INTERVAL[measure]
        rows = test_scores[test_scores.host.eq(host) & test_scores.reference_host.eq(host)
                           & test_scores.reference.eq("Original") & test_scores.measure.eq(measure)]
        rows = rows.set_index("configuration", verify_integrity=True).loc[additions]
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        ax.hlines(y, rows[f"{kind}_low"], rows[f"{kind}_high"], color="#a9b5bf", linewidth=1.5)
        filled = [c in claimed for c in additions]
        ax.scatter(rows.gain, y, color=[color if f else "white" for f in filled], edgecolors=color,
                   marker=marker, s=40, linewidths=1.3, zorder=3)
        ax.set(yticks=y, yticklabels=additions, ylim=(len(additions) - 0.4, -0.6))
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"Gain over Original · {unit}", fontsize=9)
        ax.set_title(f"{MEASURES[measure]} · {kind} bootstrap 95%", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], linestyle="none", marker=marker, color=color, label="Preregistered contrast"),
               Line2D([], [], linestyle="none", marker=marker, markerfacecolor="white", color=color,
                      label="Descriptive only")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"{host} on 40,008 test customers · gain of each addition over {host} Original", fontsize=11,
                 color=color, weight="bold")
    return fig


def seed_spread(seed_scores, hosts=("PTONet", "CHAUN")):
    """Seed-to-seed standard deviation of each addition's gain over Original, averaged over the additions."""
    rows = seed_scores[seed_scores.host.isin(hosts)]
    out = {}
    for measure, name in MEASURES.items():
        wide = rows.pivot_table(index=["rule", "host", "seed"], columns="configuration", values=measure)
        gains = wide.sub(wide["Original"], axis=0).drop(columns="Original")
        out[name] = gains.groupby(level=["rule", "host"]).std().mean(axis=1)
    table = pd.DataFrame(out).unstack("rule")
    table.columns = table.columns.set_names(["Measure", "Checkpoint rule"])
    return table.reindex(list(hosts)).rename_axis("Model")


BASELINE = ("CausalPFN", "Original")
ROLES = {"qini": "primary", "yield_30": "secondary", "yield_10": "exploratory"}


def _against_baseline(test_scores, host, measure):
    """One host's test contrasts with CausalPFN Original for one measure, in design order."""
    rows = test_scores[test_scores.host.eq(host) & test_scores.reference_host.eq(BASELINE[0])
                       & test_scores.reference.eq(BASELINE[1]) & test_scores.measure.eq(measure)]
    rows = rows.set_index("configuration", verify_integrity=True)
    return rows.loc[[c for c in CORE if (host, c) != BASELINE]]


def baseline_values(test_scores):
    """CausalPFN Original's own test value on each measure."""
    rows = test_scores[test_scores.reference_host.eq(BASELINE[0]) & test_scores.reference.eq(BASELINE[1])]
    values = rows.groupby("measure").reference_value.agg(["min", "max"])
    if not np.allclose(values["min"], values["max"]):
        raise ValueError("The baseline value differs between contrasts")
    return values["min"].rename(index=MEASURES).reindex(list(MEASURES.values())).rename("CausalPFN Original")


def baseline_table(test_scores, host):
    """Every configuration of one host against CausalPFN Original on the 40,008 test customers."""
    parts = {}
    for measure, name in MEASURES.items():
        rows, kind = _against_baseline(test_scores, host, measure), INTERVAL[measure]
        parts[name] = pd.DataFrame({
            "Value": rows.value, "Gain": rows.gain,
            "95% interval": [f"{lo:+.2f} to {hi:+.2f}"
                             for lo, hi in zip(rows[f"{kind}_low"], rows[f"{kind}_high"], strict=True)],
        })
    table = pd.concat(parts, axis=1)
    seeds = _against_baseline(test_scores, host, "qini").seeds_better
    table[("Qini", "Seeds ahead")] = "one fit" if host in SINGLE_FIT else seeds.astype(str) + "/10"
    columns = [(name, column) for name in MEASURES.values()
               for column in ("Value", "Gain", "95% interval", "Seeds ahead") if (name, column) in table]
    return table[columns].rename_axis(f"{host} configuration")


def baseline_figure(test_scores, claims, host, measures=("qini", "yield_30", "yield_10")):
    """Test gain of each configuration of one host over CausalPFN Original; filled points are preregistered."""
    claimed = set(claims.loc[claims.host.eq(host) & claims.reference_host.eq(BASELINE[0])
                             & claims.reference.eq(BASELINE[1]), "configuration"])
    color, marker, _ = STYLES[host]
    fig, axes = plt.subplots(1, len(measures), figsize=(4.1 * len(measures) + 0.8, 5.4), sharey=True,
                             layout="constrained", squeeze=False)
    for ax, measure in zip(axes[0], measures, strict=True):
        kind = INTERVAL[measure]
        rows = _against_baseline(test_scores, host, measure)
        y = np.arange(len(rows))
        registered = claimed if measure in claims.measure.values else set()
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        ax.hlines(y, rows[f"{kind}_low"], rows[f"{kind}_high"], color="#a9b5bf", linewidth=1.5)
        ax.scatter(rows.gain, y, color=[color if c in registered else "white" for c in rows.index],
                   edgecolors=color, marker=marker, s=40, linewidths=1.3, zorder=3)
        ax.set(yticks=y, yticklabels=rows.index, ylim=(len(rows) - 0.4, -0.6))
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"Gain over CausalPFN Original · {unit}", fontsize=9)
        ax.set_title(f"{MEASURES[measure]} ({ROLES[measure]}) · {kind} bootstrap 95%", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], linestyle="none", marker=marker, color=color, label="Preregistered contrast"),
               Line2D([], [], linestyle="none", marker=marker, markerfacecolor="white", color=color,
                      label="Descriptive only")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"{host} on 40,008 test customers · gain of each configuration over CausalPFN Original",
                 fontsize=11, color=color, weight="bold")
    return fig


def baseline_transfer(oof_versus, oof_scores, test_scores, host):
    """Out-of-fold and test gain over CausalPFN Original for every configuration of one host.

    PTONet and CHAUN rows come from the out-of-fold contrasts with CausalPFN. CausalPFN's additions come from its own
    out-of-fold scores, where the reference is already CausalPFN Original.
    """
    source = oof_scores if host == BASELINE[0] else oof_versus
    parts = {}
    for measure, name in MEASURES.items():
        oof = source[source.host.eq(host) & source.measure.eq(measure) & source.bootstrap.eq(INTERVAL[measure])]
        oof = oof.set_index("configuration", verify_integrity=True)
        test = _against_baseline(test_scores, host, measure)
        parts[name] = pd.DataFrame({
            "Out-of-fold gain": oof.gain.reindex(test.index),
            "Adjusted lower bound": oof.simultaneous_lower.reindex(test.index), "Test gain": test.gain,
        })
    return pd.concat(parts, axis=1).rename_axis(f"{host} configuration")


def baseline_transfer_figure(transfer, host):
    """Out-of-fold gain against test gain over CausalPFN Original, one panel per measure."""
    color, marker, _ = STYLES[host]
    names = list(MEASURES.values())
    fig, axes = plt.subplots(1, len(names), figsize=(11.4, 4.1), layout="constrained")
    for ax, name in zip(axes, names, strict=True):
        rows = transfer[name]
        lo = min(rows["Out-of-fold gain"].min(), rows["Test gain"].min(), 0)
        hi = max(rows["Out-of-fold gain"].max(), rows["Test gain"].max(), 0)
        pad = 0.08 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        ax.axhline(0, color="#8a97a3", linewidth=0.8)
        ax.axvline(0, color="#8a97a3", linewidth=0.8)
        ax.plot([lo, hi], [lo, hi], "--", color="#7b8995", linewidth=0.9)
        ax.scatter(rows["Out-of-fold gain"], rows["Test gain"], color=color, marker=marker, s=34, zorder=3,
                   edgecolors="white", linewidths=0.5)
        for configuration, row in rows.iterrows():
            ax.annotate(configuration, (row["Out-of-fold gain"], row["Test gain"]), xytext=(4, 3),
                        textcoords="offset points", fontsize=7, color="#273746")
        ax.set_title(name, loc="left", fontsize=10)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test gain over CausalPFN Original", fontsize=9)
    fig.supxlabel("Out-of-fold gain over CausalPFN Original · the dashed line marks equal gains", fontsize=9)
    fig.suptitle(f"{host} · does a lead over the baseline out of fold carry to the test customers?", fontsize=11,
                 color=color, weight="bold")
    return fig


CHECKPOINT_RULES = ("Highest tune yield at one reach", "Lowest tune loss")
CHECKPOINT_REACHES = (0.1, 0.3)


def _checkpoint_means(diagnostics, previous, host):
    """Ten-seed mean tuning and held-out yield of each configuration under both checkpoint rules."""
    parts = []
    for rule, frame in zip(CHECKPOINT_RULES, (previous, diagnostics), strict=True):
        # The earlier rule's table also holds configurations that are not reported.
        rows = frame[frame.host.eq(host) & frame.reach.isin(CHECKPOINT_REACHES) & frame.configuration.isin(CORE)]
        counts = rows.groupby(["configuration", "reach"]).seed.nunique()
        if len(counts) != len(CORE) * len(CHECKPOINT_REACHES) or not counts.eq(10).all():
            raise ValueError(f"Expected ten seeds for each {host} configuration under: {rule}")
        means = rows.groupby(["reach", "configuration"])[["inner_tune_yield", "oof_yield"]].mean()
        parts.append(means.assign(rule=rule))
    return pd.concat(parts).set_index("rule", append=True)


def checkpoint_gaps(diagnostics, previous, host):
    """How far tuning-split yield sits above held-out yield under each checkpoint rule, over the configurations."""
    means = _checkpoint_means(diagnostics, previous, host)
    means["gap"] = means.inner_tune_yield - means.oof_yield
    table = means.groupby(level=["reach", "rule"]).agg(
        tuning=("inner_tune_yield", "mean"), held_out=("oof_yield", "mean"), gap=("gap", "mean"),
        smallest=("gap", "min"), largest=("gap", "max"))
    table = table.reindex(pd.MultiIndex.from_product([CHECKPOINT_REACHES, CHECKPOINT_RULES]))
    table.index = pd.MultiIndex.from_tuples([(f"{reach:.0%}", rule) for reach, rule in table.index],
                                            names=["SMS reach", "Checkpoint rule"])
    return table.rename(columns={
        "tuning": "Tuning yield", "held_out": "Held-out yield", "gap": "Tuning minus held-out",
        "smallest": "Smallest gap", "largest": "Largest gap"})


def checkpoint_figure(diagnostics, previous, hosts):
    """Tuning-split yield against held-out yield of each configuration under the earlier rule and the loss rule.

    ``hosts`` is one host name or a sequence of them. Each host fills one row of panels.
    """
    hosts = (hosts,) if isinstance(hosts, str) else tuple(hosts)
    fig, grid = plt.subplots(len(hosts), len(CHECKPOINT_REACHES), squeeze=False, layout="constrained",
                             figsize=(8.5, 4.3 if len(hosts) == 1 else 3.7 * len(hosts) + 0.6))
    for axes, host in zip(grid, hosts, strict=True):
        means = _checkpoint_means(diagnostics, previous, host)
        color = STYLES[host][0]
        for ax, reach in zip(axes, CHECKPOINT_REACHES, strict=True):
            at_reach = means.xs(reach, level="reach")
            lo = 5 * np.floor((at_reach.to_numpy().min() - 2) / 5)
            hi = 5 * np.ceil((at_reach.to_numpy().max() + 2) / 5)
            ax.plot([lo, hi], [lo, hi], "--", linewidth=0.9, color="#7b8995")
            gaps = {}
            for rule, shade, alpha in zip(CHECKPOINT_RULES, ("#8a97a3", color), (0.7, 0.9), strict=True):
                rows = at_reach.xs(rule, level="rule")
                gaps[rule] = (rows.inner_tune_yield - rows.oof_yield).mean()
                other = rows.drop("Original")
                ax.scatter(other.inner_tune_yield, other.oof_yield, color=shade, s=31, alpha=alpha, linewidths=0)
                ax.scatter(*rows.loc["Original", ["inner_tune_yield", "oof_yield"]], marker="*", s=165,
                           color=shade, edgecolors="#263746", linewidths=0.7, zorder=3)
            ax.set_title(f"{host} · {reach:.0%} reach\nTuning minus held-out · earlier "
                         f"{gaps[CHECKPOINT_RULES[0]]:+.1f}, latest {gaps[CHECKPOINT_RULES[1]]:+.1f}",
                         fontsize=10, loc="left")
            ax.set(aspect="equal", xlim=(lo, hi), ylim=(lo, hi))
            if host == hosts[-1]:
                ax.set_xlabel("Inner tuning yield · buyers per 1,000 SMS", fontsize=9)
            ax.grid(alpha=0.16)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Outer held-out yield · buyers per 1,000 SMS", fontsize=9)
    latest = [Line2D([], [], linestyle="none", marker="o", color=STYLES[host][0],
                     label="Latest run · lowest tuning loss" if len(hosts) == 1 else f"{host} · latest run")
              for host in hosts]
    handles = [
        Line2D([], [], linestyle="none", marker="o", color="#8a97a3", label="Earlier rule · best tuning yield"),
        *latest,
        Line2D([], [], linestyle="none", marker="*", markersize=11, color="white", markeredgecolor="#263746",
               label="Original"),
        Line2D([], [], linestyle="--", color="#7b8995", label="Equal yield"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    return fig


SEED_HOSTS = ("PTONet", "CHAUN")
STABLE_RULE = "Lowest tune loss"
FEATURES = {"A": "A · purchase history", "C": "C · Qwen3 8B score"}
ALL_BLOCKS = "".join(FEATURES)


def baseline_overview_figure(test_scores, claims, measure="qini", hosts=HOSTS):
    """Test gain of every configuration of every model over CausalPFN Original, one panel per model."""
    kind = INTERVAL[measure]
    registered = claims[claims.measure.eq(measure) & claims.reference_host.eq(BASELINE[0])
                        & claims.reference.eq(BASELINE[1])]
    fig, axes = _panels(len(hosts), height=0.34 * len(CORE) + 1.3, sharex=True, sharey=True)
    for ax, host in zip(axes, hosts, strict=True):
        color, marker, _ = STYLES[host]
        rows = _against_baseline(test_scores, host, measure)
        y = np.array([CORE.index(c) for c in rows.index])
        claimed = set(registered.loc[registered.host.eq(host), "configuration"])
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        ax.hlines(y, rows[f"{kind}_low"], rows[f"{kind}_high"], color="#a9b5bf", linewidth=1.5)
        ax.scatter(rows.gain, y, color=[color if c in claimed else "white" for c in rows.index], edgecolors=color,
                   marker=marker, s=40, linewidths=1.3, zorder=3)
        ax.set_title(f"{host} · {int((rows.gain > 0).sum())} of {len(rows)} ahead", loc="left", color=color,
                     weight="bold", fontsize=10)
        ax.set(yticks=range(len(CORE)), yticklabels=CORE, ylim=(len(CORE) - 0.4, -0.6))
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(labelbottom=True, labelleft=True)
    unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
    handles = [Line2D([], [], linestyle="none", marker="o", color="#4e6273", label="Preregistered contrast"),
               Line2D([], [], linestyle="none", marker="o", markerfacecolor="white", color="#4e6273",
                      label="Descriptive only")]
    # The axis description is the legend's title: a figure-level x label and an outside legend overlap once the
    # panels wrap onto a second row.
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9, title_fontsize=9,
               title=f"Test gain in {MEASURES[measure]} over CausalPFN Original · {unit} · {kind} bootstrap 95%")
    fig.suptitle("Every configuration against CausalPFN Original on 40,008 test customers", fontsize=11)
    return fig


def _signed(value, digits):
    return f"{value:+.{digits}f}".replace("-", "\N{MINUS SIGN}")


def selection_figure(scores, hosts=HOSTS):
    """Out-of-fold gain of each addition over its model's Original with its adjusted one-sided 95% lower bound.

    The shaded area is where a lower bound does not qualify. A single model also gets both values printed.
    """
    joint = scores[scores.bootstrap.eq("joint") & scores.configuration.ne("Original")]
    additions = [c for c in CORE if c != "Original"]
    single = len(hosts) == 1
    offsets = np.zeros(1) if single else np.linspace(-0.26, 0.26, len(hosts))
    ink, shade = "#3c4650", "#eceef1"
    halo = [patheffects.withStroke(linewidth=2.4, foreground="white", alpha=0.85)]
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(12.4 if single else 11.4, 5.4 if single else 7.2),
                             sharey=True, layout="constrained")
    for ax, (measure, name) in zip(axes, MEASURES.items(), strict=True):
        shown = joint[joint.host.isin(hosts) & joint.measure.eq(measure)]
        low, high = min(shown.simultaneous_lower.min(), 0), max(shown.gain.max(), 0)
        span = high - low
        ax.set_xlim(low - (0.22 if single else 0.06) * span, high + (0.18 if single else 0.06) * span)
        ax.axvspan(ax.get_xlim()[0], 0, color=shade, linewidth=0, zorder=0)
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9, zorder=1)
        digits = 2 if measure == "qini" else 1
        for offset, host in zip(offsets, hosts, strict=True):
            color, marker, _ = STYLES[host]
            rows = shown[shown.host.eq(host)].set_index("configuration", verify_integrity=True).loc[additions]
            y = np.arange(len(additions)) + offset
            ax.hlines(y, rows.simultaneous_lower, rows.gain, color=color, linewidth=1.1, alpha=0.45, zorder=2)
            ax.scatter(rows.simultaneous_lower, y, color=color, marker="|", s=230 if single else 70,
                       linewidths=2.8 if single else 2.0, zorder=3)
            ax.scatter(rows.gain, y, color=color, marker=marker, s=30 if single else 20, zorder=4,
                       edgecolors="white", linewidths=0.5)
            if single:
                for at, row in zip(y, rows.itertuples(), strict=True):
                    ax.annotate(_signed(row.simultaneous_lower, digits), (row.simultaneous_lower, at), (-6, 0),
                                textcoords="offset points", ha="right", va="center", fontsize=7.5, color=ink)
                    ax.annotate(_signed(row.gain, digits), (row.gain, at), (6, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=7.5, color=ink, path_effects=halo)
        qualified = int(shown.eligible.sum())
        ax.set_title(f"{name} · {qualified} of {len(shown)} qualify", loc="left", fontsize=10, color=ink)
        for label, align, shift in (("does not qualify", "right", -5), ("qualifies", "left", 5)):
            ax.annotate(label, (0, 0.985), (shift, 0), xycoords=ax.get_xaxis_transform(), textcoords="offset points",
                        ha=align, va="top", fontsize=7.5, color="#58697b")
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"Gain over the model's Original · {unit}", fontsize=8)
        ax.set(yticks=range(len(additions)), yticklabels=additions, ylim=(len(additions) - 0.4, -1.0))
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], linestyle="none", marker=STYLES[host][1], color=STYLES[host][0],
                      label=f"{host} · measured gain" if single else host) for host in hosts]
    handles.append(Line2D([], [], linestyle="none", marker="|", markersize=12, markeredgewidth=2.4, color="#4e6273",
                          label="Adjusted one-sided 95% lower bound"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle("Out-of-fold gain of each addition over its model's Original · an addition qualifies when "
                 "its lower bound is right of zero", fontsize=11)
    return fig


def _seed_gains(seed_scores, measure, hosts=SEED_HOSTS):
    """Gain of every single-seed ranking over the same seed's Original under the loss rule."""
    rows = seed_scores[seed_scores.rule.eq(STABLE_RULE) & seed_scores.host.isin(hosts)]
    wide = rows.pivot(index=["host", "seed"], columns="configuration", values=measure).reindex(columns=list(CORE))
    if wide.shape != (10 * len(hosts), len(CORE)) or not np.isfinite(wide.to_numpy()).all():
        raise ValueError(f"Expected ten seeds and {len(CORE)} configurations for each model")
    return wide.sub(wide["Original"], axis=0).drop(columns="Original")


def leading_additions(seed_scores, count=2, hosts=SEED_HOSTS):
    """The additions with the highest mean single-seed gain for each model and measure."""
    rows = []
    for measure, name in MEASURES.items():
        gains = _seed_gains(seed_scores, measure, hosts)
        for host in hosts:
            by_seed = gains.loc[host]
            for addition in by_seed.mean().nlargest(count).index:
                values = by_seed[addition]
                rows.append({"Measure": name, "Model": host, "Addition": addition, "Mean gain": values.mean(),
                             "Seeds with gain": f"{int((values > 0).sum())}/{len(values)}",
                             "Lowest seed gain": values.min(), "Highest seed gain": values.max()})
    return pd.DataFrame(rows).set_index(["Measure", "Model", "Addition"])


def seed_gain_figure(seed_scores, measure, hosts=SEED_HOSTS):
    """Heatmap of each single-seed ranking's out-of-fold gain over the same seed's Original."""
    gains = _seed_gains(seed_scores, measure, hosts)
    panels = {}
    for host in hosts:
        frame = gains.loc[host].T
        frame.columns = [f"Seed {seed}" for seed in frame.columns]
        frame["Mean"] = frame.mean(axis=1)
        panels[host] = frame
    unit = "buyers per 1,000 customers above random targeting" if measure == "qini" else "buyers per 1,000 SMS"
    fig = annotated_panels(
        panels, f"Out-of-fold {MEASURES[measure]} gain over Original by training seed\nIncremental {unit}",
        gains=True, limit=gains.abs().to_numpy().max(), width=8.2, height=5.0, max_columns=1)
    for ax, host in zip(fig.axes, hosts, strict=True):
        ax.set_title(host, color=STYLES[host][0], weight="bold", fontsize=11)
        ax.axvline(len(panels[host].columns) - 1.5, color="#4e6273", linewidth=0.9)
    return fig


def component_effects(scores, test_scores, hosts=HOSTS):
    """Mean change from adding one feature block, over the pairs of configurations that differ only by it.

    With two blocks there are two such pairs for each block: with and without the other block.
    """
    oof = scores[scores.bootstrap.eq("joint")].set_index(["host", "measure", "configuration"], verify_integrity=True)
    test = test_scores[test_scores.reference_host.eq(BASELINE[0]) & test_scores.reference.eq(BASELINE[1])]
    test = test.set_index(["host", "measure", "configuration"], verify_integrity=True)
    values = {"Out of fold": oof.value, "Test": test.value}
    rows = {}
    for host in hosts:
        for block, label in FEATURES.items():
            without = [c for c in CORE if block not in c or c == "Original"]
            added = ["".join(sorted({*(c if c != "Original" else ""), block})) for c in without]
            if 2 * len(without) != len(CORE) or not set(added) <= set(CORE):
                raise ValueError(f"Expected {len(CORE) // 2} matched pairs for {block}")
            rows[(host, label)] = {
                (name, stage): float(np.mean([series[(host, measure, a)] - series[(host, measure, w)]
                                              for a, w in zip(added, without, strict=True)]))
                for measure, name in MEASURES.items() for stage, series in values.items()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Model", "Feature added"])
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


# Several views of one comparison: a policy against CausalPFN Original. Only Qini and the 30% yield of each model's
# out-of-fold selection were preregistered. Everything else here is descriptive.
POLICIES = (("PTONet", "Original"), ("CHAUN", "Original"))
VIEW_REACHES = (5, 10, 20, 30, 50)


def _policy_label(host, configuration):
    return f"{host} {configuration}"


def _share(value):
    """A bootstrap share as a percentage, without rounding a near-certain share to 0% or 100%."""
    return ">99%" if value > 0.995 else "<1%" if value < 0.005 else f"{value:.0%}"


def _one(frame, host, configuration, **equal):
    """The rows of one policy, optionally restricted by further column values."""
    rows = frame[frame.host.eq(host) & frame.configuration.eq(configuration)]
    for column, value in equal.items():
        rows = rows[rows[column].eq(value)]
    if rows.empty:
        raise ValueError(f"No rows for {host} {configuration} {equal}")
    return rows


def _oof_gain(oof_versus, oof_scores, host, configuration, measure):
    """Seed-ensemble out-of-fold gain over CausalPFN Original."""
    source = oof_scores if host == BASELINE[0] else oof_versus
    return _one(source, host, configuration, measure=measure, bootstrap=INTERVAL[measure]).gain.item()


def gain_scorecard(test_scores, shares, oof_versus, oof_scores, folds, policies=POLICIES):
    """Each policy's gain over CausalPFN Original, read in several ways on every measure."""
    rows = {}
    for host, configuration in policies:
        for measure, name in MEASURES.items():
            kind = INTERVAL[measure]
            test = _one(test_scores, host, configuration, measure=measure, reference_host=BASELINE[0],
                        reference=BASELINE[1]).iloc[0]
            share = _one(shares, host, configuration, measure=measure)[f"{kind}_share_ahead"].item()
            by_fold = _one(folds, host, configuration, measure=measure).gain
            rows[(_policy_label(host, configuration), name)] = {
                "Baseline": test.reference_value, "Policy": test.value, "Gain": test.gain,
                "Relative gain": f"{test.gain / test.reference_value:+.0%}",
                "95% interval": f"{test[f'{kind}_low']:+.2f} to {test[f'{kind}_high']:+.2f}",
                "Resamples ahead": _share(share),
                "Seeds ahead": "one fit" if host == BASELINE[0] else f"{int(test.seeds_better)}/10",
                "Out-of-fold gain": _oof_gain(oof_versus, oof_scores, host, configuration, measure),
                "Folds ahead": f"{int((by_fold > 0).sum())}/{len(by_fold)}",
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Policy against CausalPFN Original", "Measure"])
    return table


def reach_gain_table(reach, policies=POLICIES, reaches=VIEW_REACHES):
    """The gain at a few campaign sizes: yield per 1,000 SMS and buyers per 100,000 customers."""
    rows = {}
    for host, configuration in policies:
        curve = _one(reach, host, configuration).set_index("reach", verify_integrity=True)
        for percent in reaches:
            at = curve.loc[percent]
            rows[(_policy_label(host, configuration), f"{percent}%")] = {
                "Baseline yield": at.baseline_yield, "Policy yield": at.yield_per_1000_sms,
                "Yield gain": at.yield_gain,
                "95% interval": f"{at.yield_gain_low:+.1f} to {at.yield_gain_high:+.1f}",
                "Extra buyers per 100,000 customers": 100 * at.buyers_gain,
                "Resamples ahead": _share(at.share_ahead),
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Policy against CausalPFN Original", "SMS reach"])
    return table


def reach_gain_figure(reach, policies=POLICIES):
    """Cumulative incremental buyers by reach, then each policy's gain over the baseline with its 95% band."""
    count = 1 + len(policies)  # More than four panels wrap into rows of four.
    fig, axes = _panels(count, width=4.0 * count if count <= 4 else 13.6, height=4.3 if count <= 4 else 3.8)
    baseline = _one(reach, *BASELINE).set_index("reach", verify_integrity=True)
    axes[0].plot(baseline.index, baseline.buyers_per_1000_customers, color=STYLES[BASELINE[0]][0], linewidth=1.8,
                 label=_policy_label(*BASELINE))
    axes[0].plot([0, 100], [0, baseline.buyers_per_1000_customers.loc[100]], ":", color="#7b8995", linewidth=1,
                 label="Random targeting")
    limit = 0.0
    for ax, (host, configuration) in zip(axes[1:], policies, strict=True):
        curve = _one(reach, host, configuration).set_index("reach", verify_integrity=True)
        color = STYLES[host][0]
        axes[0].plot(curve.index, curve.buyers_per_1000_customers, color=color, linewidth=1.8,
                     label=_policy_label(host, configuration))
        ax.axhline(0, color="#58697b", linestyle="--", linewidth=0.9)
        ax.fill_between(curve.index, curve.buyers_gain_low, curve.buyers_gain_high, color=color, alpha=0.18,
                        linewidth=0)
        ax.plot(curve.index, curve.buyers_gain, color=color, linewidth=1.8)
        average = curve.buyers_gain.mean()
        ax.axhline(average, color=color, linestyle=":", linewidth=1)
        ax.set_title(f"{_policy_label(host, configuration)} minus the baseline\n"
                     f"Average over all reaches {average:+.2f}, the Qini gain", loc="left",
                     fontsize=10 if count <= 4 else 9)
        limit = max(limit, curve[["buyers_gain_low", "buyers_gain_high"]].abs().to_numpy().max())
    for ax in axes[1:]:
        ax.set_ylim(-1.05 * limit, 1.05 * limit)
        ax.set_ylabel("Extra incremental buyers per 1,000 customers", fontsize=9)
    axes[0].set_title("Incremental buyers found by reach\nper 1,000 test customers", loc="left", fontsize=10)
    axes[0].set_ylabel("Incremental buyers per 1,000 customers", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes:
        ax.set_xlabel("Share of customers sent an SMS (%)", fontsize=9)
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def seed_versus_baseline(test_seeds, seed_scores, policies=POLICIES):
    """Gain of each single-seed ranking over CausalPFN Original, out of fold and on test."""
    stable = seed_scores[seed_scores.rule.eq(STABLE_RULE)]
    reference = _one(stable, *BASELINE).set_index("seed", verify_integrity=True)
    parts = []
    for host, configuration in policies:
        if host == BASELINE[0]:
            raise ValueError("CausalPFN is fitted once and has no seed-by-seed comparison")
        ours = _one(stable, host, configuration).set_index("seed", verify_integrity=True)
        for measure in MEASURES:
            parts.append(pd.DataFrame(dict(
                host=host, configuration=configuration, measure=measure, cohort="Out of fold", seed=ours.index,
                gain=(ours[measure] - reference[measure].reindex(ours.index)).to_numpy())))
            test = _one(test_seeds, host, configuration, measure=measure)
            parts.append(test[["host", "configuration", "measure", "seed", "gain"]].assign(cohort="Test"))
    table = pd.concat(parts, ignore_index=True)
    if table.groupby(["host", "configuration", "measure", "cohort"]).seed.nunique().ne(10).any():
        raise ValueError("Expected ten seeds in each cohort")
    return table


def seed_versus_baseline_figure(seed_gains):
    """Ten single-seed gains over the baseline for each policy and cohort; the bar marks their mean."""
    groups = list(seed_gains[["host", "configuration", "cohort"]].drop_duplicates().itertuples(index=False))
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(11.4, 0.55 * len(groups) + 1.8), sharey=True,
                             layout="constrained")
    jitter = np.linspace(-0.16, 0.16, 10)
    for ax, (measure, name) in zip(axes, MEASURES.items(), strict=True):
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for y, (host, configuration, cohort) in enumerate(groups):
            rows = seed_gains[seed_gains.host.eq(host) & seed_gains.configuration.eq(configuration)
                              & seed_gains.cohort.eq(cohort) & seed_gains.measure.eq(measure)].sort_values("seed")
            color = STYLES[host][0]
            ax.scatter(rows.gain, y + jitter, color=color, s=18, alpha=0.75, linewidths=0,
                       marker=STYLES[host][1])
            ax.vlines(rows.gain.mean(), y - 0.3, y + 0.3, color=color, linewidth=2)
            ax.annotate(f"{int((rows.gain > 0).sum())}/10", (1, y), xycoords=("axes fraction", "data"),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color="#4e6273")
        ax.set(yticks=range(len(groups)), ylim=(len(groups) - 0.5, -0.5))
        ax.set_yticklabels([f"{_policy_label(host, configuration)} · {cohort.lower()}"
                            for host, configuration, cohort in groups], fontsize=8)
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"Gain · {unit}", fontsize=9)
        ax.set_title(name, loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Each single-seed ranking against CausalPFN Original · the bar marks the ten-seed mean and "
                 "the count at right is seeds ahead", fontsize=11)
    return fig


def cohort_gains(folds, test_scores, policies=POLICIES):
    """Seed-ensemble gain over the baseline in each out-of-fold customer fold and on the test customers."""
    parts = []
    for host, configuration in policies:
        for measure in MEASURES:
            by_fold = _one(folds, host, configuration, measure=measure)
            parts.append(pd.DataFrame(dict(
                host=host, configuration=configuration, measure=measure,
                cohort=[f"Fold {fold}" for fold in by_fold.fold], customers=by_fold.customers.to_numpy(),
                gain=by_fold.gain.to_numpy())))
            test = _one(test_scores, host, configuration, measure=measure, reference_host=BASELINE[0],
                        reference=BASELINE[1])
            parts.append(pd.DataFrame(dict(host=host, configuration=configuration, measure=measure,
                                           cohort=["Test"], customers=[40008], gain=test.gain.to_numpy())))
    return pd.concat(parts, ignore_index=True)


def cohort_figure(gains):
    """One bar per customer group: five out-of-fold folds and the test cohort."""
    policies = list(gains[["host", "configuration"]].drop_duplicates().itertuples(index=False))
    cohorts = list(dict.fromkeys(gains.cohort))
    width = 0.8 / len(policies)
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(11.4, 4.3), layout="constrained")
    for ax, (measure, name) in zip(axes, MEASURES.items(), strict=True):
        ax.axhline(0, color="#58697b", linewidth=0.9)
        for i, (host, configuration) in enumerate(policies):
            rows = gains[gains.host.eq(host) & gains.configuration.eq(configuration) & gains.measure.eq(measure)]
            rows = rows.set_index("cohort", verify_integrity=True).loc[cohorts]
            x = np.arange(len(cohorts)) + (i - (len(policies) - 1) / 2) * width
            ax.bar(x, rows.gain, width=width * 0.92, color=STYLES[host][0],
                   label=f"{_policy_label(host, configuration)} · ahead in {int((rows.gain > 0).sum())} of "
                         f"{len(rows)}")
        ax.axvline(len(cohorts) - 1.5, color="#a9b5bf", linewidth=0.9, linestyle=":")
        ax.set_xticks(range(len(cohorts)), cohorts, fontsize=8)
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_ylabel(f"Gain over CausalPFN Original · {unit}", fontsize=8)
        ax.set_title(name, loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Gain over the baseline in six separate customer groups · five out-of-fold folds of 26,367 "
                 "and the 40,008 test customers", fontsize=11)
    return fig


def swap_table(swaps, policies=POLICIES):
    """SMS effect among the customers only one of the two rankings targets."""
    rows = {}
    for host, configuration in policies:
        for row in _one(swaps, host, configuration).sort_values("reach").itertuples():
            rows[(_policy_label(host, configuration), f"{row.reach}%")] = {
                "Customers both target": f"{row.shared_share:.0%}", "Customers swapped": row.swapped_customers,
                "Yield, only the policy targets": row.policy_only_yield,
                "Yield, only the baseline targets": row.baseline_only_yield, "Difference": row.difference,
                "95% interval": f"{row.difference_low:+.1f} to {row.difference_high:+.1f}",
                "Resamples ahead": _share(row.share_ahead),
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Policy against CausalPFN Original", "SMS reach"])
    return table


# The same views for several groups of policies at once: every model with each configuration, and Qwen3 8B used
# without a host model.
LLM_HOST = "Qwen3 8B"
STYLES = {**STYLES, LLM_HOST: ("#9a6a00", "P", (7, 7))}


def best_additions(test_scores, oof_scores, measure="qini"):
    """Each model's addition with the highest out-of-fold value and the one with the highest test value."""
    best = {}
    for host in (h for h in ALL_HOSTS if oof_scores.host.eq(h).any()):
        oof = _one_host(oof_scores, host, measure=measure, bootstrap="joint")
        oof = oof[oof.configuration.ne("Original")].set_index("configuration", verify_integrity=True).gain
        test = _against_baseline(test_scores, host, measure).gain.drop("Original", errors="ignore")
        best[host] = {"out of fold": oof.idxmax(), "test": test.idxmax()}
    return best


def _one_host(frame, host, **equal):
    rows = frame[frame.host.eq(host)]
    for column, value in equal.items():
        rows = rows[rows[column].eq(value)]
    return rows


GROUP_NAMES = {"Original": "Original · selected out of fold", "A": "Original + A · purchase history",
               "C": "Original + C · Qwen3 8B score", "AC": "Original + A + C"}


def policy_groups(hosts=HOSTS):
    """The policies compared with CausalPFN Original in the summary: every model with each configuration."""
    groups = {GROUP_NAMES[c]: [(host, c) for host in hosts if (host, c) != BASELINE] for c in CORE}
    groups["Qwen3 8B alone"] = [(LLM_HOST, "Direct prompt")]
    return groups


def _grouped(groups):
    return [(group, host, configuration) for group, policies in groups.items() for host, configuration in policies]


def _grouped_index(table, names=("Why it is included", "Policy against CausalPFN Original")):
    table.index = pd.MultiIndex.from_tuples(table.index, names=list(names))
    return table


def gain_overview(groups, test_scores, shares, reach, swaps, oof_versus, oof_scores, folds):
    """One row per policy: its gain over CausalPFN Original read through every view."""
    rows = {}
    for group, host, configuration in _grouped(groups):
        test = {m: _one(test_scores, host, configuration, measure=m, reference_host=BASELINE[0],
                        reference=BASELINE[1]).iloc[0] for m in MEASURES}
        qini = test["qini"]
        curve = _one(reach, host, configuration)
        swap = _one(swaps, host, configuration, reach=10).iloc[0]
        if host == LLM_HOST:
            oof_gain, groups_ahead = float("nan"), "test only"
        else:
            oof_gain = _oof_gain(oof_versus, oof_scores, host, configuration, "qini")
            by_fold = _one(folds, host, configuration, measure="qini").gain
            groups_ahead = f"{int((by_fold > 0).sum()) + int(qini.gain > 0)}/{len(by_fold) + 1}"
        rows[(group, _policy_label(host, configuration))] = {
            "Qini gain": qini.gain, "Relative": f"{qini.gain / qini.reference_value:+.0%}",
            "95% interval": f"{qini.joint_low:+.2f} to {qini.joint_high:+.2f}",
            "Resamples ahead": _share(_one(shares, host, configuration, measure="qini").joint_share_ahead.item()),
            "Seeds ahead": "one fit" if host in SINGLE_FIT else f"{int(qini.seeds_better)}/10",
            "Reaches ahead": f"{int((curve.buyers_gain > 0).sum())}/100",
            "Customer groups ahead": groups_ahead, "Out-of-fold Qini gain": oof_gain,
            "10% yield gain": test["yield_10"].gain, "30% yield gain": test["yield_30"].gain,
            "Swap difference at 10%": swap.difference,
        }
    return _grouped_index(pd.DataFrame.from_dict(rows, orient="index"))


def reach_gain_wide(reach, groups, reaches=VIEW_REACHES):
    """Yield gain over the baseline at a few campaign sizes, with its 95% interval, one row per policy."""
    rows = {}
    for group, host, configuration in _grouped(groups):
        curve = _one(reach, host, configuration).set_index("reach", verify_integrity=True)
        rows[(group, _policy_label(host, configuration))] = {
            f"{percent}% reach": f"{curve.at[percent, 'yield_gain']:+.1f} ({curve.at[percent, 'yield_gain_low']:+.1f}"
                                 f" to {curve.at[percent, 'yield_gain_high']:+.1f})" for percent in reaches}
    return _grouped_index(pd.DataFrame.from_dict(rows, orient="index"))


LINE_COLORS = ("#315792", "#ae4d20", "#16714a", "#8a448b", "#9a6a00", "#4e6273")


def reach_gain_grid(reach, groups, columns=3):
    """Gain in incremental buyers at every reach, one panel per group of policies."""
    rows = (len(groups) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(11.4, 4.3 * rows + 0.3), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, (group, policies) in zip(axes.flat, groups.items(), strict=False):
        ax.axhline(0, color="#58697b", linestyle="--", linewidth=0.9)
        repeated = len({host for host, _ in policies}) < len(policies)
        for position, (host, configuration) in enumerate(policies):
            curve = _one(reach, host, configuration).set_index("reach", verify_integrity=True)
            color = LINE_COLORS[position % len(LINE_COLORS)] if repeated else STYLES[host][0]
            ax.plot(curve.index, curve.buyers_gain, color=color, linewidth=1.6,
                    label=f"{_policy_label(host, configuration)} · Qini {curve.buyers_gain.mean():+.2f}")
        ax.set_title(group, loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.06))
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    for ax in axes.flat[:len(groups)]:
        ax.tick_params(labelbottom=True)
    fig.suptitle("Extra incremental buyers per 1,000 customers over CausalPFN Original, by share of customers "
                 "sent an SMS (%)", fontsize=11)
    return fig


def seeded_policies(groups):
    """The distinct policies of the groups that were fitted with ten seeds."""
    return list(dict.fromkeys((host, configuration) for _, host, configuration in _grouped(groups)
                              if host not in SINGLE_FIT))


def cohort_heatmap(folds, test_scores, groups):
    """Gain over the baseline in each out-of-fold fold and on test, one row per policy and one panel per measure."""
    policies = list(dict.fromkeys((host, configuration) for _, host, configuration in _grouped(groups)))
    cohorts = [f"Fold {fold}" for fold in sorted(folds.fold.unique())] + ["Test"]
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(11.4, 0.38 * len(policies) + 1.5), sharey=True,
                             layout="constrained")
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#ebedf0")
    for ax, (measure, name) in zip(axes, MEASURES.items(), strict=True):
        grid = np.full((len(policies), len(cohorts)), np.nan)
        for i, (host, configuration) in enumerate(policies):
            if host != LLM_HOST:
                by_fold = _one(folds, host, configuration, measure=measure).sort_values("fold")
                grid[i, :-1] = by_fold.gain.to_numpy()
            grid[i, -1] = _one(test_scores, host, configuration, measure=measure, reference_host=BASELINE[0],
                               reference=BASELINE[1]).gain.item()
        limit = np.nanmax(np.abs(grid))
        norm = plt.Normalize(-limit, limit)
        ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, aspect="auto")
        for (i, j), value in np.ndenumerate(grid):
            if np.isnan(value):
                continue
            red, green, blue, _ = cmap(norm(value))
            shade = "white" if 0.21 * red + 0.72 * green + 0.07 * blue < 0.5 else "#172430"
            ax.text(j, i, f"{round(value, 1) + 0.0:+.1f}", ha="center", va="center", fontsize=8, color=shade)
        ahead = [f"{int(np.nansum(row > 0))}/{int(np.isfinite(row).sum())}" for row in grid]
        for i, text in enumerate(ahead):
            ax.annotate(text, (1, i), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#4e6273")
        ax.axvline(len(cohorts) - 1.5, color="#4e6273", linewidth=0.9)
        ax.set_xticks(range(len(cohorts)), cohorts, fontsize=8)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(policies)), [_policy_label(*policy) for policy in policies], fontsize=8)
        ax.tick_params(length=0)
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"{name} gain · {unit}", fontsize=9)
    fig.suptitle("Gain over CausalPFN Original in each customer group · the count at right is groups ahead",
                 fontsize=11)
    return fig


def swap_wide(swaps, groups, reaches=(10, 30)):
    """Shared targets and the difference in SMS effect among swapped customers, one row per policy."""
    rows = {}
    for group, host, configuration in _grouped(groups):
        entry = {}
        for percent in reaches:
            row = _one(swaps, host, configuration, reach=percent).iloc[0]
            entry[(f"{percent}% reach", "Targets shared")] = f"{row.shared_share:.0%}"
            entry[(f"{percent}% reach", "Only the policy")] = row.policy_only_yield
            entry[(f"{percent}% reach", "Only the baseline")] = row.baseline_only_yield
            entry[(f"{percent}% reach", "Difference")] = (
                f"{row.difference:+.1f} ({row.difference_low:+.1f} to {row.difference_high:+.1f})")
        rows[(group, _policy_label(host, configuration))] = entry
    table = _grouped_index(pd.DataFrame.from_dict(rows, orient="index"))
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


# Post hoc pooled comparison on all 171,843 customers: five out-of-fold folds and the test cohort.
POOLED_MEASURES = ("yield_10", "qini")  # The campaign contacts about 10% of customers, so 10% yield leads.


def pooled_check(pooled, host="CHAUN", configuration="Original", measures=POOLED_MEASURES):
    """One policy against CausalPFN Original on all customers, with each stage's own gain.

    The pooling was decided after the test results were known, so the table gives intervals and no p-value.
    """
    rows = [_one(pooled, host, configuration, measure=measure).iloc[0] for measure in measures]
    table = {}
    for position, (measure, row) in enumerate(zip(measures, rows, strict=True)):
        kind = INTERVAL[measure]
        label = MEASURES[measure] + (" · headline" if position == 0 else "")
        table[label] = {
            "Baseline": row.baseline_value, "Policy": row.value, "Gain": row.gain,
            "Relative gain": f"{row.gain / row.baseline_value:+.0%}",
            "95% interval": f"{row[f'{kind}_low']:+.2f} to {row[f'{kind}_high']:+.2f}",
            "Resamples ahead": _share(row[f"{kind}_share_ahead"]),
            "Seeds ahead": "one fit" if host in SINGLE_FIT else f"{int(row.seeds_better)}/10",
            "Out-of-fold gain": row.out_of_fold_gain, "Test gain": row.test_gain,
            "Test minus out of fold": f"{row.stage_difference:+.2f} ({row.stage_difference_low:+.2f} to "
                                      f"{row.stage_difference_high:+.2f})",
        }
    frame = pd.DataFrame.from_dict(table, orient="index")
    return frame.rename_axis(f"{_policy_label(host, configuration)} against CausalPFN Original, all customers")


def pooled_overview(pooled, groups, measures=POOLED_MEASURES):
    """Pooled gain of each host policy on each measure, with the two stages' own gains."""
    rows = {}
    for group, host, configuration in _grouped(groups):
        if host == LLM_HOST:
            continue
        entry = {}
        for measure in measures:
            row, kind, name = _one(pooled, host, configuration, measure=measure).iloc[0], INTERVAL[measure], \
                MEASURES[measure]
            entry[(name, "Pooled gain")] = row.gain
            entry[(name, "95% interval")] = f"{row[f'{kind}_low']:+.2f} to {row[f'{kind}_high']:+.2f}"
            entry[(name, "Resamples ahead")] = _share(row[f"{kind}_share_ahead"])
            entry[(name, "Out of fold")] = row.out_of_fold_gain
            entry[(name, "Test")] = row.test_gain
        rows[(group, _policy_label(host, configuration))] = entry
    table = _grouped_index(pd.DataFrame.from_dict(rows, orient="index"))
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def pooled_figure(pooled, groups, measures=POOLED_MEASURES):
    """Pooled gain over the baseline with its 95% interval; hollow marks show each stage's own gain."""
    policies = [(group, host, configuration) for group, host, configuration in _grouped(groups) if host != LLM_HOST]
    fig, axes = plt.subplots(1, len(measures), figsize=(11.4, 0.42 * len(policies) + 1.9), sharey=True,
                             layout="constrained")
    for ax, measure in zip(axes, measures, strict=True):
        kind = INTERVAL[measure]
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for y, (_, host, configuration) in enumerate(policies):
            row = _one(pooled, host, configuration, measure=measure).iloc[0]
            color = STYLES[host][0]
            ax.hlines(y, row[f"{kind}_low"], row[f"{kind}_high"], color=color, linewidth=2, alpha=0.55)
            ax.scatter(row.gain, y, color=color, marker=STYLES[host][1], s=46, zorder=3, edgecolors="white",
                       linewidths=0.6)
            ax.scatter(row.out_of_fold_gain, y, marker="o", s=26, facecolors="none", edgecolors="#4e6273",
                       linewidths=1, zorder=2)
            ax.scatter(row.test_gain, y, marker="^", s=30, facecolors="none", edgecolors="#4e6273", linewidths=1,
                       zorder=2)
        ax.set(yticks=range(len(policies)), ylim=(len(policies) - 0.5, -0.5))
        ax.set_yticklabels([_policy_label(host, configuration) for _, host, configuration in policies], fontsize=8)
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"Gain over CausalPFN Original · {unit}", fontsize=9)
        ax.set_title(f"{MEASURES[measure]} · {kind} bootstrap 95%", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([], [], marker="s", color="#4e6273", linewidth=2, label="All 171,843 customers with 95% interval"),
        Line2D([], [], linestyle="none", marker="o", markerfacecolor="none", color="#4e6273",
               label="Out of fold · 131,835"),
        Line2D([], [], linestyle="none", marker="^", markerfacecolor="none", color="#4e6273", label="Test · 40,008"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Gain over CausalPFN Original on all customers, with each stage's own gain", fontsize=11)
    return fig


def host_groups(host, test_scores, oof_scores):
    """One model's policies to follow through every view: its selection, each feature block and both together.

    A best addition that is already listed as a single block or as both blocks together is not repeated.
    """
    best = best_additions(test_scores, oof_scores)[host]
    listed = [*FEATURES, ALL_BLOCKS]
    groups = {"One feature block": [(host, block) for block in FEATURES]}
    if host != BASELINE[0]:
        groups = {"Selected out of fold": [(host, "Original")], **groups}
    for name, configuration in (("Best addition out of fold", best["out of fold"]),
                                ("Best addition on test", best["test"])):
        if configuration not in listed:
            groups[name] = [(host, configuration)]
    groups["Both feature blocks"] = [(host, ALL_BLOCKS)]
    return groups


# Views added after the review: ensemble against single fit, the classical learners as references, and how large
# a gain each comparison could have detected.
STAGE_NAMES = {"out of fold": "Out of fold · 131,835", "test": "Test · 40,008", "pooled": "All · 171,843"}


def ensemble_effect(seed_scores, oof_scores, test_seeds, test_scores, hosts):
    """How much of each ten-seed model's lead over the single CausalPFN fit comes from averaging its seeds.

    The lead of a single seed is the mean over the ten seeds of each seed's own gain over CausalPFN Original.
    """
    stable = seed_scores[seed_scores.rule.eq(STABLE_RULE)]
    baseline = _one(stable, *BASELINE)
    rows = {}
    for measure, name in MEASURES.items():
        for host in hosts:
            single = _one(stable, host, "Original")[measure]
            if len(single) != 10:
                raise ValueError(f"Expected ten seeds for {host}")
            reference = baseline[measure].drop_duplicates().item()
            ensemble = _one(oof_scores, host, "Original", measure=measure,
                            bootstrap="joint").value.item() - reference
            test_single = _one(test_seeds, host, "Original", measure=measure).gain
            test_ensemble = _one(test_scores, host, "Original", measure=measure, reference_host=BASELINE[0],
                                 reference=BASELINE[1]).gain.item()
            rows[(name, host)] = {
                ("Out of fold", "One seed"): single.mean() - reference, ("Out of fold", "Ensemble"): ensemble,
                ("Out of fold", "From averaging"): ensemble - (single.mean() - reference),
                ("Out of fold", "Seeds ahead alone"): f"{int((single > reference).sum())}/10",
                ("Test", "One seed"): test_single.mean(), ("Test", "Ensemble"): test_ensemble,
                ("Test", "From averaging"): test_ensemble - test_single.mean(),
                ("Test", "Seeds ahead alone"): f"{int((test_single > 0).sum())}/10",
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Measure", "Lead over CausalPFN Original"])
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def classical_table(versus, reference, measure="qini", hosts=ALL_HOSTS):
    """Each model's Original against one classical learner's Original, in each group of customers."""
    rows = {}
    kind = INTERVAL[measure]
    for host in hosts:
        if host == reference:
            continue
        entry = {}
        for stage, label in STAGE_NAMES.items():
            row = _one(versus, host, "Original", stage=stage, measure=measure, reference_host=reference).iloc[0]
            entry[(label, "Gain")] = row.gain
            entry[(label, "95% interval")] = f"{row[f'{kind}_low']:+.2f} to {row[f'{kind}_high']:+.2f}"
            entry[(label, "Resamples ahead")] = _share(row[f"{kind}_share_ahead"])
        rows[host] = entry
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table.rename_axis(f"{MEASURES[measure]} of Original minus {reference} Original")


def classical_figure(versus, measure="qini", hosts=ALL_HOSTS, stage="pooled"):
    """Every model's Original against X Learner Original and DA Learner Original on all customers."""
    kind = INTERVAL[measure]
    fig, axes = plt.subplots(1, len(CLASSICAL), figsize=(11.4, 0.42 * len(hosts) + 1.7), sharex=True,
                             layout="constrained")
    for ax, reference in zip(axes, CLASSICAL, strict=True):
        others = [host for host in hosts if host != reference]
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for y, host in enumerate(others):
            row = _one(versus, host, "Original", stage=stage, measure=measure, reference_host=reference).iloc[0]
            color = STYLES[host][0]
            ax.hlines(y, row[f"{kind}_low"], row[f"{kind}_high"], color=color, linewidth=2, alpha=0.55)
            ax.scatter(row.gain, y, color=color, marker=STYLES[host][1], s=46, zorder=3, edgecolors="white",
                       linewidths=0.6)
        ax.set(yticks=range(len(others)), ylim=(len(others) - 0.5, -0.5))
        ax.set_yticklabels([f"{host} Original" for host in others], fontsize=8)
        ax.set_title(f"Against {reference} Original", loc="left", fontsize=10, color=STYLES[reference][0],
                     weight="bold")
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
    fig.supxlabel(f"{MEASURES[measure]} gain · {unit} · {kind} bootstrap 95% · {STAGE_NAMES[stage]} customers",
                  fontsize=9)
    fig.suptitle("Each model's Original against the two classical learners", fontsize=11)
    return fig


def detectable_table(detectable, comparison="Original against CausalPFN Original", measure="qini",
                     stages=("out of fold", "test, preregistered draws", "pooled")):
    """Measured gain beside the gain a comparison of that precision could have detected with 80% power."""
    rows = detectable[detectable.comparison.eq(comparison) & detectable.measure.eq(measure)]
    names = {**STAGE_NAMES, "test, preregistered draws": STAGE_NAMES["test"]}
    out = {}
    for stage in stages:
        for row in rows[rows.stage.eq(stage)].itertuples():
            out[(names[stage], f"{row.host} {row.configuration}")] = {
                "Baseline": row.baseline_value, "Measured gain": row.gain, "Standard error": row.standard_error,
                "Detectable at 5%": row.detectable_gain,
                "As a share of the baseline": f"{row.detectable_share_of_baseline:.0%}",
                "Detectable among eight claims": row.detectable_gain_holm,
            }
    table = pd.DataFrame.from_dict(out, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Customers", comparison])
    return table


def alone_table(alone):
    """The two stored scores used directly as rankings, against CausalPFN Original, in each group of customers."""
    rows = {}
    for row in alone.itertuples():
        kind = INTERVAL[row.measure]
        rows[(row.configuration, STAGE_NAMES[row.stage], MEASURES[row.measure])] = {
            "Value": row.value, "Baseline": row.reference_value, "Gain": row.gain,
            "95% interval": f"{getattr(row, f'{kind}_low'):+.2f} to {getattr(row, f'{kind}_high'):+.2f}",
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Score used as the ranking", "Customers", "Measure"])
    return table


# Views for the semester 1 summary: how a ranking is scored, and each model against itself with added features.
def scoring_figure(reach, reaches=(10, 30)):
    """How a ranking is scored, shown on the baseline's test curve against contacting customers at random."""
    if reach.groupby("reach").baseline_buyers.nunique().ne(1).any():
        raise ValueError("Expected one baseline curve")
    curve = reach.drop_duplicates("reach").set_index("reach", verify_integrity=True).sort_index()
    buyers = curve.baseline_buyers
    at_random = buyers.index.to_numpy() / 100 * buyers.iloc[-1]
    qini = float((buyers - at_random).mean())
    color = STYLES[BASELINE[0]][0]
    share, ranked, chance = np.r_[0, buyers.index], np.r_[0, buyers], np.r_[0, at_random]
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    ax.fill_between(share, chance, ranked, color=color, alpha=0.13,
                    label=f"Gap between the two lines · its mean is the Qini, {qini:.2f}")
    ax.plot(share, ranked, color=color, linewidth=2, label="CausalPFN Original · SMS sent in ranking order")
    ax.plot(share, chance, "--", color="#58697b", linewidth=1.2, label="SMS sent to customers at random")
    for position in reaches:
        ax.scatter(position, buyers[position], color=color, s=34, zorder=3, edgecolors="white", linewidths=0.6)
        ax.annotate(f"Top {position}%: {curve.baseline_yield[position]:.0f} extra buyers per 1,000 SMS",
                    (position, buyers[position]), xytext=(8, -14), textcoords="offset points", fontsize=8,
                    color="#273746")
    ax.set(xlim=(0, 100), ylim=(0, None))
    ax.set_xlabel("Share of customers sent an SMS (%)", fontsize=9)
    ax.set_ylabel("Extra buyers per 1,000 customers", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("How a ranking is scored · the baseline on the 40,008 test customers", fontsize=11)
    return fig


ADDITION_NAMES = {**FEATURES, ALL_BLOCKS: f"{ALL_BLOCKS} · both"}


def addition_table(oof_scores, test_scores, hosts, measure="qini"):
    """Change from a model's own Original when features are added, out of fold and on the test customers."""
    kind = INTERVAL[measure]
    rows = {}
    for host in hosts:
        oof = oof_scores[oof_scores.host.eq(host) & oof_scores.measure.eq(measure) & oof_scores.bootstrap.eq(kind)]
        oof = oof.set_index("configuration", verify_integrity=True)
        test = test_scores[test_scores.host.eq(host) & test_scores.measure.eq(measure)
                           & test_scores.reference_host.eq(host) & test_scores.reference.eq("Original")]
        test = test.set_index("configuration", verify_integrity=True)
        for configuration, name in ADDITION_NAMES.items():
            before, after = oof.loc[configuration], test.loc[configuration]
            rows[(host, name)] = {
                ("Out of fold", "Change"): before.gain, ("Out of fold", "Low"): before.pointwise_low,
                ("Out of fold", "High"): before.pointwise_high, ("Out of fold", "Qualified"): bool(before.eligible),
                ("Test", "Change"): after.gain, ("Test", "Low"): after[f"{kind}_low"],
                ("Test", "High"): after[f"{kind}_high"],
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Model", "Features added"])
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def addition_figure(additions, measure="qini"):
    """Each model with added features against the same model without them; one panel per model."""
    hosts = list(dict.fromkeys(additions.index.get_level_values("Model")))
    fig, axes = plt.subplots(1, len(hosts), figsize=(11.4 if len(hosts) > 1 else 7.2, 3.5), sharex=True,
                             sharey=True, layout="constrained", squeeze=False)
    stages = (("Out of fold", "o", -0.17, True), ("Test", "^", 0.17, False))
    unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
    for ax, host in zip(axes.flat, hosts, strict=True):
        rows, color = additions.loc[host], STYLES[host][0]
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for y, (_, row) in enumerate(rows.iterrows()):
            for stage, marker, offset, filled in stages:
                ax.hlines(y + offset, row[(stage, "Low")], row[(stage, "High")], color=color, linewidth=2,
                          alpha=0.55 if filled else 0.3)
                ax.scatter(row[(stage, "Change")], y + offset, marker=marker, s=46, zorder=3, linewidths=1.2,
                           edgecolors=color, facecolors=color if filled else "white")
        ax.set(yticks=range(len(rows)), ylim=(len(rows) - 0.5, -0.5))
        ax.set_yticklabels(rows.index, fontsize=8)
        ax.set_title(f"{host} with added features against {host} Original", loc="left", fontsize=10, color=color,
                     weight="bold")
        ax.set_xlabel(f"{MEASURES[measure]} change from {host} Original · {unit}", fontsize=9)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", color="#4e6273", linewidth=2,
                      label="Out of fold · 131,835 customers · 95% interval"),
               Line2D([], [], marker="^", markerfacecolor="white", color="#4e6273", linewidth=2, alpha=0.7,
                      label="Test · 40,008 customers · 95% interval")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    return fig


def alone_figure(score_alone, measures=("qini", "yield_10")):
    """The Qwen3 8B score C used alone as the ranking, against CausalPFN Original, with 95% intervals."""
    score = score_alone[score_alone.host.eq(LLM_HOST) & score_alone.configuration.eq("Score C alone")]
    rows = [(f"Score C alone · {STAGE_NAMES[stage].lower()}", score[score.stage.eq(stage)], STYLES[LLM_HOST][0])
            for stage in ("out of fold", "test", "pooled")]
    fig, axes = plt.subplots(1, len(measures), figsize=(11.4, 2.8), sharey=True, layout="constrained")
    for ax, measure in zip(axes, measures, strict=True):
        kind = INTERVAL[measure]
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for y, (_, frame, color) in enumerate(rows):
            row = frame[frame.measure.eq(measure)].iloc[0]
            ax.hlines(y, row[f"{kind}_low"], row[f"{kind}_high"], color=color, linewidth=2, alpha=0.55)
            ax.scatter(row.gain, y, color=color, marker=STYLES[LLM_HOST][1], s=50, zorder=3, edgecolors="white",
                       linewidths=0.6)
        ax.set(yticks=range(len(rows)), ylim=(len(rows) - 0.5, -0.5))
        ax.set_yticklabels([name for name, _, _ in rows], fontsize=8)
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"Gain over CausalPFN Original · {unit}", fontsize=9)
        ax.set_title(f"{MEASURES[measure]} · 95% interval", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("The Qwen3 8B score C used alone as the ranking, against CausalPFN Original", fontsize=11)
    return fig


def _scoring_curves(reach, policies):
    """Each ranking's extra buyers and yield at every reach, and the line for the SMS sent at random."""
    if reach.groupby("reach").baseline_buyers.nunique().ne(1).any():
        raise ValueError("Expected one baseline curve")
    baseline = reach.drop_duplicates("reach").set_index("reach", verify_integrity=True).sort_index()
    chance = pd.Series(baseline.index.to_numpy() / 100 * baseline.baseline_buyers.iloc[-1], index=baseline.index)
    curves = {}
    for host, configuration in policies:
        if (host, configuration) == BASELINE:
            curves[(host, configuration)] = baseline.baseline_buyers, baseline.baseline_yield
            continue
        curve = _one(reach, host, configuration).set_index("reach", verify_integrity=True).sort_index()
        if not curve.index.equals(baseline.index):
            raise ValueError(f"{host} {configuration} is not scored at every reach")
        curves[(host, configuration)] = curve.buyers_per_1000_customers, curve.yield_per_1000_sms
    return baseline, chance, curves


def scoring_qini(reach, policies):
    """Test Qini of each ranking: the mean gap between its curve and the SMS sent at random."""
    _, chance, curves = _scoring_curves(reach, policies)
    return pd.Series({policy: float((buyers - chance).mean()) for policy, (buyers, _) in curves.items()})


def scoring_grid(reach, policies, columns=2, reaches=(10, 30), title=None):
    """The scoring picture for several policies: each ranking's extra buyers against sending the SMS at random.

    The grey line repeats CausalPFN Original, so a panel also shows where the policy is ahead of the baseline.
    Every curve ends at the same point, because a 100% campaign contacts everyone whatever the ranking.
    """
    baseline, chance, curves = _scoring_curves(reach, policies)
    qini = scoring_qini(reach, policies)
    share = np.r_[0, baseline.index]
    rows = (len(policies) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5.7 * columns, 3.7 * rows + 0.6), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, (host, configuration) in zip(axes.flat, policies, strict=False):
        buyers, yields = curves[(host, configuration)]
        color = STYLES[host][0]
        if (host, configuration) != BASELINE:
            ax.plot(share, np.r_[0, baseline.baseline_buyers], color="#9aa5b1", linewidth=1.1)
        ax.fill_between(share, np.r_[0, chance], np.r_[0, buyers], color=color, alpha=0.13)
        ax.plot(share, np.r_[0, buyers], color=color, linewidth=1.9)
        ax.plot(share, np.r_[0, chance], "--", color="#58697b", linewidth=1.1)
        for position in reaches:
            ax.scatter(position, buyers[position], color=color, s=28, zorder=3, edgecolors="white", linewidths=0.6)
            ax.annotate(f"Top {position}%: {yields[position]:.0f} per 1,000 SMS", (position, buyers[position]),
                        xytext=(9, -15), textcoords="offset points", fontsize=7.5, color="#273746", zorder=4,
                        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        if configuration in ADDITION_NAMES:
            name = f"{host} + {configuration}"
        elif host == LLM_HOST:
            name = f"{host} {configuration[:1].lower()}{configuration[1:]}"
        else:
            name = _policy_label(host, configuration)
        ax.set_title(f"{name} · Qini {qini[(host, configuration)]:.2f}", loc="left", fontsize=10, color=color,
                     weight="bold")
        ax.set(xlim=(0, 100), ylim=(0, None))
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Share of customers sent an SMS (%)", fontsize=8.5)
    for ax in axes.flat[len(policies):]:
        ax.set_visible(False)
    handles = [
        Line2D([], [], color="#4e6273", linewidth=1.9, label="SMS sent in the ranking's order"),
        Line2D([], [], color="#9aa5b1", linewidth=1.1, label="CausalPFN Original, for reference"),
        Line2D([], [], color="#58697b", linewidth=1.1, linestyle="--", label="SMS sent to customers at random"),
        Line2D([], [], color="#4e6273", linewidth=7, alpha=0.2, label="Gap to random · its mean is the Qini"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.supylabel("Extra buyers per 1,000 customers", fontsize=9)
    fig.suptitle(title or "How each ranking scores on the 40,008 test customers", fontsize=11)
    return fig


# The CUPED check: every gain again on a purchase outcome with its predictable part removed.
CUPED_MEASURES = ("qini", "yield_10")
PUBLISHED_COLOR = "#8b98a5"


def cuped_covariate(covariate):
    """How well the pre-SMS prediction explains purchase in each group of customers."""
    table = pd.DataFrame({
        "Customers": covariate.customers.to_numpy(),
        "AUC of the purchase prediction": covariate.auc.to_numpy(),
        "Slope theta": covariate.theta.to_numpy(),
        "Purchase variance removed": [f"{value:.1%}" for value in covariate.variance_removed],
        "Gap in the prediction between the arms": covariate.prediction_gap_between_arms.to_numpy(),
        "Standard error of the gap": covariate.prediction_gap_standard_error.to_numpy(),
    }, index=pd.Index([name.capitalize() for name in covariate.group], name="Customers scored"))
    return table


def _cuped_versus_baseline(cuped, stage):
    return cuped[cuped.stage.eq(stage) & cuped.reference_host.eq(BASELINE[0]) & cuped.reference.eq(BASELINE[1])]


def cuped_claims(cuped, claims, family="primary"):
    """The comparisons of the preregistered claims on the test customers, before and after CUPED.

    The intervals use the resamples of the pooled comparison, so the ones before CUPED differ slightly from the
    preregistered intervals. CUPED was not part of the registration, so this is a description, not a retest.
    """
    keys = ["host", "configuration", "reference_host", "reference", "measure"]
    test = cuped[cuped.stage.eq("test")]
    merged = claims[claims.family.eq(family)][["claim", *keys]].merge(test, on=keys, validate="one_to_one")
    rows = {}
    for row in merged.itertuples():
        kind = INTERVAL[row.measure]
        after = (getattr(row, f"cuped_{kind}_low"), getattr(row, f"cuped_{kind}_high"))
        rows[(row.claim, f"{row.host} {row.configuration} against {row.reference_host} {row.reference}")] = {
            "Test gain": row.gain,
            "95% interval": f"{getattr(row, f'{kind}_low'):+.2f} to {getattr(row, f'{kind}_high'):+.2f}",
            "Test gain after CUPED": row.cuped_gain,
            "95% interval after CUPED": f"{after[0]:+.2f} to {after[1]:+.2f}",
            "Interval above zero after CUPED": "yes" if after[0] > 0 else "no",
        }
    return _grouped_index(pd.DataFrame.from_dict(rows, orient="index"), ("Registered claim", "Comparison"))


def cuped_table(cuped, groups, stage="pooled", measures=CUPED_MEASURES):
    """Each policy's gain over the baseline on the purchase outcome and after CUPED, with the interval's change."""
    frame, rows = _cuped_versus_baseline(cuped, stage), {}
    for group, host, configuration in _grouped(groups):
        entry = {}
        for measure in measures:
            row, kind, name = _one(frame, host, configuration, measure=measure).iloc[0], INTERVAL[measure], \
                MEASURES[measure]
            entry[(name, "Gain")] = row.gain
            entry[(name, "95% interval")] = f"{row[f'{kind}_low']:+.2f} to {row[f'{kind}_high']:+.2f}"
            entry[(name, "Gain after CUPED")] = row.cuped_gain
            entry[(name, "95% interval after CUPED")] = (f"{row[f'cuped_{kind}_low']:+.2f} to "
                                                         f"{row[f'cuped_{kind}_high']:+.2f}")
            entry[(name, "Interval width")] = f"{row[f'{kind}_interval_ratio'] - 1:+.0%}"
        rows[(group, _policy_label(host, configuration))] = entry
    table = _grouped_index(pd.DataFrame.from_dict(rows, orient="index"))
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def cuped_figure(cuped, groups, stage="pooled", measures=CUPED_MEASURES):
    """Gain over the baseline with its 95% interval, on the purchase outcome and after CUPED."""
    frame, policies = _cuped_versus_baseline(cuped, stage), _grouped(groups)
    fig, axes = plt.subplots(1, len(measures), figsize=(11.4, 0.5 * len(policies) + 1.9), sharey=True,
                             layout="constrained")
    for ax, measure in zip(axes, measures, strict=True):
        kind = INTERVAL[measure]
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for y, (_, host, configuration) in enumerate(policies):
            row = _one(frame, host, configuration, measure=measure).iloc[0]
            color, marker = STYLES[host][0], STYLES[host][1]
            ax.hlines(y - 0.17, row[f"{kind}_low"], row[f"{kind}_high"], color=PUBLISHED_COLOR, linewidth=2)
            ax.scatter(row.gain, y - 0.17, marker=marker, s=34, facecolors="white", edgecolors=PUBLISHED_COLOR,
                       linewidths=1.2, zorder=3)
            ax.hlines(y + 0.17, row[f"cuped_{kind}_low"], row[f"cuped_{kind}_high"], color=color, linewidth=2,
                      alpha=0.55)
            ax.scatter(row.cuped_gain, y + 0.17, color=color, marker=marker, s=46, zorder=3, edgecolors="white",
                       linewidths=0.6)
        ax.set(yticks=range(len(policies)), ylim=(len(policies) - 0.5, -0.5))
        ax.set_yticklabels([_policy_label(host, configuration) for _, host, configuration in policies], fontsize=8)
        unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
        ax.set_xlabel(f"Gain over CausalPFN Original · {unit}", fontsize=9)
        ax.set_title(f"{MEASURES[measure]} · {kind} bootstrap 95%", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([], [], marker="s", color=PUBLISHED_COLOR, markerfacecolor="white", linewidth=2,
               label="Purchase outcome, as reported above"),
        Line2D([], [], marker="s", color="#4e6273", linewidth=2, label="After CUPED"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Gain over CausalPFN Original, {STAGE_NAMES[stage].split(' · ')[0].lower()} customers: "
                 "before and after CUPED", fontsize=11)
    return fig


def cuped_change_figure(cuped, groups, stage="pooled", measure="qini"):
    """What CUPED changed for each policy: how far its estimated gain moved and how much its interval shrank."""
    frame, policies, kind = _cuped_versus_baseline(cuped, stage), _grouped(groups), INTERVAL[measure]
    rows = [_one(frame, host, configuration, measure=measure).iloc[0] for _, host, configuration in policies]
    unit = "buyers per 1,000 customers" if measure == "qini" else "buyers per 1,000 SMS"
    panels = (
        ([row.cuped_gain - row.gain for row in rows], "{:+.2f}", "Shift of the estimated gain",
         f"Gain after CUPED minus gain as reported · {unit}"),
        ([100 * (row[f"{kind}_interval_ratio"] - 1) for row in rows], "{:+.0f}%", "Change in the 95% interval's width",
         "Width after CUPED against width as reported"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 0.36 * len(policies) + 1.7), sharey=True, layout="constrained")
    for ax, (values, pattern, title, xlabel) in zip(axes, panels, strict=True):
        ax.axvline(0, color="#58697b", linestyle="--", linewidth=0.9)
        for y, ((_, host, _), value) in enumerate(zip(policies, values, strict=True)):
            color, marker = STYLES[host][0], STYLES[host][1]
            ax.hlines(y, 0, value, color=color, linewidth=2, alpha=0.55)
            ax.scatter(value, y, color=color, marker=marker, s=46, zorder=3, edgecolors="white", linewidths=0.6)
            side = 1 if value >= 0 else -1
            ax.annotate(pattern.format(value).replace("-", "\N{MINUS SIGN}"), (value, y), xytext=(8 * side, 0),
                        textcoords="offset points", ha="left" if side > 0 else "right", va="center", fontsize=8,
                        color="#4e6273")
        low, high = min(0, *values), max(0, *values)
        pad = 0.16 * (high - low)
        ax.set_xlim(low - pad, high + pad)
        ax.set(yticks=range(len(policies)), ylim=(len(policies) - 0.5, -0.5))
        ax.set_yticklabels([_policy_label(host, configuration) for _, host, configuration in policies], fontsize=8)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].xaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%".replace("-", "\N{MINUS SIGN}") if value else "0%")
    fig.suptitle(f"What CUPED changed in each policy's {MEASURES[measure]} gain over CausalPFN Original, "
                 f"{STAGE_NAMES[stage].split(' · ')[0].lower()} customers", fontsize=11)
    return fig
