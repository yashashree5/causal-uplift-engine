"""Score the models added after the stable X5 study: TabPFN, X Learner and DA Learner.

``stable_learners.py`` fits the three in the study's design. This script scores them exactly as the study scored
PTONet, CHAUN and CausalPFN, and as ``stable_kanite_scores.py`` scored KANITE:

* **Out of fold.** Each model's seed ensemble inside the five folds, with the customer and seed draws of
  ``stable_scores.py``. Gains over the model's own Original decide which configuration it would select, and gains
  over CausalPFN Original compare it with the baseline.
* **Test.** The 40,008 test customers with the draws of ``stable_confirm.py``, and the views of
  ``stable_baseline.py``: every reach, the share of resamples ahead, each seed and the swapped customers.
* **Pooled.** All 171,843 customers, combined by customer count as in ``stable_pooled.py``.

It also writes three tables that span every model:

* ``versus_classical.csv``: each model's Original against X Learner Original and DA Learner Original.
* ``score_alone.csv``: two stored scores used directly as rankings, the 2,048-customer TabPFN estimate that used to
  be feature B and the Qwen3 8B score C.
* ``detectable_gain.csv``: the standard error of each gain over the baseline and the gain a comparison of that
  precision could have detected.

The three models joined after the test results were known, so nothing here is preregistered and no interval is
adjusted for the number of comparisons. Before scoring anything new, each stage reproduces published results of
the study from the same draws and stops if any value differs.

    python experiments/retailhero_abcd/stable_added.py
    python experiments/retailhero_abcd/stable_added.py --publish-only
"""

import argparse
import json
import shutil
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import stable_baseline as sb
import stable_scores as ss
from numba import set_num_threads
from stable_learners import HOSTS, LABELS, RUNS
from stable_reported import REPORTED, grid

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_stable_added"
KANITE_RUN = ROOT / "outputs/retailhero_stable_kanite"
REPORT = ROOT / "reports/x5-comparison"
KANITE = "KANITE"
CLASSICAL = ("XLearner", "DALearner")
STUDY_HOSTS = ss.HOSTS
MODELS = (*STUDY_HOSTS, KANITE, *HOSTS)  # Every model, the study's three first.
ALONE = (("TabPFN", "Feature B alone"), (sb.LLM, "Score C alone"))
REPS = 5000
KINDS = ("joint", "customer")
STAGES = ("out of fold", "test", "pooled")
POWER = 0.8
CLAIMS = 8  # Preregistered claims in each Holm family.
PUBLISHED = {
    "oof_scores.csv": "stable-added-oof-scores.csv",
    "oof_versus_causalpfn.csv": "stable-added-oof-versus-causalpfn.csv",
    "oof_seed_scores.csv": "stable-added-oof-seed-scores.csv",
    "oof_fold_versus_causalpfn.csv": "stable-added-oof-fold-versus-causalpfn.csv",
    "test_scores.csv": "stable-added-test-scores.csv",
    "reach.csv": "stable-added-test-reach-versus-causalpfn.csv",
    "share_ahead.csv": "stable-added-test-share-ahead.csv",
    "seeds.csv": "stable-added-test-seed-versus-causalpfn.csv",
    "swaps.csv": "stable-added-test-swaps-versus-causalpfn.csv",
    "pooled.csv": "stable-added-pooled-versus-causalpfn.csv",
    "fits.csv": "stable-added-fits.csv",
    "versus_classical.csv": "stable-versus-classical.csv",
    "score_alone.csv": "stable-score-alone.csv",
    "detectable_gain.csv": "stable-detectable-gain.csv",
}


def named(table):
    """Replace the hosts' folder names by the names the report uses."""
    for column in ("host", "reference_host"):
        if column in table.columns:
            table[column] = table[column].replace(LABELS)
    if "reference" in table.columns:
        for host, label in LABELS.items():
            table["reference"] = table["reference"].str.replace(f"{host} ", f"{label} ", regex=False)
    return table


def seeds_of(runs, host):
    """The training seeds a host was fitted with, from its design record."""
    design = json.loads((runs[host] / f"design-{host.lower()}.json").read_bytes())
    if design["configurations"] != list(REPORTED):
        raise ValueError(f"{LABELS[host]} was fitted for other configurations")
    return design["seeds"]


def context_of(run):
    """The largest number of customers a TabPFN purchase model of this run could see."""
    return json.loads((run / "design-tabpfn.json").read_bytes())["settings"]["context"]


def fit_records(runs, test_runs):
    """One row per added fit in the columns of the study's fit records. None of the three trains in epochs."""
    rows = []
    for host in HOSTS:
        seeds = seeds_of(runs, host)
        places = [("oof", fold, runs[host] / "folds" / str(fold) / "models") for fold in ss.FOLDS]
        places.append(("confirm", None, test_runs[host] / "confirm/models"))
        for stage, fold, folder in places:
            for config in REPORTED:
                for seed in seeds:
                    record = json.loads((folder / f"{host.lower()}_{seed}_{config}/complete.json").read_bytes())
                    rows.append(dict(stage=stage, fold=fold, host=host, seed=seed, configuration=config,
                                     best_epoch=np.nan, epochs_run=np.nan, best_tune_loss=np.nan,
                                     seconds=record["runtime_seconds"],
                                     device="GPU" if host == "TabPFN" else "CPU"))
    return named(pd.DataFrame(rows))


def alone_folds(inputs, reps):
    """Out-of-fold values of the two stored scores, with the draws of ``ss.score_folds``."""
    ids, assignments, t, y = ss.read_roster(inputs)
    with np.load(inputs / "inputs/C.npz", allow_pickle=False) as z:
        order = np.argsort(z["id"])
        position = order[np.searchsorted(z["id"][order], ids)]
        np.testing.assert_array_equal(z["id"][position], ids)
        adapter = z["score"].astype(np.float64)[position]
    k = len(ss.SEEDS)
    rng = np.random.default_rng(ss.SEED_DRAW_SEED)
    joint = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(reps)]).astype(np.int64)
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)
    totals = dict.fromkeys(("point", "seed", "joint", "customer"), 0.0)
    for fold in ss.FOLDS:
        with np.load(inputs / f"inputs/fold_{fold}/rows.npz") as z:
            hold = z["hold"]
        np.testing.assert_array_equal(np.sort(hold), np.flatnonzero(assignments == fold))
        with np.load(inputs / f"inputs/fold_{fold}/B.npz") as z:
            estimate = z["hold"][:, 0].astype(np.float64)
        scores = (estimate, adapter[hold])  # In the order of ALONE.
        if not all(np.isfinite(s).all() for s in scores):
            raise ValueError(f"Non-finite stored score in fold {fold}")
        ranks = np.stack([np.stack([ss.seed_ranks(s, ids[hold])] * k) for s in scores]).astype(np.int32)
        n, tt, yy = len(hold), t[hold], y[hold]
        idrank = np.argsort(np.argsort(ids[hold], kind="stable"), kind="stable").astype(np.int64)
        cutoffs = np.array([round(g * n / ss.GRID) for g in range(1, ss.GRID + 1)], dtype=np.int64)
        counts = ss.draw_counts(tt, ss.CUSTOMER_SEED + fold, reps)
        runs = {"point": (np.ones((1, k), np.int64), np.ones((1, n), np.uint8)),
                "seed": (np.eye(k, dtype=np.int64), np.ones((k, n), np.uint8)),
                "joint": (joint, counts), "customer": (np.ones((reps, k), np.int64), counts)}
        for name, (seed_counts, weights) in runs.items():
            totals[name] = totals[name] + n / len(ids) * ss.values_for(name, ranks, seed_counts, weights, idrank,
                                                                       tt, yy, cutoffs, reach_rows)
    return totals


def out_of_fold(runs, stable_run, kanite_run, inputs):
    """Every model's out-of-fold cube for the reported configurations, after CausalPFN's reproduces the study."""
    cubes, folds = {}, {}
    with grid(ss, REPORTED):
        study, _, study_folds = ss.score_folds(stable_run, inputs, REPS, hosts=STUDY_HOSTS)
        for h, host in enumerate(STUDY_HOSTS):
            cubes[host] = {name: values[:, h * len(REPORTED):(h + 1) * len(REPORTED)] for name, values in study.items()}
        cubes[KANITE], _, _ = ss.score_folds(kanite_run, inputs, REPS, hosts=(KANITE,))
        for host in HOSTS:
            cubes[host], _, folds[host] = ss.score_folds(runs[host], inputs, REPS, hosts=(host,))
        baseline, original = cubes[sb.REFERENCE[0]], REPORTED.index("Original")
        published = pd.read_csv(stable_run / "scoring/configuration_scores.csv")
        published = published[published.host.eq(sb.REFERENCE[0]) & published.configuration.isin(REPORTED)]
        for row in published.itertuples():
            p, k = REPORTED.index(row.configuration), ss.MEASURES.index(row.measure)
            boot = baseline[row.bootstrap][:, p, k] - baseline[row.bootstrap][:, original, k]
            ours = [baseline["point"][0, p, k], baseline["point"][0, p, k] - baseline["point"][0, original, k],
                    *np.quantile(boot, [0.025, 0.975])]
            np.testing.assert_allclose(ours, [row.value, row.gain, row.pointwise_low, row.pointwise_high], rtol=0,
                                       atol=1e-9, err_msg=f"Out of fold CausalPFN {row.configuration} {row.measure}")
        scores, versus, seeds, by_fold = [], [], [], []
        reference = study_folds[study_folds.kind.eq("point") & study_folds.host.eq(sb.REFERENCE[0])
                                & study_folds.configuration.eq("Original")].melt(
            id_vars=["fold"], value_vars=list(ss.MEASURES), var_name="measure", value_name="baseline_value")
        for host in HOSTS:
            cube = cubes[host]
            both = {name: np.concatenate([cube[name], baseline[name]], axis=1) for name in cube}
            pair = (host, sb.REFERENCE[0])
            scores += [ss.selection_tables(cube["point"][0], cube[kind], kind, (host,)) for kind in KINDS]
            versus += [ss.cross_host_table(both["point"][0], both[kind], kind, pair) for kind in KINDS]
            seeds.append(pd.DataFrame([dict(seed=s + 1, host=host, configuration=config,
                                            **{m: cube["seed"][s, p, k] for k, m in enumerate(ss.MEASURES)})
                                       for s in range(len(ss.SEEDS)) for p, config in enumerate(REPORTED)]))
            ours = folds[host][folds[host].kind.eq("point")].melt(
                id_vars=["host", "configuration", "fold", "customers"], value_vars=list(ss.MEASURES),
                var_name="measure")
            merged = ours.merge(reference, on=["fold", "measure"], validate="many_to_one")
            merged["gain"] = merged.value - merged.baseline_value
            by_fold.append(merged.sort_values(["configuration", "measure", "fold"], kind="stable"))
    tables = {"oof_scores.csv": scores, "oof_versus_causalpfn.csv": versus, "oof_seed_scores.csv": seeds,
              "oof_fold_versus_causalpfn.csv": by_fold}
    tables = {name: named(pd.concat(parts, ignore_index=True)) for name, parts in tables.items()}
    keys = [(host, config) for host in MODELS for config in REPORTED]
    block = {name: np.concatenate([cubes[host][name] for host in MODELS], axis=1) for name in study}
    alone = alone_folds(inputs, REPS)
    block = {name: np.concatenate([block[name], alone[name]], axis=1) for name in block}
    return [*keys, *ALONE], block, tables, len(published)


def fitted_test_ranks(run, host, seeds, ids):
    """Rank the test customers with every confirmation fit of a host; a single fit fills every seed slot."""
    ranks = []
    for config in REPORTED:
        rows = []
        for seed in seeds:
            folder = run / "confirm/models" / f"{host.lower()}_{seed}_{config}"
            record = json.loads((folder / "complete.json").read_bytes())
            if sb.sha(folder / "predictions.npz") != record["files"]["predictions.npz"]:
                raise ValueError(f"Changed predictions in {folder}")
            with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["id_test"], ids)
                rows.append(ss.seed_ranks(z["test"], ids))
        ranks.append(np.stack(rows * (len(ss.SEEDS) // len(rows))))
    return np.stack(ranks).astype(np.int32)


def compare(keys, values, policy, reference, measure):
    """One policy against another on test, in the columns of the published test scores."""
    p, ref, m = keys.index(policy), keys.index(reference), sb.PUBLISHED[measure]
    gain = values["point"][0, p, m] - values["point"][0, ref, m]
    row = dict(host=policy[0], configuration=policy[1], reference_host=reference[0], reference=reference[1],
               measure=measure, value=values["point"][0, p, m], reference_value=values["point"][0, ref, m],
               gain=gain, seeds_better=int((values["seed"][:, p, m] > values["seed"][:, ref, m]).sum()))
    for kind in KINDS:
        boot = values[kind][:, p, m] - values[kind][:, ref, m]
        p_value, lower = (np.nan, 0.0) if p == ref else sb.one_sided(gain, boot)
        row.update({f"{kind}_p": p_value, f"{kind}_lower95": lower, f"{kind}_low": np.quantile(boot, 0.025),
                    f"{kind}_high": np.quantile(boot, 0.975)})
    return row


def test_ranks(runs, stable_run, kanite_run, seeds):
    """Every policy's seed rankings of the test customers, with the customers' treatment and outcome."""
    confirm = stable_run / "confirm"
    stable_keys, stable_ranks, ids, t, y = sb.load(confirm)
    kept = [(host, config) for host in STUDY_HOSTS for config in REPORTED]
    keys = [*kept, *[(KANITE, config) for config in REPORTED]]
    ranks = [stable_ranks[[stable_keys.index(key) for key in kept]],
             fitted_test_ranks(kanite_run, KANITE, ss.SEEDS, ids)]
    for host in HOSTS:
        keys += [(host, config) for config in REPORTED]
        ranks.append(fitted_test_ranks(runs[host], host, seeds[host], ids))
    with np.load(confirm / "inputs/split.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["test_id"], ids)
    with np.load(confirm / "inputs/B.npz", allow_pickle=False) as z:
        estimate = z["hold"][:, 0].astype(np.float64)
    keys += list(ALONE)
    ranks += [np.stack([ss.seed_ranks(estimate, ids)] * len(ss.SEEDS))[None],
              stable_ranks[[stable_keys.index(ALONE[1])]]]
    return keys, np.concatenate(ranks).astype(np.int32), ids, t, y


def test_stage(runs, stable_run, kanite_run, seeds):
    """Every model on the test customers, after the study's published contrasts reproduce from the same draws."""
    confirm = stable_run / "confirm"
    keys, ranks, ids, t, y = test_ranks(runs, stable_run, kanite_run, seeds)
    values, counts, cutoffs, orders = sb.cubes(ranks, ids, t, y, REPS)
    published = pd.read_csv(confirm / "results/test_scores.csv")
    published = published[published.reference_host.eq(sb.REFERENCE[0]) & published.reference.eq(sb.REFERENCE[1])
                          & published.configuration.isin(REPORTED)]
    base = keys.index(sb.REFERENCE)
    for row in published.itertuples():
        p, m = keys.index((row.host, row.configuration)), sb.PUBLISHED[row.measure]
        ours = [values["point"][0, p, m], values["point"][0, p, m] - values["point"][0, base, m]]
        theirs = [row.value, row.gain]
        for kind in KINDS:
            boot = values[kind][:, p, m] - values[kind][:, base, m]
            ours += list(np.quantile(boot, [0.025, 0.975]))
            theirs += [getattr(row, f"{kind}_low"), getattr(row, f"{kind}_high")]
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-9, err_msg=f"Test {row.host} {row.configuration}")
    alone = pd.read_csv(confirm / "baseline_views/llm_alone.csv")
    alone = alone[alone.configuration.eq(ALONE[1][1])]
    for row in alone.itertuples():
        ours = compare(keys, values, ALONE[1], sb.REFERENCE, row.measure)
        np.testing.assert_allclose([ours["value"], ours["gain"], ours["joint_low"], ours["customer_high"]],
                                   [row.value, row.gain, row.joint_low, row.customer_high], rtol=0, atol=1e-9,
                                   err_msg=f"Score C alone {row.measure}")
    scores = pd.DataFrame([compare(keys, values, (host, config), reference, measure)
                           for host in HOSTS for reference in ((host, "Original"), sb.REFERENCE)
                           for config in REPORTED for measure in ss.MEASURES])
    sb.SEEDED = tuple(host for host in HOSTS if len(seeds[host]) > 1)
    tables = {"test_scores.csv": scores, "reach.csv": sb.reach_table(keys, values, cutoffs),
              "share_ahead.csv": sb.share_table(keys, values), "seeds.csv": sb.seed_table(keys, values),
              "swaps.csv": sb.swap_table(keys, orders, counts, cutoffs, t, y)}
    for name in ("reach.csv", "share_ahead.csv", "seeds.csv", "swaps.csv"):
        shown = [*HOSTS, sb.REFERENCE[0]] if name == "reach.csv" else list(HOSTS)
        table = tables[name]
        rows = table.host.isin(shown) & (table.host.ne(sb.REFERENCE[0]) | table.configuration.eq("Original"))
        if name == "seeds.csv":  # A stored score is one ranking repeated in every seed slot, so it has no seed rows.
            rows &= table.configuration.isin(REPORTED)
        tables[name] = table[rows]
    if tables["seeds.csv"].groupby(["host", "configuration", "measure"]).value.nunique().le(1).any():
        raise ValueError("A policy with one ranking is in the seed table")
    tables = {name: named(table.reset_index(drop=True)) for name, table in tables.items()}

    # The same customers again with the out-of-fold stage's seed draws, for pooling with the folds.
    n, k = len(ids), ranks.shape[1]
    idrank = np.argsort(np.argsort(ids, kind="stable"), kind="stable").astype(np.int64)
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)
    rng = np.random.default_rng(ss.SEED_DRAW_SEED)
    shared = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(REPS)]).astype(np.int64)
    draws = {"point": (np.ones((1, k), np.int64), np.ones((1, n), np.uint8)),
             "seed": (np.eye(k, dtype=np.int64), np.ones((k, n), np.uint8)),
             "joint": (shared, counts), "customer": (np.ones((REPS, k), np.int64), counts)}
    block = {name: ss.values_for(name, ranks, sc, w, idrank, t, y, cutoffs, reach_rows)
             for name, (sc, w) in draws.items()}
    # The preregistered draws, in the three published measures, for the detectable gain on test.
    measured = {name: array[:, :, [sb.PUBLISHED[m] for m in ss.MEASURES]] for name, array in values.items()}
    return keys, block, measured, tables, n, len(published) + len(alone)


def gain(block, keys, policy, reference, measure, name="point"):
    k = ss.MEASURES.index(measure)
    return block[name][:, keys.index(policy), k] - block[name][:, keys.index(reference), k]


def interval(draws, prefix):
    low, high = np.quantile(draws, [0.025, 0.975])
    return {f"{prefix}_low": low, f"{prefix}_high": high, f"{prefix}_share_ahead": float((draws > 0).mean())}


def pooled_table(keys, oof, test, pooled):
    """Every added configuration against CausalPFN Original on all customers, with each stage's own gain."""
    rows = []
    for host in HOSTS:
        for config in REPORTED:
            for k, measure in enumerate(ss.MEASURES):
                policy, base = (host, config), sb.REFERENCE
                row = dict(host=host, configuration=config, measure=measure,
                           value=pooled["point"][0, keys.index(policy), k],
                           baseline_value=pooled["point"][0, keys.index(base), k],
                           gain=float(gain(pooled, keys, policy, base, measure)[0]),
                           seeds_better=int((gain(pooled, keys, policy, base, measure, "seed") > 0).sum()),
                           out_of_fold_gain=float(gain(oof, keys, policy, base, measure)[0]),
                           test_gain=float(gain(test, keys, policy, base, measure)[0]))
                for kind in KINDS:
                    row.update(interval(gain(pooled, keys, policy, base, measure, kind), kind))
                between = (gain(test, keys, policy, base, measure, "customer")
                           - gain(oof, keys, policy, base, measure, "customer"))
                row.update(stage_difference=row["test_gain"] - row["out_of_fold_gain"],
                           stage_difference_low=np.quantile(between, 0.025),
                           stage_difference_high=np.quantile(between, 0.975))
                rows.append(row)
    return named(pd.DataFrame(rows))


def contrast_rows(blocks, keys, policy, reference):
    """One policy against another in each stage, with both bootstrap intervals."""
    rows = []
    for stage, block in blocks.items():
        for k, measure in enumerate(ss.MEASURES):
            row = dict(stage=stage, host=policy[0], configuration=policy[1], reference_host=reference[0],
                       reference=reference[1], measure=measure, value=block["point"][0, keys.index(policy), k],
                       reference_value=block["point"][0, keys.index(reference), k],
                       gain=float(gain(block, keys, policy, reference, measure)[0]),
                       seeds_better=int((gain(block, keys, policy, reference, measure, "seed") > 0).sum()))
            for kind in KINDS:
                row.update(interval(gain(block, keys, policy, reference, measure, kind), kind))
            rows.append(row)
    return rows


def classical_table(blocks, keys):
    """Each model's Original against X Learner Original and DA Learner Original."""
    rows = []
    for classical in CLASSICAL:
        for host in MODELS:
            if host != classical:
                rows += contrast_rows(blocks, keys, (host, "Original"), (classical, "Original"))
    return named(pd.DataFrame(rows))


def alone_table(blocks, keys):
    """The two stored scores, used directly as rankings, against CausalPFN Original.

    Each is one ranking compared with one baseline fit, so the table has no count of seeds ahead.
    """
    rows = []
    for policy in ALONE:
        rows += contrast_rows(blocks, keys, policy, sb.REFERENCE)
    return pd.DataFrame(rows).drop(columns="seeds_better")


def detectable_table(blocks, measured, keys):
    """How large a gain each comparison could have detected, from the spread of its resampled gains.

    The standard error is the standard deviation of the joint customer-and-seed bootstrap gains. A one-sided test
    at level alpha with 80% power detects a true gain of (z(1 - alpha) + z(0.8)) standard errors. The stricter
    level is Holm's first step over the eight preregistered claims.
    """
    z = NormalDist().inv_cdf
    single, holm = z(0.95) + z(POWER), z(1 - 0.05 / CLAIMS) + z(POWER)
    comparisons = [("Original against CausalPFN Original", (host, "Original"), sb.REFERENCE)
                   for host in MODELS if host != sb.REFERENCE[0]]
    comparisons += [("C added to Original", (host, "C"), (host, "Original")) for host in MODELS]
    comparisons += [("C added to purchase history", (host, "AC"), (host, "A")) for host in MODELS]
    stages = {**blocks, "test, preregistered draws": measured}
    rows = []
    for stage, block in stages.items():
        for claim, policy, reference in comparisons:
            for k, measure in enumerate(ss.MEASURES):
                draws = gain(block, keys, policy, reference, measure, "joint")
                se = float(draws.std(ddof=1))
                baseline = float(block["point"][0, keys.index(sb.REFERENCE), k])
                rows.append(dict(stage=stage, comparison=claim, host=policy[0], configuration=policy[1],
                                 reference_host=reference[0], reference=reference[1], measure=measure,
                                 baseline_value=baseline, gain=float(gain(block, keys, policy, reference, measure)[0]),
                                 standard_error=se, detectable_gain=single * se,
                                 detectable_share_of_baseline=single * se / baseline,
                                 detectable_gain_holm=holm * se,
                                 detectable_holm_share_of_baseline=holm * se / baseline))
    return named(pd.DataFrame(rows))


def publish(run, report):
    """Copy the saved tables to the report folder."""
    dest = run / "scoring"
    record = json.loads((dest / "complete.json").read_bytes())
    for name, digest in record["files"].items():
        if sb.sha(dest / name) != digest:
            raise ValueError(f"{name} changed after the added models were scored")
    for name, published in PUBLISHED.items():
        shutil.copyfile(dest / name, report / published)
    manifest = dict(record, reported=list(REPORTED),
                    published={published: sb.sha(report / published) for published in PUBLISHED.values()})
    (report / "stable-added-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                                                       newline="\n")
    print(f"Published {len(PUBLISHED)} tables to {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN, help="Where the scores are written")
    parser.add_argument("--tabpfn-run", type=Path, default=RUNS["TabPFN"])
    parser.add_argument("--tabpfn-test-run", type=Path,
                        help="TabPFN's test fits, when they are not in --tabpfn-run")
    parser.add_argument("--classical-run", type=Path, default=RUNS["XLearner"])
    parser.add_argument("--stable-run", type=Path, default=ss.RUN)
    parser.add_argument("--kanite-run", type=Path, default=KANITE_RUN)
    parser.add_argument("--inputs", type=Path, default=ss.INPUTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--publish-only", action="store_true", help="Republish the tables already scored")
    args = parser.parse_args()
    set_num_threads(args.threads)
    run, stable_run, kanite_run = args.run.resolve(), args.stable_run.resolve(), args.kanite_run.resolve()
    inputs = args.inputs.resolve()
    if args.publish_only:
        publish(run, args.report.resolve())
        return
    runs = {"TabPFN": args.tabpfn_run.resolve(), **dict.fromkeys(CLASSICAL, args.classical_run.resolve())}
    # TabPFN's test fits may sit in a run of their own, for a card whose memory cannot hold all the test stage's
    # training customers with purchase history. The reported fits are one run.
    test_runs = {**runs, "TabPFN": (args.tabpfn_test_run or args.tabpfn_run).resolve()}
    seeds = {host: seeds_of(runs, host) for host in HOSTS}
    for host in HOSTS:
        if seeds_of(test_runs, host) != seeds[host]:
            raise ValueError(f"{LABELS[host]}'s test fits use other seeds than its fold fits")
    for host, fitted in seeds.items():
        if len(fitted) == 1:  # A single fit fills every seed slot, as CausalPFN's does.
            ss.SINGLE_SEED = {**ss.SINGLE_SEED, host: fitted[0]}
        elif tuple(fitted) != ss.SEEDS:
            raise ValueError(f"{LABELS[host]} was fitted with other seeds than the study's")
    fits = fit_records(runs, test_runs)
    keys, oof, oof_tables, checked_oof = out_of_fold(runs, stable_run, kanite_run, inputs)
    print(f"Reproduced {checked_oof} published out-of-fold CausalPFN scores", flush=True)
    test_keys, test, measured, test_tables, test_customers, checked_test = test_stage(test_runs, stable_run,
                                                                                    kanite_run, seeds)
    if test_keys != keys:
        raise ValueError("The two stages hold different policies")
    print(f"Reproduced {checked_test} published test results", flush=True)
    oof_customers = len(ss.read_roster(inputs)[0])
    total = oof_customers + test_customers
    weights = (oof_customers / total, test_customers / total)
    pooled = {name: weights[0] * oof[name] + weights[1] * test[name] for name in oof}
    blocks = dict(zip(STAGES, (oof, test, pooled), strict=True))
    tables = {**oof_tables, **test_tables, "fits.csv": fits, "pooled.csv": pooled_table(keys, oof, test, pooled),
              "versus_classical.csv": classical_table(blocks, keys), "score_alone.csv": alone_table(blocks, keys),
              "detectable_gain.csv": detectable_table(blocks, measured, keys)}
    dest = run / "scoring"
    dest.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(dest / name, index=False, lineterminator="\n")
    record = dict(
        reps=REPS, out_of_fold_customers=oof_customers, test_customers=test_customers,
        reproduced_out_of_fold=checked_oof, reproduced_test=checked_test,
        seeds={LABELS[host]: fitted for host, fitted in seeds.items()},
        designs={LABELS[host]: sb.sha(runs[host] / f"design-{host.lower()}.json") for host in HOSTS},
        test_designs={LABELS[host]: sb.sha(test_runs[host] / f"design-{host.lower()}.json") for host in HOSTS},
        tabpfn_context=dict(out_of_fold=context_of(runs["TabPFN"]), test=context_of(test_runs["TabPFN"])),
        stable_oof_scores_sha256=sb.sha(stable_run / "scoring/configuration_scores.csv"),
        stable_test_scores_sha256=sb.sha(stable_run / "confirm/results/test_scores.csv"),
        note="The three models joined after the test results were known. Not preregistered or adjusted.",
        files={name: sb.sha(dest / name) for name in tables})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    shown = tables["pooled.csv"]
    shown = shown[shown.configuration.eq("Original")]
    print(shown[["host", "measure", "gain", "joint_low", "joint_high", "out_of_fold_gain", "test_gain"]].round(3)
          .to_string(index=False), flush=True)
    print(f"Wrote {len(tables)} tables to {dest}. Publish with --publish-only", flush=True)


if __name__ == "__main__":
    main()
