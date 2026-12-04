"""CUPED check on the stable X5 study: the same gains on a purchase outcome with its predictable part removed.

Whether a customer buys is partly predictable from what was known before the SMS. Because the SMS was sent at
random, that predictable part is the same on average for customers who received it and customers who did not.
Removing it leaves the expected value of every gain unchanged and takes noise out of it. This is CUPED (Deng, Xu,
Kohavi and Walker, 2013) with a model's prediction as the covariate.

* **Covariate.** A gradient-boosted classifier predicts purchase from the six loyalty fields and the 16
  purchase-history features of block A, ignoring who received the SMS. No customer is predicted by a model that
  saw their outcome: each fold is predicted by a model fitted on the other four folds, and the test customers by a
  model fitted on the 131,835 out-of-fold customers.
* **Adjustment.** Inside each fold and inside the test customers, the adjusted outcome is
  ``outcome - theta * (prediction - mean prediction)``, where theta is the slope of the outcome on the prediction
  within treatment arm. The predictions and theta are held fixed in every bootstrap draw.
* **Scoring.** Every policy is scored twice with the draws of ``stable_added.py``: once on the purchase outcome and
  once on the adjusted outcome. The first pass must reproduce the published pooled gains and intervals, and the
  script stops if any value differs.
* **Comparisons.** Each policy against CausalPFN Original, each added feature against the model's own Original,
  and the Qwen3 8B score added on top of purchase history (AC against A). The last two include the comparisons of
  the study's preregistered claims.

No ranking and no model changes. The check was added after every result was known, so nothing here is
preregistered and no interval is adjusted for the number of comparisons.

    python experiments/retailhero_abcd/stable_cuped.py
    python experiments/retailhero_abcd/stable_cuped.py --publish-only
"""

import argparse
import json
import shutil
from pathlib import Path

import corrected_hosts as primary
import numpy as np
import pandas as pd
import stable_added as added
import stable_baseline as sb
import stable_confirm as confirm_stage
import stable_scores as ss
from numba import set_num_threads
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from stable_learners import HOSTS, LABELS, RUNS
from stable_reported import REPORTED, grid

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_stable_cuped"
REPORT = ROOT / "reports/x5-comparison"
COVARIATE_CONFIG = "A"  # The six loyalty fields and the purchase-history features.
COVARIATE_SEED = 60290
REPS = added.REPS
KINDS = added.KINDS
STAGES = added.STAGES
SCORE_ALONE = added.ALONE[1]  # The Qwen3 8B score used as a ranking.
PUBLISHED = {"versus_causalpfn.csv": "stable-cuped-versus-causalpfn.csv",
             "covariate.csv": "stable-cuped-covariate.csv"}
# The published pooled tables the first pass must reproduce, and the hosts each one holds.
CHECKS = {"stable-pooled-versus-causalpfn.csv": added.STUDY_HOSTS,
          "stable-kanite-pooled-versus-causalpfn.csv": (added.KANITE,),
          "stable-added-pooled-versus-causalpfn.csv": HOSTS}


def predict(bank, data):
    """Purchase probability of the scored customers from a model fitted on the other customers' outcomes."""
    features = np.concatenate([bank["train"], bank["validation"]])
    outcome = np.concatenate([data["train"]["y"], data["validation"]["y"]])
    model = HistGradientBoostingClassifier(random_state=COVARIATE_SEED).fit(features, outcome)
    return model.predict_proba(bank["test"])[:, 1]


def adjust(outcome, prediction, treatment):
    """Remove from the outcome what the prediction explains. Returns the adjusted outcome and a record."""
    x, y = prediction.astype(np.float64), outcome.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite purchase prediction")
    xc, yc = x.copy(), y.copy()
    for arm in (0, 1):  # Centre inside each arm, so the SMS effect itself is not part of the slope.
        rows = treatment == arm
        xc[rows] -= x[rows].mean()
        yc[rows] -= y[rows].mean()
    theta = float(xc @ yc / (xc @ xc))
    removed = 1 - float(((yc - theta * xc) ** 2).sum() / (yc ** 2).sum())
    sms, none = x[treatment == 1], x[treatment == 0]
    # The prediction uses nothing recorded after the SMS, so its gap between the arms should be chance alone.
    gap, gap_se = float(sms.mean() - none.mean()), float(np.sqrt(sms.var(ddof=1) / len(sms)
                                                                  + none.var(ddof=1) / len(none)))
    record = dict(customers=len(y), purchase_rate=float(y.mean()), auc=float(roc_auc_score(outcome, x)),
                  theta=theta, variance_removed=removed, prediction_gap_between_arms=gap,
                  prediction_gap_standard_error=gap_se)
    return y - theta * (x - x.mean()), record


def fold_outcomes(inputs):
    """The out-of-fold customers' adjusted outcome, each fold predicted from the other four."""
    ids, assignments, t, y = ss.read_roster(inputs)
    order = np.argsort(ids)
    adjusted, records = np.full(len(ids), np.nan), []
    for fold in ss.FOLDS:
        paths = primary.input_paths(inputs, fold, COVARIATE_CONFIG)
        data, bank = primary.load_inputs(paths, fold, COVARIATE_CONFIG)
        rows = order[np.searchsorted(ids[order], data["test"]["id"])]
        np.testing.assert_array_equal(ids[rows], data["test"]["id"])
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(assignments == fold))
        adjusted[rows], record = adjust(y[rows], predict(bank, data), t[rows])
        records.append(dict(group=f"fold {fold + 1}", **record))
        print(f"Predicted fold {fold + 1}/5: {record['variance_removed']:.1%} of the variance removed", flush=True)
    return adjusted, y.astype(np.float64), records


def test_outcome(confirm, ids, t, y):
    """The test customers' adjusted outcome, predicted by a model fitted on the out-of-fold customers."""
    data, bank, _ = confirm_stage.load_confirm(confirm / "inputs", COVARIATE_CONFIG)
    np.testing.assert_array_equal(data["test"]["id"], ids)
    adjusted, record = adjust(y, predict(bank, data), t)
    print(f"Predicted the test customers: {record['variance_removed']:.1%} of the variance removed", flush=True)
    return adjusted, dict(group="test", **record)


def fold_block(runs, stable_run, kanite_run, inputs, outcome):
    """Every policy's out-of-fold values on one outcome, with the draws of ``stable_added.out_of_fold``."""
    ids, assignments, t, _ = ss.read_roster(inputs)
    saved = ss.read_roster
    ss.read_roster = lambda _: (ids, assignments, t, outcome)
    try:
        with grid(ss, REPORTED):
            cubes = [ss.score_folds(stable_run, inputs, REPS, hosts=added.STUDY_HOSTS)[0],
                     ss.score_folds(kanite_run, inputs, REPS, hosts=(added.KANITE,))[0]]
            cubes += [ss.score_folds(runs[host], inputs, REPS, hosts=(host,))[0] for host in HOSTS]
        cubes.append(added.alone_folds(inputs, REPS))
    finally:
        ss.read_roster = saved
    return {name: np.concatenate([cube[name] for cube in cubes], axis=1) for name in cubes[0]}


def test_block(ranks, ids, t, outcome):
    """Every policy's test values on one outcome, with the seed draws of the out-of-fold stage."""
    n, k = len(ids), ranks.shape[1]
    idrank = np.argsort(np.argsort(ids, kind="stable"), kind="stable").astype(np.int64)
    cutoffs = np.array([round(g * n / ss.GRID) for g in range(1, ss.GRID + 1)], dtype=np.int64)
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)
    rng = np.random.default_rng(ss.SEED_DRAW_SEED)
    shared = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(REPS)]).astype(np.int64)
    counts = ss.draw_counts(t, sb.CUSTOMER_SEED, REPS)
    draws = {"point": (np.ones((1, k), np.int64), np.ones((1, n), np.uint8)),
             "seed": (np.eye(k, dtype=np.int64), np.ones((k, n), np.uint8)),
             "joint": (shared, counts), "customer": (np.ones((REPS, k), np.int64), counts)}
    return {name: ss.values_for(name, ranks, sc, w, idrank, t, outcome, cutoffs, reach_rows)
            for name, (sc, w) in draws.items()}


def stages(oof, test, weights):
    pooled = {name: weights[0] * oof[name] + weights[1] * test[name] for name in oof}
    return dict(zip(STAGES, (oof, test, pooled), strict=True))


def contrast(block, keys, policy, measure, reference=sb.REFERENCE):
    """One policy's gain over another with both bootstrap intervals and its standard error."""
    draws = {name: added.gain(block, keys, policy, reference, measure, name) for name in ("point", *KINDS)}
    row = dict(gain=float(draws["point"][0]), standard_error=float(draws["joint"].std(ddof=1)))
    for kind in KINDS:
        row[f"{kind}_low"], row[f"{kind}_high"] = (float(v) for v in np.quantile(draws[kind], [0.025, 0.975]))
    return row


def reproduce(plain, keys, report):
    """The purchase-outcome pass must give the published pooled gains and intervals."""
    checked = 0
    columns = ["gain", "joint_low", "joint_high", "customer_low", "customer_high"]
    for name, hosts in CHECKS.items():
        published = pd.read_csv(report / name)
        published = published[published.configuration.isin(REPORTED)]
        labels = {LABELS.get(host, host): host for host in hosts}
        if set(published.host) != set(labels):
            raise ValueError(f"Unexpected hosts in {name}")
        for row in published.itertuples():
            policy = (labels[row.host], row.configuration)
            ours = contrast(plain["pooled"], keys, policy, row.measure)
            stage_gains = [contrast(plain[stage], keys, policy, row.measure)["gain"] for stage in STAGES[:2]]
            np.testing.assert_allclose([*(ours[c] for c in columns), *stage_gains],
                                       [*(getattr(row, c) for c in columns), row.out_of_fold_gain, row.test_gain],
                                       rtol=0, atol=1e-9, err_msg=f"{name} {row.host} {row.configuration}")
            checked += 1
    alone = pd.read_csv(report / "stable-score-alone.csv")
    alone = alone[alone.host.eq(SCORE_ALONE[0]) & alone.configuration.eq(SCORE_ALONE[1])]
    for row in alone.itertuples():
        ours = contrast(plain[row.stage], keys, SCORE_ALONE, row.measure)
        np.testing.assert_allclose([ours[c] for c in columns], [getattr(row, c) for c in columns], rtol=0,
                                   atol=1e-9, err_msg=f"Score C alone {row.stage} {row.measure}")
        checked += 1
    return checked


def pairs(keys):
    """The comparisons: with the baseline, with the model's own Original, and of AC with A."""
    skipped = (sb.REFERENCE, added.ALONE[0])  # The baseline itself, and a score of an unreported block.
    versus = [(policy, sb.REFERENCE) for policy in keys if policy not in skipped]
    for host in added.MODELS:
        if host != sb.REFERENCE[0]:  # CausalPFN's additions against its own Original are already listed.
            versus += [((host, config), (host, "Original")) for config in REPORTED if config != "Original"]
        versus.append(((host, "AC"), (host, "A")))
    return versus


def comparison(plain, adjusted, keys):
    """Each comparison's gain in every stage, on the purchase outcome and after CUPED."""
    rows = []
    for stage in STAGES:
        for policy, reference in pairs(keys):
            for measure in ss.MEASURES:
                before = contrast(plain[stage], keys, policy, measure, reference)
                after = contrast(adjusted[stage], keys, policy, measure, reference)
                row = dict(stage=stage, host=policy[0], configuration=policy[1], reference_host=reference[0],
                           reference=reference[1], measure=measure, **before,
                           **{f"cuped_{name}": value for name, value in after.items()})
                row["variance_ratio"] = (after["standard_error"] / before["standard_error"]) ** 2
                for kind in KINDS:
                    width = before[f"{kind}_high"] - before[f"{kind}_low"]
                    row[f"{kind}_interval_ratio"] = (after[f"{kind}_high"] - after[f"{kind}_low"]) / width
                rows.append(row)
    return added.named(pd.DataFrame(rows))


def publish(run, report):
    """Copy the saved tables to the report folder."""
    dest = run / "scoring"
    record = json.loads((dest / "complete.json").read_bytes())
    for name, digest in record["files"].items():
        if sb.sha(dest / name) != digest:
            raise ValueError(f"{name} changed after the CUPED check was scored")
    for name, published in PUBLISHED.items():
        shutil.copyfile(dest / name, report / published)
    manifest = dict(record, published={name: sb.sha(report / name) for name in PUBLISHED.values()})
    manifest["files"] = {PUBLISHED[name]: digest for name, digest in record["files"].items()}
    (report / "stable-cuped-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                                                       newline="\n")
    print(f"Published {len(PUBLISHED)} tables to {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--tabpfn-run", type=Path, default=RUNS["TabPFN"])
    parser.add_argument("--tabpfn-test-run", type=Path, help="TabPFN's test fits, when they are not in --tabpfn-run")
    parser.add_argument("--classical-run", type=Path, default=RUNS["XLearner"])
    parser.add_argument("--stable-run", type=Path, default=ss.RUN)
    parser.add_argument("--kanite-run", type=Path, default=added.KANITE_RUN)
    parser.add_argument("--inputs", type=Path, default=ss.INPUTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--publish-only", action="store_true", help="Republish the tables already scored")
    args = parser.parse_args()
    set_num_threads(args.threads)
    run, report = args.run.resolve(), args.report.resolve()
    if args.publish_only:
        publish(run, report)
        return
    stable_run, kanite_run, inputs = args.stable_run.resolve(), args.kanite_run.resolve(), args.inputs.resolve()
    runs = {"TabPFN": args.tabpfn_run.resolve(), **dict.fromkeys(added.CLASSICAL, args.classical_run.resolve())}
    test_runs = {**runs, "TabPFN": (args.tabpfn_test_run or args.tabpfn_run).resolve()}
    seeds = {host: added.seeds_of(runs, host) for host in HOSTS}
    for host in HOSTS:
        if tuple(seeds[host]) != ss.SEEDS or added.seeds_of(test_runs, host) != seeds[host]:
            raise ValueError(f"{LABELS[host]} was not fitted with the study's ten seeds in both stages")

    keys, ranks, ids, t, y = added.test_ranks(test_runs, stable_run, kanite_run, seeds)
    if keys != [*((host, config) for host in added.MODELS for config in REPORTED), *added.ALONE]:
        raise ValueError("Unexpected policy order in the test rankings")
    fold_adjusted, fold_plain, records = fold_outcomes(inputs)
    test_adjusted, record = test_outcome(stable_run / "confirm", ids, t, y)
    covariate = pd.DataFrame([*records, record])
    total = len(fold_plain) + len(ids)
    weights = (len(fold_plain) / total, len(ids) / total)

    plain = stages(fold_block(runs, stable_run, kanite_run, inputs, fold_plain),
                   test_block(ranks, ids, t, y.astype(np.float64)), weights)
    checked = reproduce(plain, keys, report)
    print(f"Reproduced {checked} published gains and their intervals", flush=True)
    adjusted = stages(fold_block(runs, stable_run, kanite_run, inputs, fold_adjusted),
                      test_block(ranks, ids, t, test_adjusted), weights)
    tables = {"versus_causalpfn.csv": comparison(plain, adjusted, keys), "covariate.csv": covariate}
    dest = run / "scoring"
    dest.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(dest / name, index=False, lineterminator="\n")
    record = dict(
        reps=REPS, out_of_fold_customers=len(fold_plain), test_customers=len(ids), reproduced=checked,
        covariate=dict(model="HistGradientBoostingClassifier with default settings", seed=COVARIATE_SEED,
                       features="the six Original fields and the 16 features of block A",
                       fitted_on="the other four folds for each fold; the out-of-fold customers for test"),
        stable_test_scores_sha256=sb.sha(stable_run / "confirm/results/test_scores.csv"),
        reproduced_tables={name: sb.sha(report / name) for name in (*CHECKS, "stable-score-alone.csv")},
        note="Added after every result was known. Not preregistered or adjusted. No ranking changes.",
        files={name: sb.sha(dest / name) for name in tables})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    shown = tables["versus_causalpfn.csv"]
    shown = shown[shown.stage.eq("pooled") & shown.measure.eq("qini") & shown.reference_host.eq(sb.REFERENCE[0])
                  & shown.reference.eq(sb.REFERENCE[1])]
    print(covariate.round(4).to_string(index=False), flush=True)
    print(shown[["host", "configuration", "gain", "joint_low", "joint_high", "cuped_gain", "cuped_joint_low",
                 "cuped_joint_high", "joint_interval_ratio"]].round(3).to_string(index=False), flush=True)
    print(f"Wrote {len(tables)} tables to {dest}. Publish with --publish-only", flush=True)


if __name__ == "__main__":
    main()
