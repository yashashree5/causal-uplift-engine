"""Score the stable-design KANITE fits against CausalPFN Original: out of fold, on test and on all customers.

``stable_kanite.py`` fits KANITE with the stable study's folds, seeds, configurations and checkpoint rule. This
script scores those fits exactly as the stable study scored PTONet and CHAUN:

* **Out of fold.** The ten-seed rank ensemble inside each of the five folds, with the customer and seed draws of
  ``stable_scores.py``. Gains over KANITE's own Original decide which configuration KANITE would select, and gains
  over CausalPFN Original compare it with the baseline.
* **Test.** The same ensemble on the 40,008 test customers with the draws of ``stable_confirm.py``, plus the views
  of ``stable_baseline.py``: every reach, the share of resamples ahead, each seed and the swapped customers.
* **Pooled.** All 171,843 customers, combined as in ``stable_pooled.py``.

KANITE joined after the other models' test results were known, so nothing here is preregistered and no interval is
adjusted for the number of comparisons. Before scoring KANITE, each stage reproduces published contrasts of the
stable study from the same draws and stops if any value differs.

    python experiments/retailhero_abcd/stable_kanite_scores.py

Only the reported configurations are published. ``stable_reported.py`` names them and recalculates KANITE's
out-of-fold selection over them. After it has run, ``--publish-only`` republishes the saved tables.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import stable_baseline as sb
import stable_scores as ss
from chaun_config import CORE
from numba import set_num_threads
from stable_reported import POOLED_TESTS, REPORTED, copy_reported, reported_table

HOST = "KANITE"
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_stable_kanite"
REPORT = ROOT / "reports/x5-comparison"
REPS = 5000
KINDS = ("joint", "customer")
CHECKED = (("PTONet", "Original"), ("CHAUN", "Original"))  # Published test contrasts replayed beside KANITE.
PUBLISHED = {
    "oof_scores.csv": "stable-kanite-oof-scores.csv",
    "oof_versus_causalpfn.csv": "stable-kanite-oof-versus-causalpfn.csv",
    "oof_seed_scores.csv": "stable-kanite-oof-seed-scores.csv",
    "oof_fold_versus_causalpfn.csv": "stable-kanite-oof-fold-versus-causalpfn.csv",
    "test_scores.csv": "stable-kanite-test-scores.csv",
    "reach.csv": "stable-kanite-test-reach-versus-causalpfn.csv",
    "share_ahead.csv": "stable-kanite-test-share-ahead.csv",
    "seeds.csv": "stable-kanite-test-seed-versus-causalpfn.csv",
    "swaps.csv": "stable-kanite-test-swaps-versus-causalpfn.csv",
    "pooled.csv": "stable-kanite-pooled-versus-causalpfn.csv",
    "fits.csv": "stable-kanite-fits.csv",
}
# The simultaneous bounds of these two tables are recalculated over the reported additions.
RECALCULATED = {"oof_scores.csv": "kanite_oof_scores.csv",
                "oof_versus_causalpfn.csv": "kanite_oof_versus_causalpfn.csv"}


def fit_records(run):
    """One row per KANITE fit: the checkpoint the loss rule kept and the time it took."""
    rows = []
    places = [("oof", fold, run / "folds" / str(fold) / "models") for fold in ss.FOLDS]
    places.append(("confirm", None, run / "confirm/models"))
    for stage, fold, folder in places:
        for path in sorted(folder.glob("*/complete.json")):
            _, seed, config = path.parent.name.split("_", 2)
            record = json.loads(path.read_bytes())
            rows.append(dict(stage=stage, fold=fold, host=HOST, seed=int(seed), configuration=config,
                             best_epoch=record["best_epoch"], epochs_run=record["epochs_run"],
                             best_tune_loss=record["best_tune_loss"], seconds=record["runtime_seconds"], device="CPU"))
    table = pd.DataFrame(rows)
    counts = table.groupby("stage").size().to_dict()
    expected = {"oof": len(ss.FOLDS) * len(CORE) * len(ss.SEEDS), "confirm": len(CORE) * len(ss.SEEDS)}
    if counts != expected:
        raise ValueError(f"Expected {expected} KANITE fits, found {counts}")
    return table


def out_of_fold(run, stable_run, inputs):
    """KANITE's out-of-fold cubes beside CausalPFN's, after CausalPFN's reproduce the published scores."""
    kanite, _, kanite_folds = ss.score_folds(run, inputs, REPS, hosts=(HOST,))
    baseline, _, baseline_folds = ss.score_folds(stable_run, inputs, REPS, hosts=(sb.REFERENCE[0],))
    original = CORE.index("Original")
    published = pd.read_csv(stable_run / "scoring/configuration_scores.csv")
    published = published[published.host.eq(sb.REFERENCE[0])]
    for row in published.itertuples():
        p, k = CORE.index(row.configuration), ss.MEASURES.index(row.measure)
        boot = baseline[row.bootstrap][:, p, k] - baseline[row.bootstrap][:, original, k]
        ours = [baseline["point"][0, p, k], baseline["point"][0, p, k] - baseline["point"][0, original, k],
                *np.quantile(boot, [0.025, 0.975])]
        np.testing.assert_allclose(ours, [row.value, row.gain, row.pointwise_low, row.pointwise_high], rtol=0,
                                   atol=1e-9, err_msg=f"Out of fold CausalPFN {row.configuration} {row.measure}")
    both = {name: np.concatenate([kanite[name], baseline[name]], axis=1) for name in kanite}
    hosts = (HOST, sb.REFERENCE[0])
    scores = pd.concat([ss.selection_tables(kanite["point"][0], kanite[kind], kind, (HOST,)) for kind in KINDS],
                       ignore_index=True)
    versus = pd.concat([ss.cross_host_table(both["point"][0], both[kind], kind, hosts) for kind in KINDS],
                       ignore_index=True)
    seeds = pd.DataFrame([dict(seed=s + 1, host=HOST, configuration=config,
                               **{m: kanite["seed"][s, p, k] for k, m in enumerate(ss.MEASURES)})
                          for s in range(len(ss.SEEDS)) for p, config in enumerate(CORE)])
    ours = kanite_folds[kanite_folds.kind.eq("point")].melt(
        id_vars=["host", "configuration", "fold", "customers"], value_vars=list(ss.MEASURES), var_name="measure")
    reference = baseline_folds[baseline_folds.kind.eq("point") & baseline_folds.configuration.eq("Original")].melt(
        id_vars=["fold"], value_vars=list(ss.MEASURES), var_name="measure", value_name="baseline_value")
    by_fold = ours.merge(reference, on=["fold", "measure"], validate="many_to_one")
    by_fold["gain"] = by_fold.value - by_fold.baseline_value
    block = {name: np.concatenate([kanite[name], baseline[name][:, [original]]], axis=1) for name in kanite}
    tables = {"oof_scores.csv": scores, "oof_versus_causalpfn.csv": versus, "oof_seed_scores.csv": seeds,
              "oof_fold_versus_causalpfn.csv": by_fold.sort_values(["configuration", "measure", "fold"],
                                                                   kind="stable")}
    return block, tables, len(published)


def kanite_test_ranks(run, ids):
    """Rank the test customers with every KANITE fit of the confirmation stage."""
    ranks = []
    for config in CORE:
        rows = []
        for seed in ss.SEEDS:
            folder = run / "confirm/models" / f"{HOST.lower()}_{seed}_{config}"
            record = json.loads((folder / "complete.json").read_bytes())
            if sb.sha(folder / "predictions.npz") != record["files"]["predictions.npz"]:
                raise ValueError(f"Changed predictions in {folder}")
            with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["id_test"], ids)
                rows.append(ss.seed_ranks(z["test"], ids))
        ranks.append(np.stack(rows))
    return np.stack(ranks).astype(np.int32)


def test_stage(run, stable_run):
    """KANITE on the test customers, after two published contrasts reproduce from the same draws."""
    confirm = stable_run / "confirm"
    stable_keys, stable_ranks, ids, t, y = sb.load(confirm)
    others = [sb.REFERENCE, *CHECKED]
    keys = [(HOST, config) for config in CORE] + others
    ranks = np.concatenate([kanite_test_ranks(run, ids), stable_ranks[[stable_keys.index(k) for k in others]]])
    values, counts, cutoffs, orders = sb.cubes(ranks, ids, t, y, REPS)
    base = keys.index(sb.REFERENCE)
    published = pd.read_csv(confirm / "results/test_scores.csv")
    published = published[published.reference_host.eq(sb.REFERENCE[0]) & published.reference.eq(sb.REFERENCE[1])]
    checked = 0
    for row in published.itertuples():
        if (row.host, row.configuration) not in others:
            continue
        p, m = keys.index((row.host, row.configuration)), sb.PUBLISHED[row.measure]
        ours = [values["point"][0, p, m], values["point"][0, p, m] - values["point"][0, base, m]]
        theirs = [row.value, row.gain]
        for kind in KINDS:
            boot = values[kind][:, p, m] - values[kind][:, base, m]
            ours += list(np.quantile(boot, [0.025, 0.975]))
            theirs += [getattr(row, f"{kind}_low"), getattr(row, f"{kind}_high")]
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-9, err_msg=f"Test {row.host} {row.configuration}")
        checked += 1

    def compare(config, reference, measure):
        p, ref, m = keys.index((HOST, config)), keys.index(reference), sb.PUBLISHED[measure]
        gain = values["point"][0, p, m] - values["point"][0, ref, m]
        row = dict(host=HOST, configuration=config, reference_host=reference[0], reference=reference[1],
                   measure=measure, value=values["point"][0, p, m], reference_value=values["point"][0, ref, m],
                   gain=gain, seeds_better=int((values["seed"][:, p, m] > values["seed"][:, ref, m]).sum()))
        for kind in KINDS:
            boot = values[kind][:, p, m] - values[kind][:, ref, m]
            p_value, lower = (np.nan, 0.0) if p == ref else sb.one_sided(gain, boot)
            row.update({f"{kind}_p": p_value, f"{kind}_lower95": lower, f"{kind}_low": np.quantile(boot, 0.025),
                        f"{kind}_high": np.quantile(boot, 0.975)})
        return row

    scores = pd.DataFrame([compare(config, reference, measure) for reference in ((HOST, "Original"), sb.REFERENCE)
                           for config in CORE for measure in ss.MEASURES])
    sb.SEEDED = (*sb.SEEDED, HOST)  # KANITE is fitted with ten seeds, like PTONet and CHAUN.
    reach = sb.reach_table(keys, values, cutoffs)
    tables = {"test_scores.csv": scores, "reach.csv": reach[reach.host.isin([HOST, sb.REFERENCE[0]])],
              "share_ahead.csv": sb.share_table(keys, values), "seeds.csv": sb.seed_table(keys, values),
              "swaps.csv": sb.swap_table(keys, orders, counts, cutoffs, t, y)}
    for name in ("share_ahead.csv", "seeds.csv", "swaps.csv"):
        tables[name] = tables[name][tables[name].host.eq(HOST)]

    # The same customers again with the out-of-fold stage's seed draws, for pooling with the folds.
    kept = [keys.index((HOST, config)) for config in CORE] + [base]
    n, k = len(ids), ranks.shape[1]
    idrank = np.argsort(np.argsort(ids, kind="stable"), kind="stable").astype(np.int64)
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)
    rng = np.random.default_rng(ss.SEED_DRAW_SEED)
    shared = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(REPS)]).astype(np.int64)
    runs = {"point": (np.ones((1, k), np.int64), np.ones((1, n), np.uint8)),
            "seed": (np.eye(k, dtype=np.int64), np.ones((k, n), np.uint8)),
            "joint": (shared, counts), "customer": (np.ones((REPS, k), np.int64), counts)}
    block = {name: ss.values_for(name, ranks[kept], sc, w, idrank, t, y, cutoffs, reach_rows)
             for name, (sc, w) in runs.items()}
    return block, tables, n, checked


def pooled_table(oof, test, weights):
    """Every KANITE configuration against CausalPFN Original on all customers, with each stage's own gain."""
    base = len(CORE)
    pooled = {name: weights[0] * oof[name] + weights[1] * test[name] for name in oof}
    rows = []
    for p, config in enumerate(CORE):
        for k, measure in enumerate(ss.MEASURES):
            def gain(block, name="point", p=p, k=k):
                return block[name][:, p, k] - block[name][:, base, k]

            point = float(gain(pooled)[0])
            row = dict(host=HOST, configuration=config, measure=measure, value=pooled["point"][0, p, k],
                       baseline_value=pooled["point"][0, base, k], gain=point,
                       seeds_better=int((gain(pooled, "seed") > 0).sum()),
                       out_of_fold_gain=float(gain(oof)[0]), test_gain=float(gain(test)[0]))
            for kind in KINDS:
                boot = gain(pooled, kind)
                p_value, lower = sb.one_sided(point, boot)
                row.update({f"{kind}_p": p_value, f"{kind}_lower95": lower,
                            f"{kind}_low": np.quantile(boot, 0.025), f"{kind}_high": np.quantile(boot, 0.975),
                            f"{kind}_share_ahead": float((boot > 0).mean())})
            between = gain(test, "customer") - gain(oof, "customer")
            row.update(stage_difference=row["test_gain"] - row["out_of_fold_gain"],
                       stage_difference_low=np.quantile(between, 0.025),
                       stage_difference_high=np.quantile(between, 0.975))
            rows.append(row)
    return pd.DataFrame(rows)


def publish(run, stable_run, report):
    """Copy the saved tables to the report folder, limited to the reported configurations."""
    dest = run / "scoring"
    record = json.loads((dest / "complete.json").read_bytes())
    for name, digest in record["files"].items():
        if sb.sha(dest / name) != digest:
            raise ValueError(f"{name} changed after KANITE was scored")
    for name, published in PUBLISHED.items():
        if name in RECALCULATED:
            shutil.copyfile(reported_table(RECALCULATED[name], stable_run, run), report / published)
        else:
            copy_reported(dest / name, report / published, drop=POOLED_TESTS if name == "pooled.csv" else ())
    manifest = dict(record, reported=list(REPORTED),
                    published={published: sb.sha(report / published) for published in PUBLISHED.values()})
    (report / "stable-kanite-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                        encoding="utf-8", newline="\n")
    print(f"Published {len(PUBLISHED)} KANITE tables to {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--stable-run", type=Path, default=ss.RUN)
    parser.add_argument("--inputs", type=Path, default=ss.INPUTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--publish-only", action="store_true", help="Republish the tables already scored")
    args = parser.parse_args()
    set_num_threads(args.threads)
    run, stable_run, inputs = args.run.resolve(), args.stable_run.resolve(), args.inputs.resolve()
    if args.publish_only:
        publish(run, stable_run, args.report.resolve())
        return
    fits = fit_records(run)
    oof, oof_tables, checked_oof = out_of_fold(run, stable_run, inputs)
    print(f"Reproduced {checked_oof} published out-of-fold CausalPFN scores", flush=True)
    test, test_tables, test_customers, checked_test = test_stage(run, stable_run)
    print(f"Reproduced {checked_test} published test contrasts", flush=True)
    oof_customers = len(ss.read_roster(inputs)[0])
    total = oof_customers + test_customers
    tables = {**oof_tables, **test_tables, "fits.csv": fits,
              "pooled.csv": pooled_table(oof, test, (oof_customers / total, test_customers / total))}
    dest = run / "scoring"
    dest.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(dest / name, index=False, lineterminator="\n")
    record = dict(
        reps=REPS, out_of_fold_customers=oof_customers, test_customers=test_customers,
        reproduced_out_of_fold=checked_oof, reproduced_test=checked_test,
        design_sha256=sb.sha(run / "design.json"),
        stable_oof_scores_sha256=sb.sha(stable_run / "scoring/configuration_scores.csv"),
        stable_test_scores_sha256=sb.sha(stable_run / "confirm/results/test_scores.csv"),
        note="KANITE joined after the other models' test results were known. Not preregistered or adjusted.",
        files={name: sb.sha(dest / name) for name in tables})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    selected = oof_tables["oof_scores.csv"]
    selected = selected[selected.selected & selected.bootstrap.eq("joint")]
    print(selected[["measure", "configuration", "value", "gain", "simultaneous_lower"]].to_string(index=False))
    shown = tables["pooled.csv"]
    shown = shown[shown.configuration.eq("Original")]
    print(shown[["measure", "gain", "joint_low", "joint_high", "out_of_fold_gain", "test_gain"]].round(3)
          .to_string(index=False), flush=True)
    print(f"Wrote {len(tables)} tables to {dest}. Run stable_reported.py, then --publish-only", flush=True)


if __name__ == "__main__":
    main()
