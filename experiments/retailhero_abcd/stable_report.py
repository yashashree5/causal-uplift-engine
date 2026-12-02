"""Publish the stable X5 study's tables under reports/x5-comparison/ so the notebooks run from the repository alone.

The stable study refits PTONet and CHAUN with one loss-based checkpoint rule, adds CausalPFN as a third host, ranks
customers with a ten-seed ensemble, and confirms preregistered claims on the 40,008 test customers. Its raw outputs
live in the ignored outputs/retailhero_stable_oof/ directory. This script copies the summary tables, adds the
per-fit checkpoint records and the earlier per-reach rule's seed scores for comparison, and writes a manifest with
the hash of every source file.

Only the reported configurations are published. ``stable_reported.py`` names them and recalculates the
out-of-fold selection over them, so run it first.

    python experiments/retailhero_abcd/stable_reported.py
    python experiments/retailhero_abcd/stable_report.py
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from stable_reported import FOLDER, POOLED_TESTS, REPORTED, copy_reported, keep, reported_table

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_stable_oof"
DEST = ROOT / "reports/x5-comparison"
RULES = {"stable": "Lowest tune loss", "previous": "Highest tune yield at one reach"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_records(run):
    """One row per fit: the checkpoint chosen by the loss rule and the time it took."""
    rows = []
    places = [("oof", fold, run / "folds" / str(fold) / "models") for fold in range(5)]
    places.append(("confirm", None, run / "confirm/models"))
    for stage, fold, folder in places:
        for record_path in sorted(folder.glob("*/complete.json")):
            host, seed, config = record_path.parent.name.split("_", 2)
            record = json.loads(record_path.read_bytes())
            host = {"ptonet": "PTONet", "chaun": "CHAUN", "causalpfn": "CausalPFN"}[host]
            seconds = record.get("runtime_seconds", record.get("fit_seconds", 0) + record.get("infer_seconds", 0))
            rows.append(dict(stage=stage, fold=fold, host=host, seed=int(seed), configuration=config,
                             best_epoch=record.get("best_epoch"), epochs_run=record.get("epochs_run"),
                             best_tune_loss=record.get("best_tune_loss"), seconds=seconds,
                             device="GPU inference" if host == "CausalPFN" else "CPU"))
    table = pd.DataFrame(rows)
    expected = {("oof", "PTONet"): 800, ("oof", "CHAUN"): 800, ("oof", "CausalPFN"): 80,
                ("confirm", "PTONet"): 160, ("confirm", "CHAUN"): 160, ("confirm", "CausalPFN"): 16}
    counts = table.groupby(["stage", "host"]).size().to_dict()
    if counts != expected:
        raise ValueError(f"Unexpected fit counts: {counts}")
    return table


def reach_diagnostics(run, design):
    """Tuning-split and held-out yield of every single-seed PTONet and CHAUN fit at its loss-rule checkpoint.

    The tuning yield is the fit's recorded top-k yield on its tuning split at the kept epoch. The held-out yield is
    the same fit's yield on its outer fold. Both are averaged over the five folds, weighted by customer count.
    """
    reaches, seeds = design["rule"]["diagnostic_reaches"], design["seeds"]
    hosts = {"ptonet": "PTONet", "chaun": "CHAUN"}
    rows = []
    for fold in design["folds"]:
        for record_path in sorted((run / "folds" / str(fold) / "models").glob("*/complete.json")):
            host, seed, config = record_path.parent.name.split("_", 2)
            if host not in hosts:
                continue
            record = json.loads(record_path.read_bytes())
            with np.load(record_path.with_name("predictions.npz")) as saved:
                customers = len(saved["id_validation"])
            at_checkpoint = record["tune_yield_trace"][record["best_epoch"] - 1]
            for reach, value in zip(reaches, at_checkpoint, strict=True):
                rows.append(dict(host=hosts[host], configuration=config, seed=seeds.index(int(seed)) + 1,
                                 fold=fold + 1, reach=reach, inner_customers=customers, inner_tune_yield=value))
    keys = ["host", "configuration", "seed", "fold", "reach"]
    inner = pd.DataFrame(rows)
    outer = pd.read_csv(run / "scoring/fold_scores.csv")
    outer = outer[outer.kind.eq("seed") & outer.host.isin(hosts.values())]
    outer = outer.melt(id_vars=["host", "configuration", "seed", "fold", "customers"],
                       value_vars=[f"yield_{round(100 * r)}" for r in reaches], var_name="reach",
                       value_name="oof_yield")
    outer["reach"] = outer.reach.str.removeprefix("yield_").astype(int) / 100
    both = inner.merge(outer.rename(columns={"customers": "outer_customers"}), on=keys, validate="one_to_one")
    expected = len(hosts) * len(design["configurations"]) * len(seeds) * len(design["folds"]) * len(reaches)
    if not len(inner) == len(outer) == len(both) == expected:
        raise ValueError(f"Expected {expected} fit-by-reach rows, found {len(inner)}, {len(outer)}, {len(both)}")
    both["inner_tune_yield"] *= both.inner_customers
    both["oof_yield"] *= both.outer_customers
    table = both.drop(columns="fold").groupby(["host", "configuration", "seed", "reach"]).sum()
    table["inner_tune_yield"] /= table.pop("inner_customers")
    table["oof_yield"] /= table.pop("outer_customers")
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Non-finite reach diagnostics")
    published = pd.read_csv(run / "scoring/seed_scores.csv").set_index(["host", "configuration", "seed"])
    for reach in reaches:
        ours = table.xs(reach, level="reach").oof_yield
        np.testing.assert_allclose(ours, published[f"yield_{round(100 * reach)}"].reindex(ours.index),
                                   rtol=0, atol=1e-9)
    return table.reset_index()


BASELINE_VIEWS = {"reach.csv": "stable-test-reach-versus-causalpfn.csv",
                  "share_ahead.csv": "stable-test-share-ahead.csv",
                  "seeds.csv": "stable-test-seed-versus-causalpfn.csv",
                  "swaps.csv": "stable-test-swaps-versus-causalpfn.csv",
                  "llm_alone.csv": "stable-test-llm-alone-scores.csv"}


def fold_versus_baseline(run):
    """Each seed ensemble against CausalPFN Original inside every out-of-fold customer fold."""
    measures = ["qini", "yield_10", "yield_30"]
    folds = pd.read_csv(run / "scoring/fold_scores.csv")
    folds = folds[folds.kind.eq("point")]
    long = folds.melt(id_vars=["host", "configuration", "fold", "customers"], value_vars=measures,
                      var_name="measure")
    reference = long[long.host.eq("CausalPFN") & long.configuration.eq("Original")]
    reference = reference.set_index(["fold", "measure"], verify_integrity=True).value.rename("baseline_value")
    table = long.join(reference, on=["fold", "measure"])
    table = table[~(table.host.eq("CausalPFN") & table.configuration.eq("Original"))].copy()
    table["gain"] = table.value - table.baseline_value
    if len(table) != 47 * 5 * len(measures) or not np.isfinite(table[["value", "baseline_value"]]).all().all():
        raise ValueError("Expected 47 policies in five folds on three measures")
    return table.sort_values(["host", "configuration", "measure", "fold"], kind="stable").reset_index(drop=True)


def baseline_views(run):
    """The descriptive test views written by stable_baseline.py, checked against the scores they extend."""
    views = run / "confirm/baseline_views"
    marker = views / "complete.json"
    if not marker.is_file():
        raise FileNotFoundError("Run stable_baseline.py first")
    record = json.loads(marker.read_bytes())
    if record["test_scores_sha256"] != sha(run / "confirm/results/test_scores.csv"):
        raise ValueError("The baseline views were computed from other test scores")
    for name, digest in record["files"].items():
        if sha(views / name) != digest:
            raise ValueError(f"{name} changed after it was computed")
    if set(record["files"]) != set(BASELINE_VIEWS):
        raise ValueError("Unexpected baseline view files")
    return views, marker


def pooled_comparison(run):
    """The post hoc pooled comparison written by stable_pooled.py, checked against the scores it combines."""
    pooled = run / "pooled"
    marker = pooled / "complete.json"
    if not marker.is_file():
        raise FileNotFoundError("Run stable_pooled.py first")
    record = json.loads(marker.read_bytes())
    table = pooled / "versus_causalpfn.csv"
    if record["oof_scores_sha256"] != sha(run / "scoring/versus_causalpfn.csv"):
        raise ValueError("The pooled comparison used other out-of-fold scores")
    if record["test_scores_sha256"] != sha(run / "confirm/results/test_scores.csv"):
        raise ValueError("The pooled comparison used other test scores")
    if record["files"][table.name] != sha(table):
        raise ValueError("The pooled comparison changed after it was computed")
    return table, marker


def publish(run, dest):
    scoring, previous, results = run / "scoring", run / "corrected_rescored", run / "confirm/results"
    plan = run / "confirm/preregistration.json"
    for marker in (scoring / "complete.json", previous / "complete.json", results / "complete.json"):
        if not marker.is_file():
            raise FileNotFoundError(f"Run the stable study first: {marker} is missing")
    recorded = json.loads((results / "complete.json").read_bytes())
    if recorded["preregistration_sha256"] != sha(plan):
        raise ValueError("Test results were not scored under this preregistration")
    for name, digest in recorded["files"].items():
        if sha(results / name) != digest:
            raise ValueError(f"{name} changed after test scoring")
    sources = [scoring / f for f in ("configuration_scores.csv", "versus_causalpfn.csv", "seed_scores.csv",
                                     "mean_of_seeds.csv", "fold_scores.csv", "complete.json")]
    sources += [previous / f for f in ("seed_scores.csv", "mean_of_seeds.csv")]
    sources += [results / f for f in ("claims.csv", "test_scores.csv", "complete.json")]
    sources += [plan, run / "design.json"]
    views, views_marker = baseline_views(run)
    sources += [*(views / name for name in BASELINE_VIEWS), views_marker]
    pooled, pooled_marker = pooled_comparison(run)
    sources += [pooled, pooled_marker]

    dest.mkdir(parents=True, exist_ok=True)
    recalculated = {"configuration_scores.csv": "stable-oof-scores.csv",
                    "versus_causalpfn.csv": "stable-oof-versus-causalpfn.csv"}
    for name, published in recalculated.items():
        table = reported_table(name, run)
        sources.append(table)
        shutil.copyfile(table, dest / published)
    sources.append(run / FOLDER / "complete.json")
    for name in ("seed_scores", "mean_of_seeds"):
        both = pd.concat([pd.read_csv(scoring / f"{name}.csv").assign(rule=RULES["stable"]),
                          pd.read_csv(previous / f"{name}.csv").assign(rule=RULES["previous"])])
        keep(both).to_csv(dest / f"stable-oof-{name.replace('_', '-')}.csv", index=False,
                          lineterminator="\n")
    keep(fit_records(run)).to_csv(dest / "stable-fits.csv", index=False, lineterminator="\n")
    design = json.loads((run / "design.json").read_bytes())
    keep(reach_diagnostics(run, design)).to_csv(dest / "stable-oof-reach-diagnostics.csv", index=False,
                                                lineterminator="\n")
    keep(fold_versus_baseline(run)).to_csv(dest / "stable-oof-fold-versus-causalpfn.csv", index=False,
                                           lineterminator="\n")
    for name, published in BASELINE_VIEWS.items():
        copy_reported(views / name, dest / published)
    copy_reported(pooled, dest / "stable-pooled-versus-causalpfn.csv", drop=POOLED_TESTS)
    claims = pd.read_csv(results / "claims.csv")
    if len(keep(claims)) != len(claims):
        raise ValueError("A preregistered claim uses a configuration that is not reported")
    shutil.copyfile(results / "claims.csv", dest / "stable-test-claims.csv")
    copy_reported(results / "test_scores.csv", dest / "stable-test-scores.csv")
    # The run wrote this file with the platform's line endings. The published copy always uses LF.
    (dest / "stable-preregistration.json").write_bytes(plan.read_bytes().replace(b"\r\n", b"\n"))
    published = [*recalculated.values(), "stable-oof-seed-scores.csv", "stable-oof-mean-of-seeds.csv",
                 "stable-fits.csv", "stable-oof-reach-diagnostics.csv", "stable-oof-fold-versus-causalpfn.csv",
                 *BASELINE_VIEWS.values(), "stable-pooled-versus-causalpfn.csv", "stable-test-claims.csv",
                 "stable-test-scores.csv", "stable-preregistration.json"]
    for name in published:
        if b"\r" in (dest / name).read_bytes():
            raise ValueError(f"{name} was published with CR line endings")
    manifest = dict(
        rule=design["rule"], seeds=design["seeds"], caveat=recorded["caveat"], reported=list(REPORTED),
        sources={str(p.relative_to(run)).replace("\\", "/"): sha(p) for p in sources},
        published={name: sha(dest / name) for name in published},
    )
    (dest / "stable-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                                               newline="\n")
    print(f"Published the stable study's tables to {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    publish(args.run.resolve(), args.dest.resolve())


if __name__ == "__main__":
    main()
