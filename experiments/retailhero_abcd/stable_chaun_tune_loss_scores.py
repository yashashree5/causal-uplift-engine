"""Score the whole-tune-split CHAUN refit beside the published CHAUN results.

``stable_chaun_tune_loss.py`` refits CHAUN with its checkpoint loss computed on the whole tune split. This script
scores those fits with the code and the customer and seed draws that scored KANITE (``stable_kanite_scores.py``),
so each value is directly comparable with the published one, and writes:

* ``fits.csv``: one row per fit with the study's epoch, the whole-split epoch and whether the refit retraced the
  published fit;
* ``comparison.csv``: every reported CHAUN configuration against CausalPFN Original, out of fold, on test and
  pooled, as published and with the whole-split checkpoints.

The preregistered run is not changed. Its CHAUN predictions were locked before any test outcome was read.

    python experiments/retailhero_abcd/stable_chaun_tune_loss_scores.py

``--republish`` limits the two published tables to the configurations reported now without scoring again. Every
row compares one configuration with CausalPFN Original, so leaving rows out changes no kept value.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import stable_baseline as sb
import stable_chaun_tune_loss as refit
import stable_kanite_scores as scoring
import stable_scores as ss
from numba import set_num_threads
from stable_reported import REPORTED, copy_reported, keep

REPORT = scoring.REPORT
PUBLISHED = {"fits.csv": "stable-chaun-whole-tune-fits.csv", "comparison.csv": "stable-chaun-whole-tune-comparison.csv"}
STAGES = {"Out of fold": ("stable-oof-versus-causalpfn.csv", "oof_versus_causalpfn.csv"),
          "Test": ("stable-test-scores.csv", "test_scores.csv"),
          "Pooled": ("stable-pooled-versus-causalpfn.csv", "pooled.csv")}
INTERVALS = ("joint_low", "joint_high", "customer_low", "customer_high")


def against_baseline(table, stage):
    """CHAUN's rows against CausalPFN Original, with both bootstrap intervals as columns."""
    table = table[table.host.eq(refit.HOST)]
    if "reference_host" in table.columns:
        table = table[table.reference_host.eq(sb.REFERENCE[0]) & table.reference.eq(sb.REFERENCE[1])]
    if stage == "Out of fold":  # One row per bootstrap, with a pointwise interval.
        wide = table.pivot(index=["configuration", "measure"], columns="bootstrap",
                           values=["pointwise_low", "pointwise_high"])
        gains = table.drop_duplicates(["configuration", "measure"]).set_index(["configuration", "measure"]).gain
        frame = pd.DataFrame({"gain": gains})
        for kind in scoring.KINDS:
            frame[f"{kind}_low"], frame[f"{kind}_high"] = wide["pointwise_low"][kind], wide["pointwise_high"][kind]
        return frame
    return table.set_index(["configuration", "measure"], verify_integrity=True)[["gain", *INTERVALS]]


def comparison(report, tables):
    rows = []
    for stage, (published_name, ours_name) in STAGES.items():
        published = against_baseline(pd.read_csv(report / published_name), stage)
        ours = against_baseline(keep(tables[ours_name]), stage).reindex(published.index)
        both = published.join(ours, lsuffix="_published", rsuffix="_whole_split")
        both.insert(0, "stage", stage)
        both["gain_change"] = both.gain_whole_split - both.gain_published
        rows.append(both.reset_index())
    table = pd.concat(rows, ignore_index=True)
    order = {c: i for i, c in enumerate(REPORTED)}
    return table.sort_values(["stage", "measure"], kind="stable").sort_values(
        "configuration", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


def republish(report):
    """Limit the published tables to the reported configurations, keeping the text of every kept value."""
    path = report / "stable-chaun-whole-tune-manifest.json"
    record = json.loads(path.read_bytes())
    for published in PUBLISHED.values():
        copy_reported(report / published, report / published)
    fits = pd.read_csv(report / PUBLISHED["fits.csv"])
    record.update(reported=list(REPORTED), reported_fits=len(fits),
                  reported_fits_with_another_epoch=int(fits.epoch_changed.sum()),
                  published={published: sb.sha(report / published) for published in PUBLISHED.values()})
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Republished {len(fits)} fits of {len(REPORTED)} configurations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=refit.OUT)
    parser.add_argument("--stable-run", type=Path, default=ss.RUN)
    parser.add_argument("--inputs", type=Path, default=ss.INPUTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--republish", action="store_true", help="Only limit the published tables")
    args = parser.parse_args()
    if args.republish:
        republish(args.report.resolve())
        return
    set_num_threads(args.threads)
    run, stable_run, inputs, report = (p.resolve() for p in (args.run, args.stable_run, args.inputs, args.report))
    # Score CHAUN's refit with KANITE's scoring code. The published PTONet contrast is replayed as a check;
    # CHAUN's own published contrast cannot be, because these fits may keep other epochs.
    scoring.HOST, scoring.CHECKED = refit.HOST, (("PTONet", "Original"),)
    fits = refit.summary(run)
    if len(fits) != len(scoring.fit_records(run)) or not fits.retraced.all():
        raise ValueError("Every CHAUN fit must be finished and must retrace the published fit")
    oof, oof_tables, checked_oof = scoring.out_of_fold(run, stable_run, inputs)
    test, test_tables, test_customers, checked_test = scoring.test_stage(run, stable_run)
    oof_customers = len(ss.read_roster(inputs)[0])
    total = oof_customers + test_customers
    tables = {**oof_tables, **test_tables,
              "pooled.csv": scoring.pooled_table(oof, test, (oof_customers / total, test_customers / total))}
    tables["fits.csv"] = keep(fits)
    tables["comparison.csv"] = comparison(report, tables)
    dest = run / "scoring"
    dest.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(dest / name, index=False, lineterminator="\n")
    for name, published in PUBLISHED.items():
        tables[name].to_csv(report / published, index=False, lineterminator="\n")
    record = dict(
        reps=scoring.REPS, reproduced_out_of_fold=checked_oof, reproduced_test=checked_test,
        fits=len(fits), fits_with_another_epoch=int(fits.epoch_changed.sum()), reported=list(REPORTED),
        reported_fits=len(tables["fits.csv"]),
        reported_fits_with_another_epoch=int(tables["fits.csv"].epoch_changed.sum()),
        design_sha256=sb.sha(run / "design.json"),
        note="Sensitivity check. The preregistered run keeps its locked CHAUN predictions.",
        files={name: sb.sha(dest / name) for name in tables},
        published={published: sb.sha(report / published) for published in PUBLISHED.values()})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    (report / "stable-chaun-whole-tune-manifest.json").write_text(json.dumps(record, indent=2) + "\n",
                                                                  encoding="utf-8", newline="\n")
    changed = tables["fits.csv"]
    print(f"{record['fits_with_another_epoch']} of {len(fits)} fits keep another epoch "
          f"({record['reported_fits_with_another_epoch']} of {len(changed)} reported)", flush=True)
    shown = tables["comparison.csv"]
    shown = shown[shown.configuration.eq("Original")]
    print(shown[["stage", "measure", "gain_published", "gain_whole_split", "gain_change"]].round(3)
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
