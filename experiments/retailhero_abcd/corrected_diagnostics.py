"""Summarize targeting, ranking and seed stability from the saved five-fold predictions."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklift.metrics import qini_auc_score, uplift_auc_score

if __package__:
    from .chaun_config import CORE, REACHES, SEEDS
    from .corrected_overlap import mean_seed_overlaps
else:
    from chaun_config import CORE, REACHES, SEEDS
    from corrected_overlap import mean_seed_overlaps


ROOT = Path(__file__).resolve().parents[2]
HOSTS = ("PTONet", "CHAUN")


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"File differs from the completed selection run: {path}")


def rank_and_yields(scores, ids, treatment, outcome):
    if scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid prediction array")
    rank = np.lexsort((ids, -scores))
    yields = []
    for reach in REACHES:
        top = rank[:round(reach * len(rank))]
        arm = treatment[top] == 1
        if arm.all() or not arm.any():
            raise ValueError(f"Only one treatment arm in the top {reach:.0%}")
        yields.append(1000 * (outcome[top][arm].mean() - outcome[top][~arm].mean()))
    return rank, yields


def summarize(run, *, seeds=SEEDS, selection=None):
    if selection is None:
        selection = run / "selection"
    manifest = json.loads((selection / "complete.json").read_bytes())
    roster = run / "inputs/roster.npz"
    verify(roster, manifest["roster_sha256"])
    official = selection / "seed_fold_scores.csv"
    verify(official, manifest["files"][official.name])
    with np.load(roster) as saved:
        ids, t, y, fold_id = (saved[k] for k in ("id", "t", "y", "fold"))

    reach_rows, fit_rows, overlap_rows = [], [], []
    for fold in range(5):
        with np.load(run / f"inputs/fold_{fold}/rows.npz") as saved:
            tune, hold = saved["tune"], saved["hold"]
        np.testing.assert_array_equal(hold, np.flatnonzero(fold_id == fold))
        cutoffs = [round(r * len(hold)) for r in REACHES]
        for host in HOSTS:
            for configuration in CORE:
                ranks = []
                for seed, run_seed in enumerate(seeds, 1):
                    name = f"{host.lower()}_{run_seed}_{configuration}"
                    folder = run / f"folds/{fold}/models" / name
                    marker = folder / "complete.json"
                    verify(marker, manifest["fits"][f"{fold}/{name}"])
                    fit = json.loads(marker.read_bytes())
                    pred = folder / "predictions.npz"
                    verify(pred, fit["files"][pred.name])
                    with np.load(pred) as data:
                        np.testing.assert_array_equal(data["id_validation"], ids[tune])
                        np.testing.assert_array_equal(data["id_test"], ids[hold])
                        _, inner_values = rank_and_yields(data["validation"], ids[tune], t[tune], y[tune])
                        outer_scores = data["test"]
                        rank, outer_values = rank_and_yields(outer_scores, ids[hold], t[hold], y[hold])
                    np.testing.assert_allclose(
                        inner_values[REACHES.index(fit["checkpoint_reach"])],
                        fit["validation_value"],
                        rtol=0,
                        atol=1e-9,
                    )
                    ranks.append(rank)
                    for reach, inner, outer in zip(REACHES, inner_values, outer_values, strict=True):
                        reach_rows.append((
                            host, configuration, seed, fold + 1, reach, len(tune), len(hold), inner, outer,
                        ))
                    fit_rows.append((
                        host, configuration, seed, len(hold),
                        qini_auc_score(y[hold], outer_scores, t[hold]),
                        uplift_auc_score(y[hold], outer_scores, t[hold]),
                        fit["runtime_seconds"],
                    ))
                overlaps = mean_seed_overlaps(np.stack(ranks), cutoffs)
                for reach, overlap in zip(REACHES, overlaps, strict=True):
                    overlap_rows.append((host, configuration, reach, len(hold), overlap))

    keys = ["host", "configuration", "seed"]
    reach = pd.DataFrame(reach_rows, columns=[
        *keys, "fold", "reach", "inner_customers", "outer_customers", "inner_tune_yield", "oof_yield",
    ])
    index = [*keys, "fold", "reach"]
    published = pd.read_csv(official).set_index(index, verify_integrity=True).sort_index()
    decision_reaches = reach[reach.reach.isin([0.1, 0.3])]
    independently_scored = decision_reaches.set_index(index, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(independently_scored.index, published.index)
    np.testing.assert_allclose(independently_scored.oof_yield, published.oof_yield, rtol=0, atol=1e-9)
    reach["inner_tune_yield"] *= reach.inner_customers
    reach["oof_yield"] *= reach.outer_customers
    reach = reach.drop(columns="fold").groupby([*keys, "reach"]).sum()
    reach["inner_tune_yield"] /= reach.pop("inner_customers")
    reach["oof_yield"] /= reach.pop("outer_customers")

    fit = pd.DataFrame(fit_rows, columns=[*keys, "customers", "qini", "auuc", "fit_seconds"])
    fit[["qini", "auuc"]] = fit[["qini", "auuc"]].mul(fit.customers, axis=0)
    fit = fit.groupby(keys).sum()
    fit[["qini", "auuc"]] = fit[["qini", "auuc"]].div(fit.pop("customers"), axis=0)

    overlap = pd.DataFrame(
        overlap_rows, columns=["host", "configuration", "reach", "customers", "mean_seed_overlap"]
    )
    overlap["mean_seed_overlap"] *= overlap.customers
    overlap = overlap.groupby(["host", "configuration", "reach"]).sum()
    overlap["mean_seed_overlap"] /= overlap.pop("customers")
    return {"reach-diagnostics": reach, "fit-diagnostics": fit, "overlaps": overlap}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/retailhero_corrected_oof")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/x5-comparison")
    args = parser.parse_args()
    tables = summarize(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        for name, frame in tables.items():
            if not np.isfinite(frame.to_numpy()).all():
                raise ValueError(f"Non-finite {name}")
            frame.to_csv(Path(temp) / f"corrected-oof-{name}.csv", lineterminator="\n")
        for path in Path(temp).iterdir():
            path.replace(args.out / path.name)
