"""Audit the 10% X5 CausalPFN baseline using frozen predictions and the original split strata.

Run: python -m experiments.retailhero_abcd.audit_baseline_split PATH_TO_STUDY_OUTPUTS
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run import DESIGN, REPORT, checked, policy_value, rank_policy, read


def policy_interval(ranked_t, ranked_y, limit, rng, repeats):
    """Resample within SMS arms, then reselect exactly the top decile in each draw."""
    arms = [np.flatnonzero(ranked_t == arm) for arm in (0, 1)]
    values = np.empty(repeats)
    for i in range(repeats):
        copies = np.bincount(np.concatenate([rng.choice(rows, len(rows)) for rows in arms]),
                             minlength=len(ranked_t))
        last = np.searchsorted(copies.cumsum(), limit)
        weights = copies[:last+1].copy()
        weights[-1] -= weights.sum() - limit
        treated = weights * ranked_t[:last+1]
        control = weights - treated
        buyers = ranked_y[:last+1]
        values[i] = 1000*(treated @ buyers / treated.sum() - control @ buyers / control.sum())
    return np.quantile(values, [.025, .975]).tolist()


def audit(outputs, repeats=5000):
    root = Path(outputs)
    data = root / "retailhero_removal"
    run = root / "retailhero_abcd/full"
    manifests = read(data / "data_manifest.json")["output_sha256"]
    for name in ("prepared.npz", "test_labels.npz"):
        checked(data / name, manifests[name])
    with np.load(data / "prepared.npz") as z, np.load(data / "test_labels.npz") as labels:
        vi, ei = z["validation_index"], z["test_index"]
        ids = z["client_id"]
        assert len(np.unique(ids)) == len(ids)
        np.testing.assert_array_equal(np.sort(np.r_[vi, ei, z["train_index"]]), np.arange(len(ids)))
        np.testing.assert_array_equal(ids[ei], labels["client_id"])
        np.testing.assert_array_equal(z["t"][ei], labels["t"])
        t = np.r_[z["t"][vi], labels["t"]].astype(int)
        y = np.r_[z["y"][vi], labels["y"]].astype(int)
        ids = np.r_[ids[vi], ids[ei]]
        x = z["x"][np.r_[vi, ei]]
    nval = len(vi)
    configs = DESIGN["core_configurations"]
    rankings = []
    baseline = None
    for config in configs:
        folder = run / "models" / f"causalpfn_82718_{config}"
        checked(folder / "predictions.npz", read(folder / "complete.json")["files"]["predictions.npz"])
        with np.load(folder / "predictions.npz") as pred:
            np.testing.assert_array_equal(pred["id_validation"], ids[:nval])
            np.testing.assert_array_equal(pred["id_test"], ids[nval:])
            score = np.r_[pred["validation"], pred["test"]]
        rankings.append(rank_policy(score, ids))
        if config == "Original":
            baseline = score
    limits = [round(.10*nval), round(.10*len(ei))]
    original = np.arange(len(ids)) < nval
    # Both top deciles normally lie in the first 15% of the pooled ranking.
    # Fall back to the complete ranking if either split needs more rows.
    prefix = np.array(rankings)[:, :round(.15*len(ids))]
    def values(mask):
        scores = []
        for prefix_row, full in zip(prefix, rankings, strict=True):
            groups = mask[prefix_row]
            ranking = prefix_row
            if groups.sum() < limits[0] or (~groups).sum() < limits[1]:
                ranking, groups = full, mask[full]
            pair = []
            for selected in (ranking[groups][:limits[0]], ranking[~groups][:limits[1]]):
                arm = t[selected].astype(bool)
                pair.append(1000*(y[selected][arm].mean() - y[selected][~arm].mean()))
            scores.append(pair)
        return np.array(scores)
    observed = values(original)
    for j, (file, col) in enumerate([("validation-10pct.csv", "validation_score"),
                                     ("decision-table.csv", "challenger_value")]):
        frame = pd.read_csv(REPORT / file).query("host == 'causalpfn' and reach == .1")
        np.testing.assert_allclose(observed[:, j], frame.set_index("config").loc[configs, col])
    k = configs.index("Original")
    summary = {"repeats": repeats, "splits": {}}
    boot_rng = np.random.default_rng(82721)
    for part, mask in [("validation", original), ("evaluation", ~original)]:
        ranked = np.flatnonzero(mask)[rank_policy(baseline[mask], ids[mask])]
        selected = ranked[:round(.1*len(ranked))]
        cut = baseline[selected[-1]]
        summary["splits"][part] = {
            "score": float(observed[k, int(part == "evaluation")]),
            "interval_95": policy_interval(t[ranked], y[ranked], len(selected), boot_rng, repeats),
        }
        print(part, "cutoff", cut, "ties at cutoff", sum(baseline[mask] == cut))
        for arm in (1, 0):
            rows = selected[t[selected] == arm]
            print("  arm", arm, "buyers / customers", y[rows].sum(), len(rows))
        print("  full-cohort effect", policy_value(baseline[mask], ids[mask], t[mask], y[mask], 1.))
    scale = np.sqrt((np.nanvar(x[original], axis=0) + np.nanvar(x[~original], axis=0))/2)
    print("Absolute standardized differences of six input means",
          np.abs(np.nanmean(x[original],axis=0)-np.nanmean(x[~original],axis=0))/scale)
    # Reassign split membership conditional on original treatment x purchase counts.
    # Each iteration uses one common split for all frozen configurations.
    strata = [np.flatnonzero(2*t+y == g) for g in range(4)]
    counts = [original[group].sum() for group in strata]
    rng = np.random.default_rng(82720)
    gap = abs(observed[k, 0] - observed[k, 1])
    baseline_exceeds = any_exceeds = 0
    for _ in range(repeats):
        mask = np.zeros(len(ids), dtype=bool)
        for group, count in zip(strata, counts, strict=True):
            mask[rng.choice(group, count, replace=False)] = True
        pair = values(mask)
        gaps = np.abs(pair[:, 0]-pair[:, 1])
        baseline_exceeds += gaps[k] >= gap
        any_exceeds += gaps.max() >= gap
    print("Absolute gap", gap, "resplits", repeats,
          "baseline exceedances", baseline_exceeds, "any of 16 exceedances", any_exceeds)
    summary.update(baseline_exceedances=int(baseline_exceeds), any_of_16_exceedances=int(any_exceeds))
    (REPORT / "baseline-split-audit.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs")
    audit(parser.parse_args().outputs)
