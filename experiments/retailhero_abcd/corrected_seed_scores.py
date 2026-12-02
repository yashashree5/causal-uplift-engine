"""Summarize ten equally weighted training seeds against each seed's own Original."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from filelock import FileLock

if __package__:
    from . import run as x5
    from .chaun_config import SEEDS
    from .ten_seed_extension import NEW
else:
    import run as x5
    from chaun_config import SEEDS
    from ten_seed_extension import NEW

MODELS = {"PTONet": ("Original", "C", "ABC"), "CHAUN": ("Original", "AC")}
REACHES = (0.10, 0.30)
PRIMARY = x5.ROOT / "outputs/retailhero_corrected_oof"
EXTENSION = x5.ROOT / "outputs/retailhero_corrected_oof_seed_extension"
FOLD_KEYS = ["host", "configuration", "reach", "seed", "fold"]
FOLD_FILE = "corrected-oof-focused-seed-fold-scores.csv"
SEED_FILE = "corrected-oof-focused-seed-scores.csv"
SUMMARY_FILE = "corrected-oof-focused-seed-summary.csv"


def score_fits(primary, run, seeds, manifest, primary_lock):
    """Use the primary roster and matched configuration's locked inputs and training recipe."""
    roster = primary / "inputs/roster.npz"
    x5.checked(roster, primary_lock["roster_sha256"])
    with np.load(roster) as data:
        ids, assignments, t, y = (data[key] for key in ("id", "fold", "t", "y"))
    rows = []
    for fold in range(5):
        splits = primary / f"inputs/fold_{fold}/rows.npz"
        with np.load(splits) as data:
            hold, tune = data["hold"], data["tune"]
        np.testing.assert_array_equal(hold, np.flatnonzero(assignments == fold))
        for host, configs in MODELS.items():
            for config in configs:
                base_name = f"{host.lower()}_{SEEDS[0]}_{config}"
                reference = primary / f"folds/{fold}/models/{base_name}/complete.json"
                x5.checked(reference, primary_lock["fits"][f"{fold}/{base_name}"])
                identity = x5.read(reference)["identity"]
                x5.checked(splits, identity["inputs"]["rows"])
                for label, raw_seed in seeds:
                    name = f"{host.lower()}_{raw_seed}_{config}"
                    folder = run / f"folds/{fold}/models/{name}"
                    marker = folder / "complete.json"
                    x5.checked(marker, manifest["fits"][f"{fold}/{name}"])
                    record = x5.read(marker)
                    if (record["host"], record["config"], record["fold"], record["seed"]) != (
                        host, config, fold, raw_seed
                    ) or record["identity"] != identity:
                        raise ValueError(f"Mismatched fit or training inputs in {marker}")
                    preds = folder / "predictions.npz"
                    x5.checked(preds, record["files"][preds.name])
                    with np.load(preds) as archive:
                        np.testing.assert_array_equal(archive["id_validation"], ids[tune])
                        np.testing.assert_array_equal(archive["id_test"], ids[hold])
                        scores = archive["test"]
                    for reach in REACHES:
                        value = x5.policy_value(scores, ids[hold], t[hold], y[hold], reach)
                        contacted = round(reach * len(hold))
                        rows.append((host, config, reach, label, fold + 1, len(hold), contacted, value))
    return pd.DataFrame(rows, columns=[*FOLD_KEYS, "customers", "contacted", "oof_yield"])


def check_primary(primary, primary_lock):
    scores = score_fits(primary, primary, tuple(enumerate(SEEDS, 1)), primary_lock, primary_lock)
    path = primary / "selection/seed_fold_scores.csv"
    x5.checked(path, primary_lock["files"][path.name])
    published = pd.read_csv(path)
    subset = pd.concat([
        published[published.host.eq(h) & published.configuration.isin(cs)] for h, cs in MODELS.items()
    ])
    columns = ["customers", "contacted", "oof_yield"]
    pd.testing.assert_frame_equal(
        scores.set_index(FOLD_KEYS).sort_index(), subset.set_index(FOLD_KEYS).sort_index()[columns],
        check_exact=False, atol=1e-10, rtol=0,
    )
    return scores


def summarize(folds, models=MODELS):
    """Weight folds by customer count within seed, then average equally over all ten seeds."""
    expected = pd.MultiIndex.from_tuples([
        (host, config, reach, seed, fold)
        for host, configs in models.items() for config in configs
        for reach in REACHES for seed in range(1, 11) for fold in range(1, 6)
    ], names=FOLD_KEYS)
    observed = pd.MultiIndex.from_frame(folds[FOLD_KEYS])
    if len(observed) != len(expected) or not expected.difference(observed).empty:
        raise ValueError("Expected one result for each host, configuration, reach, seed and fold")
    pairs = ["host", "reach", "seed", "fold"]
    original = folds[folds.configuration.eq("Original")][[*pairs, "oof_yield", "customers"]]
    paired = folds.merge(
        original.rename(columns={"oof_yield": "original_yield", "customers": "original_customers"}),
        on=pairs, how="left", validate="many_to_one",
    )
    if not paired.customers.eq(paired.original_customers).all():
        raise ValueError("A matched Original must cover the same customers in every fold")
    paired["gain"] = paired.oof_yield - paired.original_yield
    metrics = ["oof_yield", "original_yield", "gain"]
    keys = ["host", "configuration", "reach", "seed"]
    weighted = paired.copy()
    weighted[metrics] = weighted[metrics].mul(weighted.customers, axis=0)
    totals = weighted.groupby(keys)[[*metrics, "customers"]].sum()
    per_seed = totals[metrics].div(totals.customers, axis=0).reset_index()
    summary = per_seed.assign(positive=per_seed.gain.gt(0)).groupby(keys[:-1]).agg(
        seeds=("seed", "count"), mean_yield=("oof_yield", "mean"), mean_gain=("gain", "mean"),
        seed_sd_gain=("gain", "std"), min_gain=("gain", "min"), max_gain=("gain", "max"),
        positive_seeds=("positive", "sum"),
    ).reset_index()
    return paired.drop(columns="original_customers"), per_seed, summary


def write_scores(primary, extension, publish=None, primary_only=False):
    primary_marker = primary / "selection/complete.json"
    primary_lock = x5.read(primary_marker)
    old = check_primary(primary, primary_lock)
    print(f"Verified {len(old)} primary held-out yields against the locked scorer output.", flush=True)
    if primary_only:
        return
    marker = extension / "fits_complete.json"
    fit_lock = x5.read(marker)
    design_path = extension / "design.json"
    x5.checked(design_path, fit_lock["design_sha256"])
    design = x5.read(design_path)
    x5.checked(primary_marker, design["primary_selection_sha256"])
    if (design["seeds"] != list(NEW) or design["seed_labels"] != list(range(6, 11))
            or design["folds"] != list(range(5)) or design["evaluation_reaches"] != list(REACHES)
            or design["configurations"] != {h: list(cs) for h, cs in MODELS.items()}):
        raise ValueError("The extension design differs from the seed comparison being scored")
    new = score_fits(primary, extension, tuple(enumerate(NEW, 6)), fit_lock, primary_lock)
    folds, seeds, summary = summarize(pd.concat([old, new], ignore_index=True))
    destination = extension / "scoring"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        work = Path(temp)
        for name, frame in (
            ("seed_fold_scores.csv", folds), (SEED_FILE, seeds), (SUMMARY_FILE, summary),
        ):
            frame.to_csv(work / name, index=False, lineterminator="\n")
        hashes = {file.name: x5.sha(file) for file in work.iterdir()}
        for name in hashes:
            (work / name).replace(destination / name)
        tables = {FOLD_FILE: "seed_fold_scores.csv", SEED_FILE: SEED_FILE, SUMMARY_FILE: SUMMARY_FILE}
        if publish is not None:
            publish.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=publish) as staging:
                for name, source in tables.items():
                    draft = Path(staging) / name
                    draft.write_bytes((destination / source).read_bytes())
                    draft.replace(publish / name)
        x5.write(destination / "complete.json", {
            "primary_selection_sha256": x5.sha(primary_marker),
            "extension_fits_sha256": x5.sha(marker),
            "seed_labels": dict(enumerate((*SEEDS, *NEW), 1)),
            "files": hashes,
            "table_sha256": {name: hashes[source] for name, source in tables.items()},
        })
    print(summary.loc[summary.configuration.ne("Original")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=PRIMARY)
    parser.add_argument("--extension", type=Path, default=EXTENSION)
    parser.add_argument("--publish-to", type=Path, help="Copy fold, seed and summary tables to this directory")
    parser.add_argument("--verify-primary-only", action="store_true")
    args = parser.parse_args()
    if args.verify_primary_only:
        write_scores(args.primary, args.extension, primary_only=True)
    else:
        with FileLock(args.extension / "scoring.lock", timeout=0):
            write_scores(args.primary, args.extension, args.publish_to)
