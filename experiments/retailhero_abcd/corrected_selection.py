"""Score the isolated X5 correction once every outer-fold prediction is complete."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import pandas as pd
from numba import config as numba_config
from numba import set_num_threads

from chaun_config import CORE, REPS, SEEDS
from chaun_metrics import bootstrap_values, draw_counts

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_corrected_oof"
HOSTS = ("PTONet", "CHAUN")
REACHES = (0.10, 0.30)
FOLDS = range(5)
BOOTSTRAP_SEED = 60240


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_roster(run):
    with np.load(run / "inputs/roster.npz") as z:
        ids, fold, t, y, reserved = (z[key] for key in ("id", "fold", "t", "y", "reserved_id"))
    if (len(ids) != 131835 or len(reserved) != 8192 or len(np.unique(np.r_[ids, reserved])) != 140027
            or not np.array_equal(np.unique(fold), list(FOLDS)) or not (len(ids) == len(fold) == len(t) == len(y))
            or not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError("Invalid corrected training roster")
    return ids, fold, t.astype(np.int32), y.astype(np.int32)


def fold_rankings(run, fold, ids, assignments, seeds=SEEDS):
    with np.load(run / f"inputs/fold_{fold}/rows.npz") as z:
        train, tune, hold = (z[key] for key in ("train", "tune", "hold"))
    np.testing.assert_array_equal(np.sort(hold), np.flatnonzero(assignments == fold))
    np.testing.assert_array_equal(np.sort(np.r_[train, tune, hold]), np.arange(len(ids)))
    rankings, hashes = [], {}
    for host in HOSTS:
        for config in CORE:
            for seed in seeds:
                name = f"{host.lower()}_{seed}_{config}"
                folder = run / f"folds/{fold}/models" / name
                record = json.loads((folder / "complete.json").read_bytes())
                if (record["config"], record["seed"]) != (config, seed):
                    raise ValueError(f"Wrong fit in {folder}")
                path = folder / "predictions.npz"
                if digest(path) != record["files"][path.name]:
                    raise ValueError(f"Changed predictions in {folder}")
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["id_test"], ids[hold])
                    np.testing.assert_array_equal(z["id_validation"], ids[tune])
                    scores = z["test"]
                    if scores.shape != hold.shape or not np.isfinite(scores).all():
                        raise ValueError(f"Invalid outer predictions in {folder}")
                    rankings.append(np.lexsort((ids[hold], -scores)))
                hashes[f"{fold}/{name}"] = digest(folder / "complete.json")
    return hold, np.asarray(rankings, dtype=np.int32), hashes


def selection_tables(values, draws):
    means = values.mean(axis=2)
    baseline = CORE.index("Original")
    alternatives = [i for i in range(len(CORE)) if i != baseline]
    rows, selections = [], []
    for h, host in enumerate(HOSTS):
        for j, reach in enumerate(REACHES):
            gains = means[h, :, j] - means[h, baseline, j]
            boot = draws[:, h, :, j] - draws[:, h, [baseline], j].reshape(-1, 1)
            se = boot.std(axis=0, ddof=1)
            varied = [i for i in alternatives if se[i] > 0]
            critical = 0.0
            if varied:
                deviations = (boot[:, varied] - gains[varied]) / se[varied]
                critical = max(0.0, float(np.quantile(deviations.max(axis=1), 0.95)))
            lower = gains - critical * se
            eligible = [baseline, *(i for i in alternatives if lower[i] > 0)]
            winner = min(eligible, key=lambda i: (-means[h, i, j], 0 if i == baseline else len(CORE[i]), i))
            for i, configuration in enumerate(CORE):
                low, high = np.quantile(boot[:, i], [0.025, 0.975])
                rows.append(dict(host=host, reach=reach, configuration=configuration, oof_yield=means[h, i, j],
                                 gain=gains[i], pointwise_low=low, pointwise_high=high,
                                 simultaneous_lower=lower[i], eligible=i in eligible, selected=i == winner))
            selections.append(rows[-len(CORE) + winner])
    return pd.DataFrame(rows), pd.DataFrame(selections)


def score(run, wait_for_fits=False):
    ids, folds, t, y = read_roster(run)
    shape = (len(HOSTS), len(CORE), len(SEEDS), len(REACHES))
    values = np.zeros(shape)
    boot = np.zeros((REPS, len(HOSTS), len(CORE), len(REACHES)))
    fit_hashes, seed_rows = {}, []
    for fold in FOLDS:
        if wait_for_fits:
            markers = [run / f"folds/{fold}/models/{h.lower()}_{s}_{c}/complete.json"
                       for h in HOSTS for c in CORE for s in SEEDS]
            print(f"Waiting for all {len(markers)} verified fits for fold {fold + 1}", flush=True)
            while not all(p.is_file() for p in markers):
                sleep(30)
        hold, ranks, hashes = fold_rankings(run, fold, ids, folds)
        limits = np.array([round(r * len(hold)) for r in REACHES])
        weight = len(hold) / len(ids)
        args = (ranks, t[hold], y[hold], limits)
        points = bootstrap_values(np.ones((1, len(hold)), np.uint8), *args).reshape(shape)
        values += weight * points
        counts = draw_counts(t[hold], BOOTSTRAP_SEED + fold)
        boot += weight * bootstrap_values(counts, *args).reshape((REPS, *shape)).mean(axis=3)
        fit_hashes.update(hashes)
        for (h, c, s, j), value in np.ndenumerate(points):
            seed_rows.append(dict(fold=fold + 1, host=HOSTS[h], configuration=CORE[c], seed=s + 1,
                                  reach=REACHES[j], customers=len(hold), contacted=limits[j], oof_yield=value))
        print(f"Verified and scored fold {fold + 1}/5", flush=True)
    results, selected = selection_tables(values, boot)
    dest = run / "selection"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as work:
        work = Path(work)
        for name, data in [("configuration_scores", results), ("selected", selected),
                           ("seed_fold_scores", pd.DataFrame(seed_rows))]:
            data.to_csv(work / f"{name}.csv", index=False, lineterminator="\n")
        lines = ["# X5 corrected out-of-fold selection", "",
                 "Scores are incremental buyers per 1,000 SMS across 131,835 held-out training customers.",
                 "", "| Model | Reach | Selected | Yield | Gain over Original | Simultaneous 95% lower bound |",
                 "|---|---:|---|---:|---:|---:|"]
        for r in selected.itertuples():
            lines.append(f"| {r.host} | {r.reach:.0%} | {r.configuration} | {r.oof_yield:.2f} | "
                         f"{r.gain:+.2f} | {r.simultaneous_lower:+.2f} |")
        lines += ["", "Selection includes Original. An augmented policy must clear a zero gain threshold",
                  "using a one-sided simultaneous lower bound across its host’s 15 comparisons at that reach.",
                  "Customer-bootstrap intervals condition on the fitted fold policies. Selection and reporting",
                  "use the same out-of-fold scores. A fresh campaign is needed for independent confirmation.",
                  "", "[All configurations](configuration_scores.csv) · [Individual folds and seeds](seed_fold_scores.csv)"]
        (work / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        files = {p.name: digest(p) for p in work.iterdir()}
        for name in files:
            (work / name).replace(dest / name)
        (work / "complete.json").write_text(json.dumps(dict(fits=fit_hashes, files=files,
            roster_sha256=digest(run / "inputs/roster.npz"), bootstrap_draws=REPS,
            bootstrap_seed=BOOTSTRAP_SEED), indent=2), encoding="utf-8")
        (work / "complete.json").replace(dest / "complete.json")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--wait-for-fits", action="store_true")
    args = parser.parse_args()
    set_num_threads(min(args.threads, numba_config.NUMBA_NUM_THREADS))
    score(args.root, args.wait_for_fits)
