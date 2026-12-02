"""Select the X5 policies from the complete ten-seed grid using paired customer resampling."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import corrected_diagnostics as diagnostics
import corrected_seed_scores as seed_tables
import corrected_selection as selection
import numpy as np
import pandas as pd
from filelock import FileLock
from numba import config as numba_config
from numba import set_num_threads

x5 = seed_tables.x5
SEEDS = (*selection.SEEDS, *seed_tables.NEW)
RUN = x5.ROOT / "outputs/retailhero_corrected_oof_ten_seeds"
REPORT = x5.ROOT / "reports/x5-comparison"
PREFIX = "corrected-oof-ten-seed-"
MODELS = {host: selection.CORE for host in selection.HOSTS}
CONFIG_KEYS = ["host", "configuration", "reach"]


def wait_for(markers, wait):
    missing = [p for p in markers if not p.is_file()]
    if missing and not wait:
        raise FileNotFoundError(f"{len(missing)} fit records pending, including {missing[0]}")
    while missing:
        sleep(10)
        missing = [p for p in missing if not p.is_file()]


def bootstrap_grid(run, primary, wait):
    ids, folds, t, y = selection.read_roster(run)
    shape = (len(MODELS), len(selection.CORE), len(SEEDS), len(selection.REACHES))
    estimates = np.zeros(shape)
    bootstrap_shape = (selection.REPS, *shape[:2], shape[-1])
    draws, primary_draws = np.zeros(bootstrap_shape), np.zeros(bootstrap_shape)
    old_count = len(selection.SEEDS)
    fit_hashes, rows = {}, []
    for fold in selection.FOLDS:
        folder = run / f"folds/{fold}/models"
        markers = [folder / f"{host.lower()}_{seed}_{config}" / "complete.json"
                   for host, configs in MODELS.items() for config in configs for seed in SEEDS]
        wait_for(markers, wait)
        hold, rankings, hashes = selection.fold_rankings(run, fold, ids, folds, seeds=SEEDS)
        if len(hashes) != np.prod(shape[:-1]):
            raise ValueError(f"Incomplete fit grid for fold {fold + 1}")
        fit_hashes.update(hashes)
        limits = np.array([round(r * len(hold)) for r in selection.REACHES])
        args = (rankings, t[hold], y[hold], limits)
        fold_values = selection.bootstrap_values(np.ones((1, len(hold)), np.uint8), *args).reshape(shape)
        counts = selection.draw_counts(t[hold], selection.BOOTSTRAP_SEED + fold)
        fold_draws = selection.bootstrap_values(counts, *args).reshape((selection.REPS, *shape))
        weight = len(hold) / len(ids)
        estimates += weight * fold_values
        draws += weight * fold_draws.mean(axis=3)
        primary_draws += weight * fold_draws[:, :, :, :old_count, :].mean(axis=3)
        for (h, c, s, j), value in np.ndenumerate(fold_values):
            rows.append((fold + 1, selection.HOSTS[h], selection.CORE[c], s + 1,
                         selection.REACHES[j], len(hold), int(limits[j]), value))
        print(f"Scored {len(hashes)} fits and {selection.REPS} paired draws for fold {fold + 1}/5",
              flush=True)

    five_scores, _ = selection.selection_tables(estimates[:, :, :old_count, :], primary_draws)
    check_reference(five_scores, primary / "selection/configuration_scores.csv", CONFIG_KEYS)
    scores, selected = selection.selection_tables(estimates, draws)
    columns = ["fold", "host", "configuration", "seed", "reach", "customers", "contacted", "oof_yield"]
    by_fold = pd.DataFrame(rows, columns=columns)
    return scores, selected, by_fold, fit_hashes


def check_reference(observed, reference_file, keys):
    """Recompute every reference row, keeping unmatched new seed/configuration rows outside the check."""
    archived = pd.read_csv(reference_file).set_index(keys, verify_integrity=True).sort_index()
    actual = observed.set_index(keys, verify_integrity=True).loc[archived.index, archived.columns]
    pd.testing.assert_frame_equal(actual, archived, check_exact=False, rtol=0, atol=1e-9)


def verify_sources(run, primary, focused, hashes):
    fit_lock = x5.read(run / "fits_complete.json")
    x5.checked(run / "design.json", fit_lock["design_sha256"])
    design = x5.read(run / "design.json")
    expected = {
        "seeds": list(SEEDS), "seed_labels": list(range(1, 11)), "folds": list(selection.FOLDS),
        "configurations": {host: list(configs) for host, configs in MODELS.items()},
        "evaluation_reaches": list(selection.REACHES), "checkpoint_reach": {"PTONet": 0.30, "CHAUN": 0.10},
    }
    if any(design.get(key) != value for key, value in expected.items()):
        raise ValueError("The training design differs from the ten-seed grid to be scored")
    x5.checked(primary / "selection/complete.json", design["primary_selection_sha256"])
    x5.checked(focused / "fits_complete.json", design["focused_fits_sha256"])
    if hashes != fit_lock["fits"]:
        raise ValueError("Scored fit records differ from the complete ten-seed fit manifest")
    primary_lock = x5.read(primary / "selection/complete.json")
    focused_lock = x5.read(focused / "fits_complete.json")
    for archive in (primary_lock, focused_lock):
        for fit, digest in archive["fits"].items():
            if hashes.get(fit) != digest:
                raise ValueError(f"Ten-seed grid differs from archived fit {fit}")
    x5.checked(run / "inputs/roster.npz", primary_lock["roster_sha256"])
    for name, digest in primary_lock["files"].items():
        x5.checked(primary / "selection" / name, digest)
    focused_scores = focused / "scoring"
    focused_score_lock = x5.read(focused_scores / "complete.json")
    x5.checked(focused / "fits_complete.json", focused_score_lock["extension_fits_sha256"])
    for name, digest in focused_score_lock["files"].items():
        x5.checked(focused_scores / name, digest)
    return primary_lock["roster_sha256"]


def score(run, primary, focused, publish, wait):
    print("Verifying the full grid and scoring each completed fold", flush=True)
    scores, selected, folds, hashes = bootstrap_grid(run, primary, wait)
    wait_for([run / "fits_complete.json"], wait)
    roster_hash = verify_sources(run, primary, focused, hashes)
    paired, individual, summary = seed_tables.summarize(folds, models=MODELS)
    check_reference(folds, primary / "selection/seed_fold_scores.csv", seed_tables.FOLD_KEYS)
    focused_scores = focused / "scoring"
    check_reference(paired, focused_scores / "seed_fold_scores.csv", seed_tables.FOLD_KEYS)
    check_reference(individual, focused_scores / seed_tables.SEED_FILE, [*CONFIG_KEYS, "seed"])
    check_reference(summary, focused_scores / seed_tables.SUMMARY_FILE, CONFIG_KEYS)
    actual = summary.set_index(CONFIG_KEYS).sort_index()
    expected = scores.set_index(CONFIG_KEYS).sort_index()
    np.testing.assert_allclose(actual[["mean_yield", "mean_gain"]], expected[["oof_yield", "gain"]],
                               rtol=0, atol=1e-9)

    dest = run / "selection"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as folder:
        stage = Path(folder)
        tables = {"configuration_scores": scores, "selected": selected, "seed_fold_scores": folds,
                  "individual": individual, "summary": summary}
        for name, frame in tables.items():
            frame.to_csv(stage / f"{name}.csv", index=False, lineterminator="\n")
        manifest = {
            "fits": hashes, "fits_manifest_sha256": x5.sha(run / "fits_complete.json"),
            "primary_selection_sha256": x5.sha(primary / "selection/complete.json"),
            "focused_scoring_sha256": x5.sha(focused_scores / "complete.json"),
            "roster_sha256": roster_hash, "seed_labels": dict(enumerate(SEEDS, 1)),
            "bootstrap_draws": selection.REPS, "bootstrap_seed": selection.BOOTSTRAP_SEED,
            "files": {p.name: x5.sha(p) for p in stage.glob("*.csv")},
        }
        x5.write(stage / "complete.json", manifest)
        print("Verified the five-seed bounds and ten-seed focused comparisons. Computing diagnostics.",
              flush=True)
        details = diagnostics.summarize(run, seeds=SEEDS, selection=stage)
        for name, frame in details.items():
            if not np.isfinite(frame.to_numpy()).all():
                raise ValueError(f"Non-finite values in {name}")
            path = stage / f"{name}.csv"
            frame.to_csv(path, lineterminator="\n")
            manifest["files"][path.name] = x5.sha(path)
        names = {"scores": "configuration_scores", "fold-scores": "seed_fold_scores",
                 "individual": "individual", "summary": "summary", **{name: name for name in details}}
        publication = {f"{PREFIX}{name}.csv": f"{source}.csv" for name, source in names.items()}
        manifest["published_files"] = {name: manifest["files"][src] for name, src in publication.items()}
        x5.write(stage / "complete.json", manifest)
        if publish is not None:
            publish.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=publish) as public_temp:
                public_temp = Path(public_temp)
                for name, source in publication.items():
                    (public_temp / name).write_bytes((stage / source).read_bytes())
                for path in public_temp.iterdir():
                    path.replace(publish / path.name)
        for name in (*manifest["files"], "complete.json"):
            (stage / name).replace(dest / name)
    print(selected.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--primary", type=Path, default=seed_tables.PRIMARY)
    parser.add_argument("--focused", type=Path, default=seed_tables.EXTENSION)
    parser.add_argument("--publish-to", type=Path, help="Publish the seven verified aggregate tables")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--wait-for-fits", action="store_true")
    args = parser.parse_args()
    set_num_threads(min(args.threads, numba_config.NUMBA_NUM_THREADS))
    args.run.mkdir(parents=True, exist_ok=True)
    with FileLock(args.run / "selection.lock", timeout=0):
        if args.wait_for_fits:
            wait_for([args.run / "inputs/roster.npz"], True)
        score(args.run, args.primary, args.focused, args.publish_to, args.wait_for_fits)
