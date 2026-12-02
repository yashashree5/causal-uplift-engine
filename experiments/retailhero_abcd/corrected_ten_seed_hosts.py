"""Complete the ten-seed, 16-configuration X5 grid using the locked five-fold training inputs."""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import corrected_hosts as primary
import corrected_seed_extension as focused
from chaun_config import CORE, SEEDS
from filelock import FileLock
from ten_seed_extension import NEW

x5 = primary.x5
OUTPUT = x5.ROOT / "outputs/retailhero_corrected_oof_ten_seeds"
HOSTS = ("PTONet", "CHAUN")
FOLDS = range(5)
ALL_SEEDS = (*SEEDS, *NEW)
DATA_FILES = ("predictions.npz", "state.npz")


def copy_checked(source, dest, expected):
    if dest.is_file():
        x5.checked(dest, expected)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_name(dest.name + ".pending")
    shutil.copyfile(source, pending)
    x5.checked(pending, expected)
    pending.replace(dest)


def fit_key(fold, host, config, seed):
    return f"{fold}/{host.lower()}_{seed}_{config}"


def fit_dir(root, key):
    fold, name = key.split("/")
    return root / "folds" / fold / "models" / name


def snapshot_fit(source, dest, digest, expected_identity, seed):
    marker = source / "complete.json"
    x5.checked(marker, digest)
    record = x5.read(marker)
    if record["identity"] != expected_identity or record["seed"] != seed:
        raise ValueError(f"Mismatched source fit: {source}")
    if set(record["files"]) != set(DATA_FILES):
        raise ValueError(f"Incomplete file manifest: {source}")
    if dest.exists():
        x5.checked(dest / marker.name, digest)
        for filename in DATA_FILES:
            x5.checked(dest / filename, record["files"][filename])
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "fit"
        for filename in DATA_FILES:
            copy_checked(source / filename, staging / filename, record["files"][filename])
        copy_checked(marker, staging / marker.name, digest)
        staging.replace(dest)


def prepare(primary_run, focus_run, out):
    primary_lock = primary_run / "selection/complete.json"
    focus_lock = focus_run / "fits_complete.json"
    primary_records = x5.read(primary_lock)
    focus_records = x5.read(focus_lock)
    x5.checked(focus_run / "design.json", focus_records["design_sha256"])
    focus_design = x5.read(focus_run / "design.json")
    x5.checked(primary_lock, focus_design["primary_selection_sha256"])
    if (len(set(ALL_SEEDS)) != 10 or focus_design["seeds"] != list(NEW)
            or focus_design["configurations"] != focused.CONFIGURATIONS):
        raise ValueError("The focused grid or its seed roster does not match this ten-seed study")
    planned = [(fold, host, config, seed) for fold in FOLDS for host in HOSTS for config in CORE
               for seed in ALL_SEEDS]
    reused = {fit_key(*row) for row in planned if row[3] in SEEDS}
    shared = {fit_key(*row) for row in planned if row[3] in NEW and row[2] in focused.CONFIGURATIONS[row[1]]}
    if set(primary_records["fits"]) != reused or set(focus_records["fits"]) != shared:
        raise ValueError("The source manifests do not cover exactly the registered fits")
    design = {
        "seeds": list(ALL_SEEDS), "seed_labels": list(range(1, 11)), "folds": list(FOLDS),
        "configurations": {host: list(CORE) for host in HOSTS}, "evaluation_reaches": [0.10, 0.30],
        "checkpoint_reach": {"PTONet": 0.30, "CHAUN": 0.10},
        "primary_selection_sha256": x5.sha(primary_lock), "focused_fits_sha256": x5.sha(focus_lock),
    }
    design_path = out / "design.json"
    if design_path.exists() and x5.read(design_path) != design:
        raise ValueError("Existing ten-seed grid uses a different design")
    x5.write(design_path, design)
    external = primary.hosts.ptonet_file()
    sources, inputs, identities, times = {}, {}, {}, {}
    for fold in FOLDS:
        for host in HOSTS:
            for config in CORE:
                key = fit_key(fold, host, config, SEEDS[0])
                marker = fit_dir(primary_run, key) / "complete.json"
                x5.checked(marker, primary_records["fits"][key])
                record = x5.read(marker)
                ident = record["identity"]
                if (ident["host"], ident["config"], ident["fold"], ident["torch"]) != (
                    host, config, fold, str(primary.torch.__version__)
                ):
                    raise ValueError(f"Incompatible primary training recipe: {key}")
                identities[fold, host, config] = ident
                times[fold, host, config] = record["runtime_seconds"]
                for name, digest in ident["sources"].items():
                    path = external if name == "PTONet.py" else x5.HERE / name
                    if sources.setdefault(path, digest) != digest:
                        raise ValueError(f"Inconsistent primary code hash: {path}")
                for name, path in primary.input_paths(primary_run, fold, config).items():
                    digest = ident["inputs"][name]
                    if inputs.setdefault(path, digest) != digest:
                        raise ValueError(f"Inconsistent primary input hash: {path}")
    for path, digest in sources.items():
        x5.checked(path, digest)
    for path, digest in inputs.items():
        copy_checked(path, out / path.relative_to(primary_run), digest)
    for fold, host, config, seed in planned:
        key = fit_key(fold, host, config, seed)
        if key in reused:
            source, digest = primary_run, primary_records["fits"][key]
        elif key in shared:
            source, digest = focus_run, focus_records["fits"][key]
        else:
            continue
        snapshot_fit(fit_dir(source, key), fit_dir(out, key), digest, identities[fold, host, config], seed)
    return planned, identities, times


def init_cpu():
    primary.init_worker()
    primary.SEEDS = NEW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=primary.OUT)
    parser.add_argument("--focused", type=Path, default=focused.OUTPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not os.environ.get("X5_PTONET_SOURCE"):
        cached = x5.ROOT.parent / "tmp/research/three-host-puc-6c9f6083/models/PTONet.py"
        if cached.is_file():
            os.environ["X5_PTONET_SOURCE"] = str(cached)
    out = args.out.resolve()
    if out in {args.primary.resolve(), args.focused.resolve()}:
        raise ValueError("The ten-seed grid requires a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / "training.lock", timeout=0):
        planned, identities, times = prepare(args.primary.resolve(), args.focused.resolve(), out)
        jobs = [key for key in identities if key[2] not in focused.CONFIGURATIONS[key[1]]]
        # Group all five seeds for this feature matrix and start the longest historical jobs first.
        jobs.sort(key=times.get, reverse=True)
        print(f"Verified 925 existing fits; starting 675 complementary fits on {args.workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_cpu) as pool:
            list(pool.map(primary.fit_config, [(out, *key) for key in jobs]))
        hashes = {}
        for fold, host, config, seed in planned:
            key = fit_key(fold, host, config, seed)
            folder = fit_dir(out, key)
            marker = folder / "complete.json"
            record = x5.read(marker)
            if record["seed"] != seed or record["identity"] != identities[fold, host, config]:
                raise ValueError(f"Ten-seed fit differs from registered settings: {folder}")
            for filename in DATA_FILES:
                x5.checked(folder / filename, record["files"][filename])
            hashes[key] = x5.sha(marker)
        x5.write(out / "fits_complete.json", {"design_sha256": x5.sha(out / "design.json"), "fits": hashes})
        print(f"Verified all {len(hashes)} fits in the ten-seed grid", flush=True)


if __name__ == "__main__":
    main()
