"""Repeat the targeted PTONet and CHAUN comparisons on five additional training seeds."""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import corrected_hosts as primary
from chaun_config import SEEDS as FIRST_SEEDS
from filelock import FileLock
from ten_seed_extension import NEW

x5 = primary.x5
OUTPUT = x5.ROOT / "outputs/retailhero_corrected_oof_seed_extension"
CONFIGURATIONS = {"PTONet": ["Original", "C", "ABC"], "CHAUN": ["Original", "AC"]}
FOLDS = tuple(range(5))


def prepare(primary_run, out):
    """Copy only the required input archives and confirm the exact registered source and environment."""
    if out == primary_run:
        raise ValueError("The seed extension requires its own output directory")
    lock_path = primary_run / "selection/complete.json"
    lock = x5.read(lock_path)
    ptonet_source = primary.hosts.ptonet_file()
    pending_copies = {}
    identities = {}
    for fold in FOLDS:
        for host, configs in CONFIGURATIONS.items():
            for config in configs:
                cell = f"{host.lower()}_{FIRST_SEEDS[0]}_{config}"
                marker = primary_run / "folds" / str(fold) / "models" / cell / "complete.json"
                x5.checked(marker, lock["fits"][f"{fold}/{cell}"])
                identity = x5.read(marker)["identity"]
                if identity["torch"] != str(primary.torch.__version__):
                    raise ValueError("PyTorch version differs from the primary fits")
                for name, digest in identity["sources"].items():
                    x5.checked(ptonet_source if name == "PTONet.py" else x5.HERE / name, digest)
                for key, path in primary.input_paths(primary_run, fold, config).items():
                    digest = identity["inputs"][key]
                    if pending_copies.setdefault(path, digest) != digest:
                        raise ValueError(f"Primary fits disagree on input {path}")
                identities[fold, host, config] = identity
    if len(set(NEW)) != 5 or set(NEW).intersection(FIRST_SEEDS):
        raise ValueError("Expected five distinct additional training seeds")
    design = dict(
        seeds=list(NEW), seed_labels=list(range(6, 11)), folds=list(FOLDS),
        configurations=CONFIGURATIONS, primary_selection_sha256=x5.sha(lock_path),
        checkpoint_reach={"PTONet": 0.30, "CHAUN": 0.10}, evaluation_reaches=[0.10, 0.30],
        purpose="Five-seed sensitivity check for the specified matched feature contrasts.",
    )
    design_path = out / "design.json"
    if design_path.exists() and x5.read(design_path) != design:
        raise ValueError("An existing seed extension has a different design")
    x5.write(design_path, design)
    for path, digest in pending_copies.items():
        dest = out / path.relative_to(primary_run)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_name(dest.name + ".pending")
            shutil.copyfile(path, pending)
            x5.checked(pending, digest)
            pending.replace(dest)
        x5.checked(dest, digest)
    return identities


def fit(job):
    out, fold, host, config, seed = job
    # Each worker handles just one seed at a time using the archived, unmodified fit routine.
    primary.SEEDS = (seed,)
    primary.fit_config((out, fold, host, config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-run", type=Path, default=primary.OUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get("X5_PTONET_SOURCE"):
        cached = x5.ROOT.parent / "tmp/research/three-host-puc-6c9f6083/models/PTONet.py"
        if cached.is_file():
            os.environ["X5_PTONET_SOURCE"] = str(cached)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / "extension.lock", timeout=0):
        identities = prepare(args.primary_run.resolve(), out)
        jobs = [(out, fold, host, config, seed) for fold, host, config in identities for seed in NEW]
        print(f"Starting {len(jobs)} fits with {args.workers} CPU workers", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=primary.init_worker) as pool:
            list(pool.map(fit, jobs))
        hashes = {}
        for _, fold, host, config, seed in jobs:
            name = f"{host.lower()}_{seed}_{config}"
            folder = out / "folds" / str(fold) / "models" / name
            record = x5.read(folder / "complete.json")
            if record["identity"] != identities[fold, host, config] or record["seed"] != seed:
                raise ValueError(f"Unmatched additional fit: {folder}")
            for filename, digest in record["files"].items():
                x5.checked(folder / filename, digest)
            hashes[f"{fold}/{name}"] = x5.sha(folder / "complete.json")
        x5.write(out / "fits_complete.json", dict(design_sha256=x5.sha(out / "design.json"), fits=hashes))
        print(f"Verified {len(hashes)} completed fits", flush=True)


if __name__ == "__main__":
    main()
