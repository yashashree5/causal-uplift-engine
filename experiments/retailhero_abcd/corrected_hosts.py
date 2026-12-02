"""Fit X5 models on inner training rows, choose checkpoints on tune, and score outer holdouts."""

import argparse
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import run as x5  # Set numerical-library thread limits before importing torch.

# isort: split
import chaun
import hosts
import numpy as np
import torch
from chaun_config import CORE, SEEDS
from filelock import FileLock

PARTS = {"train": "train", "validation": "tune", "test": "hold"}
WIDTH = {"Original": 6, "A": 16, "B": 1, "C": 1, "D": 4}
OUT = x5.ROOT / "outputs/retailhero_corrected_oof"


def input_paths(root, fold, config):
    inputs = root / "inputs"
    folder = inputs / f"fold_{fold}"
    blocks = ["Original", *x5.selected_components(config)]
    files = {name: (inputs if name == "C" else folder) / f"{name}.npz" for name in blocks}
    return {"roster": inputs / "roster.npz", "rows": folder / "rows.npz", **files}


def load_inputs(paths, fold, config):
    with np.load(paths["roster"], allow_pickle=False) as archive:
        ids, t, y, folds = (archive[k] for k in ("id", "t", "y", "fold"))
    with np.load(paths["rows"], allow_pickle=False) as archive:
        rows = {part: archive[key] for part, key in PARTS.items()}
    np.testing.assert_array_equal(np.sort(np.concatenate(list(rows.values()))), np.arange(len(ids)))
    np.testing.assert_array_equal(np.sort(rows["test"]), np.flatnonzero(folds == fold))
    data = {p: {"id": ids[ix]} for p, ix in rows.items()}
    for part in ("train", "validation"):
        ix = rows[part]
        data[part].update(t=t[ix], y=y[ix])
    values = {p: [] for p in PARTS}
    for name in ["Original", *x5.selected_components(config)]:
        with np.load(paths[name], allow_pickle=False) as archive:
            if name == "C":
                cids = archive["id"]
                order = np.argsort(cids)
                positions = np.searchsorted(cids[order], ids)
                if len(np.unique(cids)) != len(cids) or np.any(positions == len(cids)):
                    raise ValueError("Invalid customer IDs in frozen C scores")
                aligned = order[positions]
                np.testing.assert_array_equal(cids[aligned], ids)
                score = archive["score"].reshape(len(cids), 1)[aligned]
            for part, key in PARTS.items():
                block = score[rows[part]] if name == "C" else archive[key]
                if block.shape != (len(rows[part]), WIDTH[name]) or not np.isfinite(block).all():
                    raise ValueError(f"Invalid {name} block in fold {fold} {part}")
                values[part].append(block)
    return data, {p: np.column_stack(matrices).astype(np.float32) for p, matrices in values.items()}


def fit_ptonet(directory, seed, bank, data):
    start = perf_counter()
    scores, metrics, state = x5.ptonet(hosts, seed, bank, data)
    tune = data["validation"]
    value = x5.policy_value(scores["validation"], tune["id"], tune["t"], tune["y"], 0.3)
    np.testing.assert_allclose(value, max(trial["best_value"] for trial in metrics["trials"]), atol=1e-10)
    x5.save(directory / "state.npz", **state)
    x5.save(directory / "predictions.npz", **scores, **{"id_" + p: data[p]["id"] for p in scores})
    return dict(validation_value=value, runtime_seconds=perf_counter() - start, **metrics)


def fit_config(job):
    root, fold, host, config = job
    paths = input_paths(root, fold, config)
    data, bank = load_inputs(paths, fold, config)
    sources = [Path(__file__), x5.HERE / "run.py", x5.HERE / "configurations.py", x5.HERE / "design.json"]
    if host == "PTONet":
        sources += [x5.HERE / "hosts.py", hosts.ptonet_file()]
    else:
        sources += [x5.HERE / p for p in ("chaun.py", "chaun_model.py", "chaun_config.py")]
        x, center, spread = chaun.tensors(bank)
    identity = {
        "fold": fold, "host": host, "config": config, "torch": str(torch.__version__),
        "inputs": {name: x5.sha(path) for name, path in paths.items()},
        "sources": {p.name: x5.sha(p) for p in sources},
    }
    target = root / "folds" / str(fold) / "models"
    target.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        folder = target / f"{host.lower()}_{seed}_{config}"
        with FileLock(str(folder) + ".lock"):
            if folder.exists():
                record = x5.read(folder / "complete.json")
                if record["identity"] != identity or record["seed"] != seed:
                    raise ValueError(f"Existing fit has a different identity: {folder}")
                for filename, digest in record["files"].items():
                    x5.checked(folder / filename, digest)
                continue
            with TemporaryDirectory(dir=target) as temp_name:
                temp = Path(temp_name)
                if host == "CHAUN":
                    # The original fit writes a replay-verified checkpoint under OUT/models/.
                    chaun.OUT = temp
                    x5.write(temp / "design.json", identity)
                    chaun.fit(config, seed, bank, x, center, spread, data)
                    staged = chaun.cell(config, seed)
                    record = x5.read(staged / "complete.json")
                else:
                    staged = temp / "cell"
                    staged.mkdir()
                    record = fit_ptonet(staged, seed, bank, data)
                with np.load(staged / "predictions.npz", allow_pickle=False) as scores:
                    for part in ("validation", "test"):
                        np.testing.assert_array_equal(scores["id_" + part], data[part]["id"])
                        x5.rank_policy(scores[part], data[part]["id"])
                record.update(
                    identity=identity, fold=fold, config=config, host=host, seed=seed,
                    checkpoint_reach=0.30 if host == "PTONet" else 0.10,
                    files={n: x5.sha(staged / n) for n in ("predictions.npz", "state.npz")},
                )
                x5.write(staged / "complete.json", record)
                staged.replace(folder)
            print(f"Fold {fold} {host} {config} seed {seed} complete", flush=True)


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--phase", choices=("all", "no-c", "c"), default="all")
    parser.add_argument("--wait-for-banks", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if not os.environ.get("X5_PTONET_SOURCE"):
        ref = x5.ROOT.parent / "tmp/research/three-host-puc-6c9f6083/models/PTONet.py"
        if ref.is_file():
            os.environ["X5_PTONET_SOURCE"] = str(ref)
    hosts.ptonet_file()
    core = [c for c in CORE if args.phase == "all" or ("C" in c) == (args.phase == "c")]
    pending = [(root, fold, host, c) for c in core for fold in range(5) for host in ("PTONet", "CHAUN")]
    active = set()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / f"hosts-{args.phase}.lock", timeout=0), ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker
    ) as pool:
        while pending or active:
            for job in list(pending):
                if len(active) >= args.workers:
                    break
                _, fold, _, config = job
                if all(p.is_file() for p in input_paths(root, fold, config).values()):
                    active.add(pool.submit(fit_config, job))
                    pending.remove(job)
            if active:
                completed, active = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                for future in completed:
                    future.result()
            elif pending:
                if not args.wait_for_banks:
                    raise FileNotFoundError(f"Missing inputs for {len(pending)} fold/configuration jobs")
                sleep(15)
    print(f"Completed all {args.phase} host fits", flush=True)


if __name__ == "__main__":
    main()
