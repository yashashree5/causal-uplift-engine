"""Run the five additional X5 seeds with the archived training implementations."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/retailhero_ten_seeds"
NEW = (20261127, 20261128, 20261129, 20261130, 20261201)


def init_cpu_worker(archive_root):
    sys.path.insert(0, str(archive_root / "experiments/retailhero_abcd"))
    import run  # noqa: F401 - sets numerical-library thread limits before torch loads
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def cpu_job(job):
    archive_root, host, config = job
    import chaun
    import run as x5
    import torch

    chaun.OUT = OUT / "chaun"
    data = x5.cohort("full")
    bank, features = x5.bank_for("full", data, config)
    reference = x5.read(
        archive_root / "outputs/retailhero_abcd/full/models" / f"ptonet_20261123_{config}/complete.json"
    )
    if features != reference["identity"]["features"]:
        raise ValueError("Feature hashes changed")
    if host == "CHAUN":
        x, center, spread = chaun.tensors(bank)
        for seed in NEW:
            chaun.fit(config, seed, bank, x, center, spread, data)
        return
    torch.use_deterministic_algorithms(True)
    source = x5.host_source()
    identity = x5.cell_inputs(source, data, features)
    if identity != reference["identity"]:
        raise ValueError("PTONet source, features or roster changed")
    for seed in NEW:
        folder = OUT / "ptonet/models" / f"ptonet_{seed}_{config}"
        marker = folder / "complete.json"
        if marker.exists():
            record = x5.read(marker)
            if (record["config"], record["seed"], record["identity"]) != (config, seed, identity):
                raise ValueError(f"Invalid fit in {folder}")
            for name, digest in record["files"].items():
                x5.checked(folder / name, digest)
            continue
        start = perf_counter()
        scores, info, state = x5.ptonet(source, seed, bank, data)
        val = data["validation"]
        value = x5.policy_value(scores["validation"], val["id"], val["t"], val["y"])
        x5.save(folder / "predictions.npz", **scores, **{"id_" + p: data[p]["id"] for p in scores})
        x5.save(folder / "state.npz", **state)
        x5.write(
            marker,
            dict(
                seed=seed,
                config=config,
                identity=identity,
                validation_value=value,
                runtime_seconds=perf_counter() - start,
                **info,
                files={n: x5.sha(folder / n) for n in ("predictions.npz", "state.npz")},
            ),
        )
        print(host, config, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    archive_root = args.archive_root.resolve()
    inputs = archive_root / "outputs"
    core = json.loads((HERE / "design.json").read_bytes())["core_configurations"]
    from filelock import FileLock

    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / (args.device + ".lock"), timeout=0):
        if args.device == "cuda":
            import kanite
            from kanite import torch, x5

            old = x5.read(ROOT / "outputs/retailhero_kanite_five_seeds/design.json")
            for name, digest in old["sources"].items():
                x5.checked(HERE / name, digest)
            kanite.OUT = OUT / "kanite"
            kanite.SEEDS = list(NEW)
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            kanite.train(inputs, torch.device("cuda"))
        else:
            sys.path.insert(0, str(archive_root / "experiments/retailhero_abcd"))
            import chaun

            old = chaun.x5.read(inputs / "retailhero_chaun/design.json")
            for name, digest in old["sources"].items():
                chaun.x5.checked(name, digest)
            chaun.OUT = OUT / "chaun"
            chaun.CPU_SEEDS, chaun.CONFIGS = NEW, core
            chaun.preflight()
            jobs = [(archive_root, host, c) for host in ("CHAUN", "PTONet") for c in core]
            with ProcessPoolExecutor(
                max_workers=args.workers, initializer=init_cpu_worker, initargs=(archive_root,)
            ) as pool:
                list(pool.map(cpu_job, jobs))


if __name__ == "__main__":
    main()
