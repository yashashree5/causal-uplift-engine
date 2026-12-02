"""Add CausalPFN, the baseline model, to the stable X5 study on the same folds and test customers.

CausalPFN has no training epochs, so there is no checkpoint to choose and the tune split would otherwise go unused:
its context is each fold's train plus tune customers, and only held-out customers are queried. Its predictions barely
depend on the seed (the archived five-seed runs differ in the second decimal), so it is fitted once per fold and
configuration with seed 82718. The scorer reuses that ranking for every seed slot of the ensemble.

Several processes fit CausalPFN's CPU stratification model in parallel and then run GPU inference. CausalPFN
reserves under 0.3 GiB of GPU memory, so its inference runs alongside the Qwen scoring job by default.

Work: 16 configurations x 5 folds out of fold, plus 16 confirmation fits on all 131,835 host customers with the
40,008 test customers as queries. Test outcomes are never read here.
"""

import argparse
import os
import random
from contextlib import nullcontext
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import corrected_hosts as primary
import run as x5  # Set numerical-library thread limits before importing torch.

# isort: split
import hosts
import numpy as np
import torch
from chaun_config import CORE
from filelock import FileLock

OUT = x5.ROOT / "outputs/retailhero_stable_oof"
INPUTS = x5.ROOT / "outputs/retailhero_corrected_oof"
SEED = 82718
SETTINGS = dict(max_context_length=50000, max_query_length=1023, context="train plus tune customers",
                seed=SEED, query="held-out customers only")
DEFAULT_REPO = x5.ROOT.parent / "CausalPFN"
DEFAULT_CHECKPOINT = x5.ROOT.parent / "hillstrom-causalpfn/models/causalpfn_v0.pt"


def set_sources():
    os.environ.setdefault("X5_CAUSALPFN_REPO", str(DEFAULT_REPO))
    os.environ.setdefault("X5_CAUSALPFN_CHECKPOINT", str(DEFAULT_CHECKPOINT))


def fit_and_predict(context, t, y, query, gpu_lock):
    import faiss
    import importlib
    import sys

    faiss.omp_set_num_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    src, checkpoint = hosts.causalpfn_paths()
    sys.path.insert(0, str(src))
    try:
        module = importlib.import_module("causalpfn")
    finally:
        sys.path.remove(str(src))
    if context.shape[1] >= 100 or not (np.isfinite(context).all() and np.isfinite(query).all()):
        raise ValueError("Native CausalPFN expects finite inputs with fewer than 100 columns")
    started = perf_counter()
    model = module.CATEEstimator(device="cuda:0", model_path=str(checkpoint),
                                 max_context_length=SETTINGS["max_context_length"],
                                 max_query_length=SETTINGS["max_query_length"])
    model.fit(X=context, t=t.astype(np.float32), y=y.astype(np.float32))  # CPU stratification model.
    fit_seconds = perf_counter() - started
    # CausalPFN reserves under 0.3 GiB, so by default its inference runs alongside the Qwen job to keep the GPU
    # fully busy. Set X5_CAUSALPFN_SHARE_GPU_LOCK=1 to wait for the study's GPU lock instead.
    shared = os.environ.get("X5_CAUSALPFN_SHARE_GPU_LOCK") == "1"
    with FileLock(str(gpu_lock)) if shared else nullcontext():
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        score = np.asarray(model.estimate_cate(X=query), dtype=np.float64)
        torch.cuda.synchronize()
        infer_seconds = perf_counter() - started
        reserved = int(torch.cuda.max_memory_reserved())
    del model
    torch.cuda.empty_cache()
    if not np.isfinite(score).all():
        raise FloatingPointError("Non-finite CausalPFN scores")
    return score, dict(fit_seconds=fit_seconds, infer_seconds=infer_seconds, gpu_reserved_bytes=reserved,
                       context_rows=len(context), query_rows=len(query), input_width=context.shape[1])


def publish(folder, ids, score, record, identity):
    if (folder / "complete.json").exists():
        meta = x5.read(folder / "complete.json")
        if meta["identity"] != identity:
            raise ValueError(f"Existing CausalPFN fit has a different identity: {folder}")
        x5.checked(folder / "predictions.npz", meta["files"]["predictions.npz"])
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "fit"
        staged.mkdir()
        x5.save(staged / "predictions.npz", test=score, id_test=ids)
        x5.write(staged / "complete.json", dict(**record, identity=identity, seed=SEED,
                                                files={"predictions.npz": x5.sha(staged / "predictions.npz")}))
        staged.replace(folder)


def oof_job(job):
    out, inputs, fold, config, sources = job
    folder = out / "folds" / str(fold) / "models" / f"causalpfn_{SEED}_{config}"
    paths = primary.input_paths(inputs, fold, config)
    identity = dict(stage="oof", fold=fold, config=config, settings=SETTINGS, sources=sources,
                    inputs={name: x5.sha(path) for name, path in paths.items()})
    with FileLock(str(folder) + ".lock"):
        if (folder / "complete.json").exists():
            return publish(folder, None, None, None, identity)
        data, bank = primary.load_inputs(paths, fold, config)
        context = np.vstack([bank["train"], bank["validation"]])
        t = np.concatenate([data["train"]["t"], data["validation"]["t"]])
        y = np.concatenate([data["train"]["y"], data["validation"]["y"]])
        score, record = fit_and_predict(context, t, y, bank["test"], out / "features-gpu.lock")
        x5.rank_policy(score, data["test"]["id"])
        publish(folder, data["test"]["id"], score, record, identity)
    print(f"Fold {fold} CausalPFN {config}: fit {record['fit_seconds']:.0f}s, "
          f"inference {record['infer_seconds']:.0f}s", flush=True)


def confirm_job(job):
    import stable_confirm

    out, config, sources = job
    confirm = out / "confirm"
    inputs = confirm / "inputs"
    if "C" in config and not (inputs / "C.npz").exists():
        import stable_confirm_inputs

        while not (out / "inputs/C_test.json").exists():  # Written last by the Qwen test-scoring job.
            sleep(60)
        with FileLock(str(inputs / "C.lock")):
            if not (inputs / "C.npz").exists():
                stable_confirm_inputs.build_c(confirm)
    folder = confirm / "models" / f"causalpfn_{SEED}_{config}"
    data, bank, paths = stable_confirm.load_confirm(inputs, config)
    identity = dict(stage="confirm", config=config, settings=SETTINGS, sources=sources,
                    inputs={name: x5.sha(p) for name, p in {"split": inputs / "split.npz", **paths}.items()})
    with FileLock(str(folder) + ".lock"):
        if (folder / "complete.json").exists():
            return publish(folder, None, None, None, identity)
        context = np.vstack([bank["train"], bank["validation"]])
        t = np.concatenate([data["train"]["t"], data["validation"]["t"]])
        y = np.concatenate([data["train"]["y"], data["validation"]["y"]])
        score, record = fit_and_predict(context, t, y, bank["test"], out / "features-gpu.lock")
        x5.rank_policy(score, data["test"]["id"])
        publish(folder, data["test"]["id"], score, record, identity)
    print(f"Confirm CausalPFN {config}: fit {record['fit_seconds']:.0f}s, "
          f"inference {record['infer_seconds']:.0f}s", flush=True)


def init_worker():
    set_sources()
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--stage", choices=("all", "oof", "confirm"), default="all")
    args = parser.parse_args()
    set_sources()
    out, inputs = args.out.resolve(), args.inputs.resolve()
    sources = {Path(p).name: x5.sha(p) for p in hosts.source_files("causalpfn")[:1]}
    sources["tree"] = hosts.CAUSALPFN_TREE_SHA256
    sources[Path(__file__).name] = x5.sha(__file__)
    jobs = []
    if args.stage in ("all", "oof"):
        jobs += [(oof_job, (out, inputs, fold, config, sources)) for config in CORE for fold in range(5)]
    if args.stage in ("all", "confirm"):
        # Configurations without C first: C needs the test-customer Qwen scores.
        ordered = sorted(CORE, key=lambda c: "C" in c)
        jobs += [(confirm_job, (out, config, sources)) for config in ordered]
    with FileLock(str(out / f"causalpfn-{args.stage}.lock"), timeout=0), ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker
    ) as pool:
        active = {pool.submit(function, job) for function, job in jobs}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
    print(f"Completed {len(jobs)} CausalPFN fits", flush=True)


if __name__ == "__main__":
    main()
