# ruff: noqa: E501  (long provenance and log lines kept as written)
"""Run the official X5 feature extraction and five-fold Qini evaluation.

Uses an existing Python environment; never installs packages at import time.
This is an X5-only rerun, not a bit-for-bit replay of the entire paper notebook.
The original attachment is preserved. See README.md for fixes and limitations.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import random
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "5b55b207fdc1e8443df5949b483627bfa7cf990e"
WEIGHT_HASH = "4f0f53717f1c62426fe98faa0459d33bc8f9862a87e8484ca3869ca899e7841d"
DATA_HASHES = {
    "uplift_train.csv.gz": "2720bbb659daa9e0989b2777b6a42d19",
    "clients.csv.gz": "b9cdeb2806b732771de03e819b3354c5",
    "purchases.csv.gz": "48d2de13428e24e8b61d66fef02957a8",
}
SEED = 82718
METHODS = ["CausalPFN", "T Learner", "S Learner", "X Learner", "DA Learner", "Forest DR Learner"]
PAPER_FULL = {"CausalPFN": .746, "T Learner": .953, "S Learner": 1., "X Learner": .965, "DA Learner": .969}


def digest_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_array(value):
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    sys.modules[name] = module


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def load_datasets(args):
    package("x5_benchmarks", args.repo / "benchmarks")
    base = load_source("x5_benchmarks.base", args.repo / "benchmarks/base.py")
    cache = args.output / "preprocessed_full.npz"
    provenance = {"commit": COMMIT, "raw_md5": DATA_HASHES, "loader": "official-with-unused-purchase-columns-omitted-v1"}
    cache_meta = args.output / "preprocessed_full.json"
    if cache.exists() and cache_meta.exists():
        metadata = json.loads(cache_meta.read_text(encoding="utf-8"))
        if metadata["provenance"] != provenance or metadata["sha256"] != digest_file(cache):
            raise ValueError("Preprocessing cache does not match this protocol.")
        with np.load(cache, allow_pickle=False) as data:
            X, y, t = data["X"], data["y"], data["t"]
        print(f"Loaded verified preprocessing cache: {X.shape}", flush=True)
    else:
        loader = load_source("x5_benchmarks.retail_hero", args.repo / "benchmarks/retail_hero.py")

        def fetch_local():
            from sklearn.utils import Bunch
            print("Reading official raw X5 tables ...", flush=True)
            train = pd.read_csv(args.data / "uplift_train.csv.gz")
            clients = pd.read_csv(args.data / "clients.csv.gz")
            # These are all purchase columns read by the unchanged X5Dataset.
            # Omitting unused columns reduces RAM without changing values/dtypes.
            purchases = pd.read_csv(args.data / "purchases.csv.gz", usecols=[
                "client_id", "transaction_id", "express_points_spent", "purchase_sum",
                "transaction_datetime", "regular_points_received",
            ])
            print(f"Raw rows: clients={len(clients):,}, purchases={len(purchases):,}, labeled={len(train):,}", flush=True)
            return Bunch(data=Bunch(clients=clients, purchases=purchases,
                                   train=train.drop(columns=["target", "treatment_flg"])),
                         target=train["target"], treatment=train["treatment_flg"])

        loader.fetch_x5 = fetch_local
        print("Applying the pinned authors' X5 feature extraction once ...", flush=True)
        full = loader.X5Dataset(seed=SEED, n_folds=5)
        X, y, t = full.all_X, full.all_y, full.all_t
        with cache.with_suffix(".npz.tmp").open("wb") as stream:
            np.savez_compressed(stream, X=X, y=y, t=t)
        os.replace(cache.with_suffix(".npz.tmp"), cache)
        atomic_json(cache_meta, {"provenance": provenance, "sha256": digest_file(cache)})
        del full
        gc.collect()
    if not all(np.isfinite(a).all() for a in (X, y, t)):
        raise ValueError("Nonfinite values in preprocessed data.")
    datasets = {}
    for name, limit in [("X5 RCT (Sub)", 50_000), ("X5 RCT", None)]:
        datasets[name] = base.RCTUpliftDatasetCatalog(
            name="X5", all_X=X, all_y=y, all_t=t, base_rng=np.random.default_rng(SEED),
            n_folds=5, subsample_max_rows=limit)
    audits = {}
    for name, ds in datasets.items():
        test_indices = np.concatenate(ds.all_fold_test_idx)
        np.testing.assert_array_equal(np.sort(test_indices), np.arange(len(ds.all_y)))
        smds = []
        for qd in ds:
            for j in range(min(qd.X_test.shape[1], 10)):
                a, b = qd.X_test[qd.t_test == 1, j], qd.X_test[qd.t_test == 0, j]
                smds.append(float(abs((a.mean() - b.mean()) / (.5 * (a.std() + b.std() + 1e-3)))))
        audits[name] = {"rows": len(ds.all_y), "features": ds.all_X.shape[1],
                        "treated": int(ds.all_t.sum()), "positive_outcomes": int(ds.all_y.sum()),
                        "X_sha256": digest_array(ds.all_X), "y_sha256": digest_array(ds.all_y),
                        "t_sha256": digest_array(ds.all_t), "mean_test_smd": float(np.mean(smds)),
                        "test_index_sha256": [digest_array(i) for i in ds.all_fold_test_idx]}
        print(f"{name}: {len(ds.all_y):,} rows, {ds.all_X.shape[1]} features, five folds, mean test SMD={np.mean(smds):.4f}", flush=True)
    atomic_json(args.output / "dataset_audit.json", audits)
    return datasets, audits


def fold_path(output, dataset, method, fold):
    path = output / "folds" / dataset.replace(" ", "_").replace("(", "").replace(")", "") / method.replace(" ", "_")
    path.mkdir(parents=True, exist_ok=True)
    return path / f"fold_{fold}.pt"


def tasks(datasets):
    # Notebook: all PFN folds first, then dataset -> baseline -> fold.
    for name in datasets:
        for i in range(5):
            yield name, "CausalPFN", i
    for name in datasets:
        for method in METHODS[1:]:
            for i in range(5):
                yield name, method, i


def summarize(output, datasets, get_qini_curve):
    raw = pd.DataFrame(index=METHODS, columns=list(datasets), dtype=float)
    timing = []
    completed = 0
    for name, _ds in datasets.items():
        for method in METHODS:
            parts = []
            for i in range(5):
                path = fold_path(output, name, method, i)
                if path.exists():
                    part = torch.load(path, map_location="cpu", weights_only=False)
                    parts.append(part)
                    timing.append({"dataset": name, "method": method, "fold": i, "seconds": part["seconds"]})
            completed += len(parts)
            if len(parts) == 5:
                _, score = get_qini_curve(rct_treatments=np.concatenate([p["t"] for p in parts]),
                                         rct_outcomes=np.concatenate([p["y"] for p in parts]),
                                         estimated_cate=np.concatenate([p["tau"] for p in parts]), normalize=True)
                if not np.isfinite(score):
                    raise ValueError(f"Nonfinite Qini for {name}, {method}")
                raw.loc[method, name] = float(score)
    raw.to_csv(output / "qini_raw.csv")
    pd.DataFrame(timing).to_csv(output / "timing_all_folds.csv", index=False)
    if completed == 60:
        if (raw.max() <= 0).any():
            raise ValueError("Cannot normalize by a nonpositive maximum.")
        normalized = raw / raw.max()
        normalized.to_csv(output / "qini_normalized.csv")
        comp = pd.DataFrame({"ours": normalized["X5 RCT"], "paper_table7": pd.Series(PAPER_FULL)})
        comp["diff"] = comp["ours"] - comp["paper_table7"]
        comp.to_csv(output / "x5_full_vs_paper.csv")
        print("\nRaw pooled Qini:\n" + raw.to_string(float_format=lambda v: f"{v:.5f}"), flush=True)
        print("\nQini divided by best method:\n" + normalized.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)
        print("\nFull X5 vs Table 7:\n" + comp.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)
    atomic_json(output / "status.json", {"updated_utc": datetime.now(timezone.utc).isoformat(),
                                        "completed_folds": completed, "total_folds": 60,
                                        "complete": completed == 60})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT / "CausalPFN")
    parser.add_argument("--data", type=Path, default=ROOT / "tmp/causalpfn-x5/data")
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/causalpfn-x5/results")
    parser.add_argument("--weights", type=Path, default=ROOT / "hillstrom-causalpfn/models/causalpfn_v0.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    for name in ("repo", "data", "output", "weights"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    if git(args.repo, "rev-parse", "HEAD") != COMMIT or git(args.repo, "diff", "HEAD", "--", "src", "benchmarks"):
        raise ValueError(f"Requires unmodified official source at {COMMIT}")
    for name, expected in DATA_HASHES.items():
        if digest_file(args.data / name, "md5") != expected:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    if digest_file(args.weights) != WEIGHT_HASH:
        raise ValueError("Model checkpoint checksum mismatch.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    versions = {name: importlib.metadata.version(name) for name in [
        "torch", "numpy", "pandas", "scipy", "scikit-learn", "econml", "faiss-cpu", "FLAML", "scikit-uplift"]}
    expected_versions = {"torch": "2.3.1+cu121", "numpy": "1.26.4", "scikit-learn": "1.5.2", "econml": "0.15.1", "faiss-cpu": "1.9.0"}
    for name, expected in expected_versions.items():
        if versions[name] != expected:
            raise ValueError(f"Pinned environment requires {name}=={expected}, got {versions[name]}")
    sys.path.insert(0, str(args.repo / "src"))
    causalpfn = importlib.import_module("causalpfn")
    if not Path(causalpfn.__file__).resolve().is_relative_to(args.repo / "src"):
        raise RuntimeError("Imported causalpfn from the wrong checkout.")
    from causalpfn.evaluation import get_qini_curve
    print(f"Device: {args.device}; GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    datasets, audits = load_datasets(args)
    package("x5_benchmarks.baselines", args.repo / "benchmarks/baselines")
    load_source("x5_benchmarks.baselines.base", args.repo / "benchmarks/baselines/base.py")
    econml = load_source("x5_benchmarks.baselines.econml", args.repo / "benchmarks/baselines/econml.py")
    baselines = {name: getattr(econml, cls)(hpo=False) for name, cls in zip(METHODS[1:], [
        "TLearnerBaseline", "SLearnerBaseline", "XLearnerBaseline", "DALearnerBaseline", "ForestDRLearnerBaseline"], strict=False)}
    config = {"runner_sha256": digest_file(__file__), "commit": COMMIT, "weights_sha256": WEIGHT_HASH,
              "data_md5": DATA_HASHES, "seed": SEED, "n_folds": 5, "max_context_length": 50_000,
              "max_query_length": 4096, "num_neighbours": 1024, "methods": METHODS,
              "dataset_order": list(datasets), "dataset_audits": audits, "versions": versions,
              "python": platform.python_version(), "device": args.device,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "protocol": "X5-only; notebook task order; fresh RNG; omitted datasets not replayed"}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = args.output / "run_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
            raise ValueError("Output directory belongs to a different run/configuration.")
    else:
        atomic_json(manifest, {"fingerprint": fingerprint, "config": config,
                               "started_utc": datetime.now(timezone.utc).isoformat()})
    if args.prepare_only:
        print("Preparation and input checks complete.", flush=True)
        return
    # Imports can consume randomness; initialize immediately before the fixed task list.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for index, (name, method, fold) in enumerate(tasks(datasets)):
        ds = datasets[name]
        qd = ds[fold]
        path = fold_path(args.output, name, method, fold)
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["fingerprint"] != fingerprint or saved["task"] != (name, method, fold):
                raise ValueError(f"Checkpoint identity/configuration mismatch: {path}")
            np.testing.assert_array_equal(saved["t"], qd.t_test)
            np.testing.assert_array_equal(saved["y"], qd.y_test)
            if saved["tau"].shape != qd.y_test.shape or not np.isfinite(saved["tau"]).all():
                raise ValueError(f"Invalid saved predictions: {path}")
            restore_rng(saved["rng_after"])
            print(f"[{index + 1}/60] Verified cached {name} / {method} / fold {fold + 1}", flush=True)
            continue
        print(f"[{index + 1}/60] {name} / {method} / fold {fold + 1} ...", flush=True)
        before = capture_rng()
        started = time.perf_counter()
        if method == "CausalPFN":
            estimator = causalpfn.CATEEstimator(device=args.device, model_path=str(args.weights), max_context_length=50_000)
            estimator.fit(X=qd.X_train, y=qd.y_train, t=qd.t_train)
            tau = estimator.estimate_cate(X=qd.X_test)
            del estimator
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        else:
            tau = baselines[method].estimate_cate(X_train=qd.X_train, t_train=qd.t_train,
                                                 y_train=qd.y_train, X_test=qd.X_test)
        if isinstance(tau, torch.Tensor):
            tau = tau.detach().cpu().numpy()
        tau = np.asarray(tau).reshape(-1)
        if tau.shape != qd.y_test.shape or not np.isfinite(tau).all():
            raise ValueError("Prediction length/finiteness check failed.")
        after = capture_rng()
        seconds = time.perf_counter() - started
        payload = {"fingerprint": fingerprint, "task": (name, method, fold), "tau": tau,
                   "t": qd.t_test, "y": qd.y_test, "test_indices": ds.all_fold_test_idx[fold],
                   "seconds": seconds, "rng_before": before, "rng_after": after}
        temp = path.with_suffix(".pt.tmp")
        torch.save(payload, temp)
        os.replace(temp, path)
        summarize(args.output, datasets, get_qini_curve)
        restore_rng(after)
        gc.collect()
        print(f"    saved in {seconds:.1f}s", flush=True)
    summarize(args.output, datasets, get_qini_curve)
    print(f"\nAll outputs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
