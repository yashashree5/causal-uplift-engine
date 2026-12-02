"""Fit the frozen X5 Qwen3 8B feature and audit adapter sample-size sensitivity locally."""

import argparse
import gc
import os
from pathlib import Path
from time import perf_counter, sleep

from run import ROOT, checked, id_hash, read, save, sha, write

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from filelock import FileLock
from sklearn.model_selection import train_test_split

import qwen
import qwen_recipe as recipe

SOURCE = ROOT.parent / "causal-uplift-engine/outputs"
OUT = ROOT / "outputs/retailhero_corrected_oof"
TOKEN_HASH = "ef8125052c18b0553cbf6088a62cf774f740f63bc3501d2d9816147ebbe7e8bb"
FIT_SEED = 62081
REFERENCE = "reference8192"
SMALL_SEEDS = (60231, 60232, 60233)
REACHES = (0.10, 0.30)


def sample(indices, arms, count, seed):
    fit, _ = train_test_split(indices, train_size=count, stratify=arms[indices], random_state=seed)
    return np.sort(fit)


def load_inputs(source, out):
    prepared = source / "retailhero_removal/prepared.npz"
    design = read(out / "inputs/design.json")
    checked(prepared, design["prepared_sha256"])
    checked(out / "inputs/roster.npz", design["roster_sha256"])
    with np.load(prepared) as data:
        groups = [data["train_index"], data["validation_index"]]
        ix = np.concatenate(groups)
        ids, t, y = [data[k][ix] for k in ("client_id", "t", "y")]
    train_size = len(groups[0])
    train = np.arange(train_size)
    audit = sample(np.arange(train_size, len(ids)), t, 8192, 60230)
    reserve = sample(train, t, 8192, 60229)
    host = np.setdiff1d(train, reserve)
    with np.load(out / "inputs/roster.npz") as roster:
        np.testing.assert_array_equal(roster["reserved_id"], ids[reserve])
        np.testing.assert_array_equal(roster["id"], ids[host])
    token_path = source / "retailhero_abcd/full/features/C/tokens.npz"
    checked(token_path, TOKEN_HASH)
    tokens = qwen.TokenBank(token_path)
    np.testing.assert_array_equal(tokens.ids[:len(ids)], ids)
    fits = {REFERENCE: reserve}
    for i, seed in enumerate(SMALL_SEEDS, start=1):
        fits[f"small2048_{i}"] = sample(reserve, t, 2048, seed)
    signature = {
        "model": recipe.CHECKPOINT["sha256"], "recipe": sha(Path(recipe.__file__)),
        "adapter_method": sha(Path(qwen.__file__)), "tokens": TOKEN_HASH,
        "train_data": design["prepared_sha256"], "fit_seed": FIT_SEED,
        "audit_id_hash": id_hash(ids[audit]), "host_id_hash": id_hash(ids[host]),
        "fit_id_hashes": {key: id_hash(ids[rows]) for key, rows in fits.items()},
    }
    return tokens, ids, t, y, train_size, host, audit, fits, signature


def score_rows(body, head, tokens, rows, folder, identity):
    """Score both treatment scenarios once, with restartable length-sorted chunks."""
    folder.mkdir(parents=True, exist_ok=True)
    order = np.argsort(np.maximum(tokens.length[2 * rows], tokens.length[2 * rows + 1]), kind="stable")
    scores = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), qwen.CHUNK):
        pos = order[start : start + qwen.CHUNK]
        customers = rows[pos]
        path = folder / f"chunk_{start:06d}.npz"
        marker = path.with_suffix(".json")
        if marker.exists():
            meta = read(marker)
            if meta["identity"] != identity:
                raise ValueError(f"Incompatible score cache in {folder}")
            checked(path, meta["sha256"])
            with np.load(path) as chunk:
                np.testing.assert_array_equal(chunk["id"], tokens.ids[customers])
                scores[pos] = chunk["score"]
            continue
        begin = perf_counter()
        prompts = (2 * customers[:, None] + np.arange(2)).ravel()
        logits = recipe.infer(body, head, tokens, prompts, tokens.pad_id).reshape(-1, 2)
        probabilities = recipe.probabilities(logits)
        scores[pos] = (probabilities[:, 1] - probabilities[:, 0]).astype(np.float32)
        save(path, id=tokens.ids[customers], score=scores[pos])
        write(marker, dict(identity=identity, rows=len(pos), seconds=perf_counter()-begin, sha256=sha(path)))
        print(folder.name, start + len(pos), "/", len(rows), flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Qwen scores")
    return scores


def score_audit(ids, treatment, outcome, scores):
    """Use the same treatment-stratified customer draws to evaluate each frozen ranking."""
    names = list(scores)
    rank = np.stack([np.lexsort((ids, -scores[name])) for name in names])
    rng = np.random.default_rng(60234)
    arms = [np.flatnonzero(treatment == arm) for arm in (0, 1)]
    cutoffs = [round(r * len(ids)) for r in REACHES]
    nrep = 2000
    # The first column is the observed point estimate, then the bootstrap replicates.
    yields = np.empty((len(names), 1 + nrep, len(cutoffs)))
    overlaps = np.empty_like(yields)
    for b in range(nrep + 1):
        counts = np.ones(len(ids), dtype=int)
        if b:
            for arm in arms:
                counts[arm] = np.bincount(rng.integers(len(arm), size=len(arm)), minlength=len(arm))
        sorted_counts = counts[rank]
        prev = np.cumsum(sorted_counts, axis=1) - sorted_counts
        for j, k in enumerate(cutoffs):
            weights = np.minimum(sorted_counts, np.maximum(k - prev, 0))
            ref_weights = np.empty(len(ids), dtype=int)
            ref_weights[rank[0]] = weights[0]
            overlaps[:, b, j] = np.minimum(weights, ref_weights[rank]).sum(axis=1) / k
            arms_means = []
            for arm in (0, 1):
                arm_weights = weights * (treatment[rank] == arm)
                arms_means.append((arm_weights * outcome[rank]).sum(axis=1) / arm_weights.sum(axis=1))
            yields[:, b, j] = 1000 * (arms_means[1] - arms_means[0])
    rows = []
    for i, name in enumerate(names):
        for j, reach in enumerate(REACHES):
            delta = yields[i, :, j] - yields[0, :, j]
            rows.append(dict(adapter=name, reach=reach, yield_per_1000=yields[i, 0, j],
                             delta_vs_reference=delta[0], delta_ci95=np.quantile(delta[1:], [.025,.975]).tolist(),
                             overlap=overlaps[i, 0, j],
                             overlap_ci95=np.quantile(overlaps[i, 1:, j], [.025,.975]).tolist()))
    return dict(customers=len(ids), replicates=nrep, bootstrap_seed=60234, reference=REFERENCE, rows=rows)


def run(source, out, model_path, after_fold_features):
    folder = out / "qwen"
    folder.mkdir(parents=True, exist_ok=True)
    tokens, ids, t, y, n, host, audit, fits, signature = load_inputs(source, out)
    manifest = folder / "design.json"
    if manifest.exists() and read(manifest) != signature:
        raise ValueError("Frozen adapter experiment inputs changed")
    write(manifest, signature)
    save(folder / "samples.npz", audit_id=ids[audit], **{name: ids[rows] for name, rows in fits.items()})
    checked(model_path / "model.safetensors", recipe.CHECKPOINT["sha256"])
    audit_scores = {}
    if after_fold_features:
        print("Preflight passed; waiting for the short fold-local A/B GPU jobs", flush=True)
        expected = [out / "inputs" / f"fold_{i}" / f"{c}.npz" for i in range(5) for c in "AB"]
        deadline = perf_counter() + 20 * 60
        while not all(path.exists() for path in expected) and perf_counter() < deadline:
            sleep(10)
        # If a separate feature build stalled, the actual device lock still serializes work.
        print("Requesting shared GPU lock", flush=True)
    with FileLock(str(out / "features-gpu.lock")):
        torch.cuda.set_per_process_memory_fraction(10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        model, body, _, head = recipe.load(model_path)
        for name, fit in fits.items():
            dest = folder / name
            dest.mkdir(exist_ok=True)
            identity = dict(design=sha(manifest), fit_id_hash=id_hash(ids[fit]))
            print("Adapter", name, "training customers", len(fit), flush=True)
            wrapper, record = qwen.train_adapter(model, body, head, tokens, t[:n], y[:n],
                                                  fit, FIT_SEED, dest, identity)
            stamp = dict(**identity, adapter=sha(dest / "adapter/adapter_model.safetensors"))
            if name == REFERENCE:
                # Prioritize the feature bank so downstream CPU workers can start C configurations.
                scores = score_rows(body, head, tokens, host, dest / "host", stamp)
                full = np.full(n, np.nan, dtype=np.float32)
                full[host] = scores
                bank = out / "inputs/C.npz"
                save(bank, id=ids[:n], score=full)
                write(bank.with_suffix(".json"), dict(identity=stamp, sha256=sha(bank), host_rows=len(host)))
            scores = score_rows(body, head, tokens, audit, dest / "audit", stamp)
            audit_scores[name] = scores
            save(dest / "audit_scores.npz", id=ids[audit], score=scores)
            model = wrapper.unload()
            del wrapper
            gc.collect()
            torch.cuda.empty_cache()
    write(folder / "audit.json", score_audit(ids[audit], t[audit], y[audit], audit_scores))
    print("Qwen adapter comparison complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--model", type=Path, default=qwen.MODEL)
    parser.add_argument("--after-fold-features", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / "qwen-worker.lock"), timeout=0):
        run(args.source.resolve(), args.out.resolve(), args.model.resolve(), args.after_fold_features)
