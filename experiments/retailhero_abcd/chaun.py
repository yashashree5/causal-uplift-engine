"""Fit the five-seed X5 CHAUN extension, lock predictions, and score the grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import run as x5  # Set numerical-library thread limits before loading NumPy and torch.

# isort: split
import numpy as np
import torch
from chaun_model import CHAUNPaper
from filelock import FileLock

CPU_SEEDS = (82718, 20261123, 20261124, 20261125, 20261126)
CONFIGS = (*x5.DESIGN["core_configurations"], *x5.DESIGN["formula_controls"])
REACHES = (0.10, 0.20, 0.30, 0.50)
OUT = x5.ROOT / "outputs/retailhero_chaun"
REPORT = x5.REPORT / "chaun"
SOURCE = x5.HERE / "chaun_model.py"
BASE = x5.OUT / "full"


def preflight():
    data = x5.cohort("full")
    reference = x5.read(BASE / "models/ptonet_20261123_ABCD/complete.json")["identity"]
    roster = {p: x5.id_hash(data[p]["id"]) for p in x5.PARTS}
    if roster != reference["roster"]:
        raise ValueError("The customer splits differ from the ABCD grid")
    for component in "ABC":
        _, digest = x5.component_bank("full", data, component)
        if digest != reference["features"][component]:
            raise ValueError(f"Changed frozen {component} bank")
    x5.formula_rules()
    sources = [
        SOURCE,
        x5.HERE / "run.py",
        x5.HERE / "configurations.py",
        x5.HERE / "design.json",
        x5.ROOT / x5.DESIGN["formula_source"],
    ]
    baseline_lock = BASE / "policies_locked.json"
    x5.checked(baseline_lock, x5.read(x5.REPORT / "results.json")["lock_sha256"])
    registration = dict(
        seeds=list(CPU_SEEDS),
        configurations=list(CONFIGS),
        reaches=list(REACHES),
        selection_reach=0.10,
        width=64,
        optimizer="Adam",
        lr=0.001,
        weight_decay=0.0001,
        batch=256,
        epochs=50,
        patience=10,
        roster=roster,
        features=reference["features"],
        sources={str(p): x5.sha(p) for p in [*sources, Path(__file__)]},
        archived_lock=x5.sha(baseline_lock),
        torch=torch.__version__,
        device="cpu",
        contrasts=[
            ["ABCD", "Original"],
            ["D", "Original"],
            ["ABCD", "ABC"],
            ["validation_selected", "causalpfn_Original"],
        ],
        bootstrap_replicates=5000,
    )
    path = OUT / "design.json"
    if path.exists() and x5.read(path) != registration:
        raise ValueError("Existing output was produced with a different design or source")
    if not path.exists():
        x5.write(path, registration)
    return data


def tensors(bank):
    train = bank["train"].astype(np.float64)
    center, spread = train.mean(0), train.std(0) + 1e-6
    return transform(bank, center, spread), center, spread


def transform(bank, center, spread):
    return {
        part: torch.from_numpy(np.ascontiguousarray((x - center) / spread, dtype=np.float32)).clamp_(-5, 5)
        for part, x in bank.items()
    }


@torch.inference_mode()
def predict(model, x):
    model.eval()
    scores = []
    for chunk in x.split(512):
        logits, _, _ = model(chunk)
        mu0, mu1 = torch.sigmoid(logits[:, 0]), torch.sigmoid(logits[:, 1])
        scores.append(mu1 - mu0)
    return torch.cat(scores).numpy()


def cell(config, seed):
    return OUT / "models" / f"chaun_{seed}_{config}"


def verified_record(config, seed):
    folder = cell(config, seed)
    record = x5.read(folder / "complete.json")
    if (record["config"], record["seed"], record["design"]) != (config, seed, x5.sha(OUT / "design.json")):
        raise ValueError(f"Stale or mismatched fit in {folder}")
    for filename, digest in record["files"].items():
        x5.checked(folder / filename, digest)
    return record


def fit(config, seed, bank, x, center, spread, data):
    folder = cell(config, seed)
    if (folder / "complete.json").exists():
        verified_record(config, seed)
        return
    start = perf_counter()
    torch.manual_seed(seed)
    model = CHAUNPaper(x["train"].shape[1], 64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    generator = torch.Generator().manual_seed(seed)
    t, y = (torch.as_tensor(data["train"][k], dtype=torch.float32) for k in ("t", "y"))
    valid = data["validation"]
    trace = []
    best_value, best_epoch = -np.inf, 0
    for epoch in range(1, 51):
        model.train()
        for batch in torch.randperm(len(t), generator=generator).split(256):
            optimizer.zero_grad(set_to_none=True)
            logits, prop, _ = model(x["train"][batch])
            loss = model.criterion(logits, prop, t[batch], y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for {config} {seed} epoch {epoch}")
            loss.backward()
            optimizer.step()
        scores = predict(model, x["validation"])
        value = x5.policy_value(scores, valid["id"], valid["t"], valid["y"], 0.10)
        trace.append(value)
        if value > best_value:
            best_value, best_epoch = value, epoch
            winner = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 10:
            break
    model.load_state_dict(winner)
    parts = ("validation", "test")
    scores = {p: predict(model, x[p]) for p in parts}
    state_path = folder / "state.npz"
    x5.save(state_path, center=center, spread=spread, **{k: v.numpy() for k, v in winner.items()})
    replay = CHAUNPaper(x["train"].shape[1], 64)
    with np.load(state_path, allow_pickle=False) as archive:
        replay.load_state_dict({k: torch.from_numpy(archive[k]) for k in winner})
        replay_x = transform({p: bank[p] for p in parts}, archive["center"], archive["spread"])
    for p in parts:
        np.testing.assert_array_equal(scores[p], predict(replay, replay_x[p]))
        x5.rank_policy(scores[p], data[p]["id"])
    assert x5.policy_value(scores["validation"], valid["id"], valid["t"], valid["y"], 0.10) == best_value
    x5.save(folder / "predictions.npz", **scores, **{"id_" + p: data[p]["id"] for p in parts})
    elapsed = perf_counter() - start
    x5.write(
        folder / "complete.json",
        dict(
            config=config,
            seed=seed,
            design=x5.sha(OUT / "design.json"),
            validation_value=best_value,
            best_epoch=best_epoch,
            validation_trace=trace,
            runtime_seconds=elapsed,
            input_width=x["train"].shape[1],
            files={name: x5.sha(folder / name) for name in ("state.npz", "predictions.npz")},
        ),
    )
    print(f"{config} {seed}: validation {best_value:.2f}, epoch {best_epoch}, {elapsed:.1f}s", flush=True)


def fit_config(job):
    config, seeds = job
    torch.set_num_threads(1)
    data = x5.cohort("full")
    bank, _ = x5.bank_for("full", data, config)
    x, center, spread = tensors(bank)
    for seed in seeds:
        fit(config, seed, bank, x, center, spread, data)


def lock(data):
    ids = data["test"]["id"]
    valid = data["validation"]
    records, matrices, manifests = {}, {}, {}
    for config in CONFIGS:
        rows, predictions = [], []
        for seed in CPU_SEEDS:
            record = verified_record(config, seed)
            folder = cell(config, seed)
            manifests[folder.name] = x5.sha(folder / "complete.json")
            with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["id_test"], ids)
                np.testing.assert_array_equal(archive["id_validation"], valid["id"])
                value = x5.policy_value(archive["validation"], valid["id"], valid["t"], valid["y"], 0.10)
                assert value == record["validation_value"]
                x5.rank_policy(archive["test"], ids)
                predictions.append(archive["test"])
            rows.append(record)
        records[config], matrices[config] = rows, np.stack(predictions)
    order = sorted(
        x5.DESIGN["core_configurations"],
        key=lambda c: (
            -np.mean([r["validation_value"] for r in records[c]]),
            0 if c == "Original" else len(c),
            CONFIGS.index(c),
        ),
    )
    baseline = BASE / "locked_predictions.npz"
    x5.checked(baseline, x5.read(BASE / "policies_locked.json")["predictions_sha256"])
    with np.load(baseline, allow_pickle=False) as archived:
        np.testing.assert_array_equal(archived["row_id"], ids)
        matrices["causalpfn_Original"] = archived["causalpfn_Original"]
    marker = OUT / "policies_locked.json"
    archive = OUT / "locked_predictions.npz"
    identity = dict(
        design=x5.sha(OUT / "design.json"),
        manifests=manifests,
        validation_order=order,
        archived_baseline=x5.sha(baseline),
        ids=x5.id_hash(ids),
    )
    if marker.exists():
        locked = x5.read(marker)
        if locked["identity"] != identity:
            raise ValueError("Completed fits differ from the locked policies")
        x5.checked(archive, locked["predictions_sha256"])
    else:
        x5.save(archive, row_id=ids, **matrices)
        x5.write(marker, dict(identity=identity, predictions_sha256=x5.sha(archive)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true", help="Only run Original with seed 82718")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with FileLock(OUT / "study.lock", timeout=0):
        data = preflight()
        fit_config(("Original", CPU_SEEDS[:1]))
        if args.pilot:
            return
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fit_config, [(config, CPU_SEEDS) for config in CONFIGS]))
        records = lock(data)
        from chaun_evaluate import evaluate

        evaluate(records)


if __name__ == "__main__":
    main()
