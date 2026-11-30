"""Train all sixteen X5 KANITE policies and lock their scores before evaluation."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import run as x5

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from filelock import FileLock
from kanite_model import KaniteMMD, objective

OUT = x5.ROOT / "outputs/retailhero_kanite"
REPORT = x5.REPORT / "kanite"
CORE = x5.DESIGN["core_configurations"]
SEEDS = x5.DESIGN["host_seeds"]["ptonet"]
PRIMARY = x5.DESIGN["primary_reach"]
BATCH = 8192
EPOCHS = 32
PATIENCE = 7


def register(root, data, feature_hashes, device):
    full = root / "retailhero_abcd/full"
    baseline = x5.read(full / "models/ptonet_20261123_ABCD/complete.json")["identity"]
    roster = {p: x5.id_hash(data[p]["id"]) for p in x5.PARTS}
    if roster != baseline["roster"] or feature_hashes != baseline["features"]:
        raise ValueError("KANITE inputs differ from the archived full-cohort ABCD inputs")
    study = x5.read(x5.REPORT / "results.json")
    x5.checked(full / "policies_locked.json", study["lock_sha256"])
    x5.formula_rules()
    design = dict(
        model="KANITE-MMD for binary purchase",
        configs=CORE,
        seeds=SEEDS,
        primary=PRIMARY,
        reaches=[0.1, 0.2, 0.3, 0.5],
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH,
        optimizer="Adam, lr=0.003",
        architecture="inputs -> 16 -> 8 -> two sigmoid spline heads",
        preprocessing="train mean and SD, tanh(z / 2)",
        kernel="(1 + dot / width)^2",
        mmd_weight=0.1,
        selection="highest validation buyers/1000 at 30%, earliest tied epoch",
        torch=str(torch.__version__),
        device=str(device),
        hardware=(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
        lock_sha256=study["lock_sha256"],
        labels_sha256=study["labels_sha256"],
        prepared_sha256=x5.sha(root / "retailhero_removal/prepared.npz"),
        features=feature_hashes,
        roster=roster,
        sources={
            p: x5.sha(x5.HERE / p)
            for p in (
                "kanite.py",
                "kanite_model.py",
                "configurations.py",
                "run.py",
                "design.json",
                "programs.json",
            )
        },
    )
    path = OUT / "design.json"
    if path.exists() and x5.read(path) != design:
        raise ValueError("Existing KANITE run has a different design")
    if not path.exists():
        x5.write(path, design)
    return x5.sha(path)


@torch.no_grad()
def encode(bank, layer, center, spread, device):
    result = {}
    for part, values in bank.items():
        scaled = np.tanh((values - center) / (2 * spread)).astype(np.float32)
        x = torch.from_numpy(scaled).to(device)
        result[part] = torch.cat([layer.basis(chunk) for chunk in x.split(BATCH)])
    return result


@torch.inference_mode()
def predict(model, basis):
    parts = []
    for chunk in basis.split(BATCH):
        probability, _ = model(chunk)
        parts.append(probability[:, 1] - probability[:, 0])
    return torch.cat(parts).cpu().numpy()


def fit(config, seed, width, basis, data, center, spread, device, signature):
    folder = OUT / "models" / f"{config}_{seed}"
    marker = folder / "complete.json"
    if marker.exists():
        result = x5.read(marker)
        if (result["design"], result["config"], result["seed"]) != (signature, config, seed):
            raise ValueError(f"Incompatible completed fit in {folder}")
        for name, digest in result["files"].items():
            x5.checked(folder / name, digest)
        return result

    start = perf_counter()
    torch.manual_seed(seed)
    model = KaniteMMD(width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    rng = torch.Generator(device=device).manual_seed(seed)
    t, y = [torch.as_tensor(data["train"][key], dtype=torch.float32, device=device) for key in ("t", "y")]
    valid = data["validation"]
    best, best_epoch, trace = -np.inf, 0, []
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for index in torch.randperm(len(y), generator=rng, device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            probabilities, representation = model(basis["train"][index])
            loss = objective(probabilities, representation, t[index], y[index])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        if not torch.stack(losses).isfinite().all().item():
            raise FloatingPointError(f"Nonfinite loss in {folder} at epoch {epoch}")
        scores = predict(model, basis["validation"])
        value = x5.policy_value(scores, valid["id"], valid["t"], valid["y"], PRIMARY)
        trace.append(value)
        if value > best:
            best, best_epoch = value, epoch
            winner = {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    x5.save(folder / "state.npz", center=center, spread=spread, **{k: v.numpy() for k, v in winner.items()})
    with np.load(folder / "state.npz", allow_pickle=False) as state:
        model.load_state_dict({k: torch.from_numpy(state[k]) for k in winner})
    scores = {p: predict(model, basis[p]) for p in ("validation", "test")}
    if x5.policy_value(scores["validation"], valid["id"], valid["t"], valid["y"], PRIMARY) != best:
        raise ValueError("Checkpoint replay changed the validation policy")
    x5.rank_policy(scores["test"], data["test"]["id"])
    x5.save(folder / "scores.npz", **scores, **{"id_" + p: data[p]["id"] for p in scores})
    record = dict(
        config=config,
        seed=seed,
        width=width,
        design=signature,
        epoch=best_epoch,
        validation=best,
        trace=trace,
        seconds=perf_counter() - start,
        files={name: x5.sha(folder / name) for name in ("state.npz", "scores.npz")},
    )
    x5.write(marker, record)
    print(f"{config} seed {seed}: epoch {best_epoch}/{epoch}, {record['seconds']:.1f}s", flush=True)
    return record


def train(root, device):
    data = x5.cohort(
        "full",
        prepared=root / "retailhero_removal/prepared.npz",
        roster_path=root / "retailhero_followup_v2/roster.npz",
    )
    components, hashes = {}, {}
    for component in "ABC":
        components[component], hashes[component] = x5.component_bank(
            "full", data, component, bank_root=root / "retailhero_abcd"
        )
    signature = register(root, data, hashes, device)
    baseline = {p: data[p]["x"] for p in x5.PARTS}
    all_scores, validation, manifests = {}, {}, {}
    for config in CORE:
        bank = x5.assemble_configuration(config, baseline, components)
        center = bank["train"].mean(0, dtype=np.float64)
        spread = bank["train"].std(0, dtype=np.float64) + 1e-6
        width = len(center)
        basis = encode(bank, KaniteMMD(width).input_layer.to(device), center, spread, device)
        records, scores = [], []
        for seed in SEEDS:
            record = fit(config, seed, width, basis, data, center, spread, device, signature)
            folder = OUT / "models" / f"{config}_{seed}"
            manifests[folder.name] = x5.sha(folder / "complete.json")
            with np.load(folder / "scores.npz", allow_pickle=False) as values:
                for part in ("test", "validation"):
                    np.testing.assert_array_equal(data[part]["id"], values["id_" + part])
                val = data["validation"]
                if (
                    x5.policy_value(values["validation"], val["id"], val["t"], val["y"], PRIMARY)
                    != record["validation"]
                ):
                    raise ValueError("Validation record disagrees with saved scores")
                x5.rank_policy(values["test"], data["test"]["id"])
                scores.append(values["test"])
            records.append(record["validation"])
        all_scores[config] = np.stack(scores)
        validation[config] = np.mean(records)
        del basis
    order = sorted(CORE, key=lambda c: (-validation[c], len(x5.selected_components(c)), CORE.index(c)))
    identity = dict(design=signature, fits=manifests, validation_order=order, validation=validation)
    marker, archive = OUT / "lock.json", OUT / "locked_predictions.npz"
    if marker.exists():
        previous = x5.read(marker)
        if identity != previous["identity"]:
            raise ValueError("Fit identities or validation selection changed after lock")
        x5.checked(archive, previous["archive"])
    else:
        x5.save(archive, id=data["test"]["id"], **all_scores)
        x5.write(marker, dict(identity=identity, archive=x5.sha(archive)))
    print(f"Locked {len(manifests)} policies. Validation selected {order[0]}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=x5.ROOT / "outputs",
        help="Private outputs directory containing the archived X5 inputs",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / "study.lock", timeout=0):
        train(args.inputs.resolve(), torch.device(args.device))


if __name__ == "__main__":
    main()
