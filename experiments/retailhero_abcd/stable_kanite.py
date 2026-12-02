"""Fit KANITE in the stable X5 study's design: the same folds, seeds, configurations and checkpoint rule.

PTONet and CHAUN were refit in ``stable_hosts.py`` and ``stable_confirm.py``. This script gives KANITE the same
treatment so the three trained hosts can be compared on equal terms:

* the five outer folds of the corrected grid, and the confirmation inputs whose test part is the 40,008 test
  customers;
* all 16 configurations and the same ten training seeds;
* the stable checkpoint rule: train up to 50 epochs and keep the epoch with the lowest tune-split value of the
  host's own training loss, with patience 10. The loss is KANITE's objective, squared error plus 0.1 times the
  squared MMD between the two arms' representations.

KANITE keeps the optimizer, batch size, input scaling and architecture of its earlier study (``kanite.py``). Only
the checkpoint rule changes: that study chose the epoch by 30% tune yield.

Fits go to their own run folder with the stable study's layout, because the stable study's scripts count and
verify every fit under ``outputs/retailhero_stable_oof``. No test outcome is read here: the confirmation inputs
hold none.

    python experiments/retailhero_abcd/stable_kanite.py --pilot
    python experiments/retailhero_abcd/stable_kanite.py
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import perf_counter

import corrected_hosts as primary
import run as x5  # Set numerical-library thread limits before importing torch.

# isort: split
import numpy as np
import stable_confirm as confirm
import stable_hosts as stable
import torch
from chaun_config import CORE
from filelock import FileLock
from kanite_model import KaniteMMD, SplineLayer, objective

HOST = "KANITE"
OUT = x5.ROOT / "outputs/retailhero_stable_kanite"
CONFIRM_INPUTS = stable.OUT / "confirm/inputs"
RULE = dict(
    criterion=stable.RULE["criterion"], max_epochs=stable.RULE["max_epochs"], patience=stable.RULE["patience"],
    KANITE=dict(lr=0.003, batch=8192, optimizer="Adam", mmd_weight=0.1,
                architecture="inputs -> 16 -> 8 -> two sigmoid spline heads",
                preprocessing="train mean and SD, tanh(z / 2)", tune_loss="objective on the whole tune split"),
    diagnostic_reaches=stable.RULE["diagnostic_reaches"],
)
SOURCES = (Path(__file__), x5.HERE / "kanite_model.py", x5.HERE / "run.py")


def encode(bank):
    """Scale with training statistics and expand every input on the fixed spline grid of KANITE's first layer."""
    center = bank["train"].mean(0, dtype=np.float64)
    spread = bank["train"].std(0, dtype=np.float64) + 1e-6
    grid = SplineLayer(len(center), 1)
    with torch.no_grad():
        basis = {part: grid.basis(torch.from_numpy(np.tanh((values - center) / (2 * spread)).astype(np.float32)))
                 for part, values in bank.items()}
    return basis, center, spread


@torch.inference_mode()
def predict(model, basis):
    probability, _ = model(basis)
    return (probability[:, 1] - probability[:, 0]).numpy()


@torch.no_grad()
def tune_loss(model, basis, t, y):
    model.eval()
    probabilities, representation = model(basis)
    loss = objective(probabilities, representation, t, y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite KANITE tune loss")
    return float(loss)


def train(seed, basis, center, spread, data):
    """Fit one KANITE model with the stable rule; return scores for the tune and scoring parts plus a record."""
    started = perf_counter()
    settings = RULE[HOST]
    t, y = (torch.as_tensor(data["train"][k], dtype=torch.float32) for k in ("t", "y"))
    tune = data["validation"]
    tune_t, tune_y = (torch.as_tensor(tune[k], dtype=torch.float32) for k in ("t", "y"))
    torch.manual_seed(seed)
    model = KaniteMMD(len(center))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, losses, yields = np.inf, 0, [], []
    for epoch in range(1, RULE["max_epochs"] + 1):
        model.train()
        for batch in torch.randperm(len(t), generator=generator).split(settings["batch"]):
            optimizer.zero_grad(set_to_none=True)
            probabilities, representation = model(basis["train"][batch])
            loss = objective(probabilities, representation, t[batch], y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite KANITE loss for seed {seed} epoch {epoch}")
            loss.backward()
            optimizer.step()
        value = tune_loss(model, basis["validation"], tune_t, tune_y)
        losses.append(value)
        score = predict(model, basis["validation"])
        yields.append([x5.policy_value(score, tune["id"], tune["t"], tune["y"], r)
                       for r in RULE["diagnostic_reaches"]])
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            winner = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= RULE["patience"]:
            break
    model.load_state_dict(winner)
    scores = {part: predict(model, basis[part]) for part in ("validation", "test")}
    for part in scores:
        x5.rank_policy(scores[part], data[part]["id"])
    state = dict(center=center, spread=spread, **{k: v.numpy() for k, v in winner.items()})
    record = dict(best_epoch=best_epoch, epochs_run=len(losses), best_tune_loss=best_loss,
                  tune_loss_trace=losses, tune_yield_trace=yields, runtime_seconds=perf_counter() - started)
    return scores, state, record


def fit_job(job):
    out, inputs, fold, config, seeds = job
    if fold is None:
        data, bank, paths = confirm.load_confirm(CONFIRM_INPUTS, config)
        paths = {"split": CONFIRM_INPUTS / "split.npz", **paths}
        stage, models, label = dict(stage="confirm"), out / "confirm/models", "Confirm"
    else:
        paths = primary.input_paths(inputs, fold, config)
        data, bank = primary.load_inputs(paths, fold, config)
        stage, models, label = dict(stage="oof", fold=fold), out / "folds" / str(fold) / "models", f"Fold {fold}"
    identity = dict(**stage, host=HOST, config=config, rule=RULE, torch=str(torch.__version__),
                    inputs={name: x5.sha(path) for name, path in paths.items()},
                    sources={p.name: x5.sha(p) for p in SOURCES})
    basis, center, spread = encode(bank)
    for seed in seeds:
        folder = models / f"{HOST.lower()}_{seed}_{config}"
        with FileLock(str(folder) + ".lock"):
            if (folder / "complete.json").exists():
                stable.write_fit(folder, None, None, None, data, identity, seed)
                continue
            scores, state, record = train(seed, basis, center, spread, data)
            stable.write_fit(folder, scores, state, record, data, identity, seed)
        print(f"{label} {HOST} {config} seed {seed}: epoch {record['best_epoch']}/{record['epochs_run']}, "
              f"{record['runtime_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--inputs", type=Path, default=stable.INPUTS)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--stage", choices=["oof", "confirm", "all"], default="all")
    parser.add_argument("--pilot", action="store_true",
                        help="Fit Original and ABCD with the first seed in fold 0 and on the confirmation inputs")
    args = parser.parse_args()
    out, inputs = args.out.resolve(), args.inputs.resolve()
    out.mkdir(parents=True, exist_ok=True)
    design = dict(rule=RULE, seeds=list(stable.ALL_SEEDS), folds=list(stable.FOLDS), hosts=[HOST],
                  configurations=list(CORE), inputs_design_sha256=x5.sha(inputs / "inputs/design.json"),
                  confirm_split_sha256=x5.sha(CONFIRM_INPUTS / "split.npz"))
    path = out / "design.json"
    if path.exists() and x5.read(path) != design:
        raise ValueError("Existing stable KANITE run has a different design")
    x5.write(path, design)
    configs, seeds = (("Original", "ABCD"), stable.ALL_SEEDS[:1]) if args.pilot else (CORE, stable.ALL_SEEDS)
    folds = [0] if args.pilot else list(stable.FOLDS)
    jobs = []
    if args.stage in ("confirm", "all"):  # The confirmation jobs are the largest, so they start first.
        jobs += [(out, inputs, None, config, seeds) for config in configs]
    if args.stage in ("oof", "all"):
        jobs += [(out, inputs, fold, config, seeds) for config in configs for fold in folds]
    with FileLock(str(out / "hosts.lock"), timeout=0):
        with ProcessPoolExecutor(max_workers=args.workers, initializer=stable.init_worker) as pool:
            active = {pool.submit(fit_job, job) for job in jobs}
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
    print(f"Completed {len(jobs)} stable {HOST} jobs", flush=True)


if __name__ == "__main__":
    main()
