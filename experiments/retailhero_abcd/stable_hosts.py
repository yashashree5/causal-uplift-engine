"""Refit the X5 grid with a steadier checkpoint rule.

The corrected study chose each checkpoint (and PTONet's learning rate) by the top-k purchase-rate difference on a
small tune split, which is noisy enough that many fits stopped at epoch 1-2. Here both hosts use one rule:

* one fixed learning rate per host (no learning-rate search on tune outcomes);
* train up to 50 epochs and keep the epoch with the lowest loss on the tune split, using the host's own training
  objective, with patience 10;
* the rule does not depend on SMS reach, so the same checkpoint serves every reach for both hosts.

Fold inputs, seeds and configurations are those of the corrected ten-seed grid. Outputs go to a new run folder.
"""

import argparse
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import corrected_hosts as primary
import run as x5  # Set numerical-library thread limits before importing torch.

# isort: split
import chaun
import hosts
import numpy as np
import torch
from chaun_config import CORE, SEEDS
from chaun_model import CHAUNPaper
from filelock import FileLock
from ten_seed_extension import NEW

ALL_SEEDS = (*SEEDS, *NEW)
HOSTS = ("PTONet", "CHAUN")
FOLDS = range(5)
INPUTS = x5.ROOT / "outputs/retailhero_corrected_oof"
OUT = x5.ROOT / "outputs/retailhero_stable_oof"
RULE = dict(
    criterion="lowest tune-split value of the host's own training loss",
    max_epochs=50, patience=10, loss_chunk=4096,
    PTONet=dict(lr=0.01, batch=512, optimizer="Adam"),
    CHAUN=dict(lr=0.001, weight_decay=0.0001, batch=256, optimizer="Adam", width=64),
    diagnostic_reaches=[0.1, 0.3],
)
DATA_FILES = ("predictions.npz", "state.npz")


def set_ptonet_source():
    """Use the same audited PTONet source file as the corrected study."""
    if not os.environ.get("X5_PTONET_SOURCE"):
        ref = x5.ROOT.parent / "tmp/research/three-host-puc-6c9f6083/models/PTONet.py"
        if ref.is_file():
            os.environ["X5_PTONET_SOURCE"] = str(ref)


def source_files(host):
    files = [Path(__file__), x5.HERE / "run.py"]
    if host == "PTONet":
        return [*files, x5.HERE / "hosts.py", hosts.ptonet_file()]
    return [*files, x5.HERE / "chaun.py", x5.HERE / "chaun_model.py"]


def scaled(bank):
    """Standardize with training statistics and clamp, as both hosts did in the corrected study."""
    train = bank["train"].astype(np.float64)
    center, spread = train.mean(0), train.std(0) + 1e-6
    return chaun.transform(bank, center, spread), center, spread


def tune_loss(host, model, x, t, y):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(x), RULE["loss_chunk"]):
            part = slice(start, start + RULE["loss_chunk"])
            if host == "PTONet":
                loss = hosts.ptonet_loss(model, x[part], t[part], y[part])
            else:
                logits, prop, _ = model(x[part])
                loss = model.criterion(logits, prop, t[part], y[part])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {host} tune loss")
            total += float(loss) * len(x[part])
    return total / len(x)


def predict(host, model, x):
    if host == "PTONet":
        return np.diff(hosts.predict_ptonet(model, x), axis=1).ravel()
    return chaun.predict(model, x)


def make_model(host, width):
    return hosts.make_ptonet(width) if host == "PTONet" else CHAUNPaper(width, RULE["CHAUN"]["width"])


def train_host(host, seed, bank, data):
    """Fit one host with the stable rule; return scores for the tune and scoring parts plus a record."""
    started = perf_counter()
    settings = RULE[host]
    x, center, spread = scaled(bank)
    t, y = (torch.as_tensor(data["train"][k], dtype=torch.float32) for k in ("t", "y"))
    tune = data["validation"]
    tune_t, tune_y = (torch.as_tensor(tune[k], dtype=torch.float32) for k in ("t", "y"))
    torch.manual_seed(seed)
    model = make_model(host, x["train"].shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"],
                                 weight_decay=settings.get("weight_decay", 0.0))
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, losses, yields = np.inf, 0, [], []
    for epoch in range(1, RULE["max_epochs"] + 1):
        model.train()
        for batch in torch.randperm(len(t), generator=generator).split(settings["batch"]):
            optimizer.zero_grad(set_to_none=True)
            if host == "PTONet":
                loss = hosts.ptonet_loss(model, x["train"][batch], t[batch], y[batch])
            else:
                logits, prop, _ = model(x["train"][batch])
                loss = model.criterion(logits, prop, t[batch], y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {host} loss for seed {seed} epoch {epoch}")
            loss.backward()
            optimizer.step()
        value = tune_loss(host, model, x["validation"], tune_t, tune_y)
        losses.append(value)
        score = predict(host, model, x["validation"])
        yields.append([x5.policy_value(score, tune["id"], tune["t"], tune["y"], r)
                       for r in RULE["diagnostic_reaches"]])
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            winner = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= RULE["patience"]:
            break
    model.load_state_dict(winner)
    scores = {part: predict(host, model, x[part]) for part in ("validation", "test")}
    for part in scores:
        x5.rank_policy(scores[part], data[part]["id"])
    state = dict(center=center, spread=spread, **{k: v.numpy() for k, v in winner.items()})
    record = dict(best_epoch=best_epoch, epochs_run=len(losses), best_tune_loss=best_loss,
                  tune_loss_trace=losses, tune_yield_trace=yields, runtime_seconds=perf_counter() - started)
    return scores, state, record


def write_fit(folder, scores, state, record, data, identity, seed):
    """Atomically publish a fit with hashed files, or verify an existing one."""
    if folder.exists():
        meta = x5.read(folder / "complete.json")
        if meta["identity"] != identity or meta["seed"] != seed:
            raise ValueError(f"Existing fit has a different identity: {folder}")
        for name, digest in meta["files"].items():
            x5.checked(folder / name, digest)
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "fit"
        staged.mkdir()
        x5.save(staged / "state.npz", **state)
        x5.save(staged / "predictions.npz", **scores, **{"id_" + p: data[p]["id"] for p in scores})
        record = dict(**record, identity=identity, seed=seed,
                      files={n: x5.sha(staged / n) for n in DATA_FILES})
        x5.write(staged / "complete.json", record)
        staged.replace(folder)


def fit_job(job):
    out, inputs, fold, host, config, seeds = job
    paths = primary.input_paths(inputs, fold, config)
    data, bank = primary.load_inputs(paths, fold, config)
    identity = dict(fold=fold, host=host, config=config, rule=RULE, torch=str(torch.__version__),
                    inputs={name: x5.sha(path) for name, path in paths.items()},
                    sources={p.name: x5.sha(p) for p in source_files(host)})
    for seed in seeds:
        folder = out / "folds" / str(fold) / "models" / f"{host.lower()}_{seed}_{config}"
        with FileLock(str(folder) + ".lock"):
            if (folder / "complete.json").exists():
                write_fit(folder, None, None, None, data, identity, seed)
                continue
            scores, state, record = train_host(host, seed, bank, data)
            write_fit(folder, scores, state, record, data, identity, seed)
        print(f"Fold {fold} {host} {config} seed {seed}: epoch {record['best_epoch']}/"
              f"{record['epochs_run']}, {record['runtime_seconds']:.1f}s", flush=True)


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def run_jobs(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        active = {pool.submit(fit_job, job) for job in jobs}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--pilot", action="store_true", help="Fit fold 0 Original, first seed, both hosts")
    args = parser.parse_args()
    out, inputs = args.out.resolve(), args.inputs.resolve()
    out.mkdir(parents=True, exist_ok=True)
    set_ptonet_source()
    hosts.ptonet_file()
    design = dict(rule=RULE, seeds=list(ALL_SEEDS), folds=list(FOLDS), hosts=list(HOSTS), configurations=list(CORE),
                  inputs_design_sha256=x5.sha(inputs / "inputs/design.json"))
    path = out / "design.json"
    if path.exists() and x5.read(path) != design:
        raise ValueError("Existing stable run has a different design")
    x5.write(path, design)
    if args.pilot:
        jobs = [(out, inputs, 0, host, "Original", ALL_SEEDS[:1]) for host in HOSTS]
    else:
        # Slow CHAUN jobs first so the pool drains evenly.
        jobs = [(out, inputs, fold, host, config, ALL_SEEDS)
                for host in ("CHAUN", "PTONet") for config in CORE for fold in FOLDS]
    with FileLock(str(out / "hosts.lock"), timeout=0):
        run_jobs(jobs, args.workers)
    print(f"Completed {len(jobs)} stable host jobs", flush=True)


if __name__ == "__main__":
    main()
