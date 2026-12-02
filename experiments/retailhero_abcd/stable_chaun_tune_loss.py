"""Refit CHAUN with its checkpoint loss computed on the whole tune split.

The stable study scored the tune split in chunks of 4,096 customers and averaged the chunk losses. CHAUN's loss holds
a balance penalty that squares a mean over customers, so the average of the chunk penalties is not the penalty of the
whole split. PTONet's loss is a per-customer mean and KANITE already used the whole split, so only CHAUN is affected.

This script measures what that changed in the published study, so it needs the published fits. New CHAUN fits do not
need it: ``stable_hosts.py`` and ``stable_confirm.py`` now use the whole tune split by default.

Every CHAUN fit of the study is trained again from the same seed. Each epoch is scored both ways:

* the study's chunked loss, to confirm that the refit retraces the published fit (same loss trace, same epoch and the
  same predictions);
* the loss on the whole tune split, which chooses the checkpoint and stops training here.

Training does not depend on either loss until it stops, so the two rules share one trajectory. Fits go to a new run
folder in the layout of the study, and ``--summary`` writes one row per fit saying whether its epoch changed.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import perf_counter

import corrected_hosts as primary
import run as x5  # Set numerical-library thread limits before importing torch.

# isort: split
import numpy as np
import pandas as pd
import stable_confirm as confirm_stage
import stable_hosts as stable
import torch
from chaun_config import CORE
from filelock import FileLock

HOST = "CHAUN"
STUDY = x5.ROOT / "outputs/retailhero_stable_oof"
OUT = x5.ROOT / "outputs/retailhero_stable_chaun_whole_tune"
RULE = dict(stable.PUBLISHED_RULE, tune_loss="objective on the whole tune split")
RULE.pop("loss_chunk")
CHECKS = ("published_trace_reproduced", "published_epoch_reproduced", "published_predictions_reproduced")


def whole_loss(model, x, t, y):
    """CHAUN's loss on the whole tune split: the trainer's default rule."""
    return stable.tune_loss(HOST, model, x, t, y, stable.RULE)


class Rule:
    """Lowest loss with patience, as in ``stable_hosts.train_host``."""

    def __init__(self):
        self.best_loss, self.best_epoch, self.trace, self.winner, self.stopped = np.inf, 0, [], None, False

    def see(self, epoch, value, model):
        if self.stopped:
            return
        self.trace.append(value)
        if value < self.best_loss:
            self.best_loss, self.best_epoch = value, epoch
            self.winner = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.stopped = epoch - self.best_epoch >= stable.RULE["patience"]


def train(seed, bank, data):
    """One CHAUN trajectory, followed until both the study's rule and the whole-split rule have stopped."""
    started = perf_counter()
    settings = stable.RULE[HOST]
    x, center, spread = stable.scaled(bank)
    t, y = (torch.as_tensor(data["train"][k], dtype=torch.float32) for k in ("t", "y"))
    tune = data["validation"]
    tune_t, tune_y = (torch.as_tensor(tune[k], dtype=torch.float32) for k in ("t", "y"))
    torch.manual_seed(seed)
    model = stable.make_model(HOST, x["train"].shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    chunked, whole, yields = Rule(), Rule(), []
    for epoch in range(1, stable.RULE["max_epochs"] + 1):
        model.train()
        for batch in torch.randperm(len(t), generator=generator).split(settings["batch"]):
            optimizer.zero_grad(set_to_none=True)
            logits, prop, _ = model(x["train"][batch])
            loss = model.criterion(logits, prop, t[batch], y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite CHAUN loss for seed {seed} epoch {epoch}")
            loss.backward()
            optimizer.step()
        published_loss = stable.tune_loss(HOST, model, x["validation"], tune_t, tune_y, stable.PUBLISHED_RULE)
        chunked.see(epoch, published_loss, model)
        if not whole.stopped:
            score = stable.predict(HOST, model, x["validation"])
            yields.append([x5.policy_value(score, tune["id"], tune["t"], tune["y"], r)
                           for r in stable.RULE["diagnostic_reaches"]])
        whole.see(epoch, whole_loss(model, x["validation"], tune_t, tune_y), model)
        if chunked.stopped and whole.stopped:
            break

    def scores_of(rule):
        model.load_state_dict(rule.winner)
        return {part: stable.predict(HOST, model, x[part]) for part in ("validation", "test")}

    published, scores = scores_of(chunked), scores_of(whole)
    for part in scores:
        x5.rank_policy(scores[part], data[part]["id"])
    state = dict(center=center, spread=spread, **{k: v.numpy() for k, v in whole.winner.items()})
    record = dict(best_epoch=whole.best_epoch, epochs_run=len(whole.trace), best_tune_loss=whole.best_loss,
                  tune_loss_trace=whole.trace, tune_yield_trace=yields, runtime_seconds=perf_counter() - started,
                  chunked_best_epoch=chunked.best_epoch, chunked_epochs_run=len(chunked.trace),
                  chunked_loss_trace=chunked.trace)
    return scores, published, state, record


def compare(record, published, source):
    """Whether the refit retraced the study's fit: its chunked loss trace, its epoch and its predictions."""
    study = x5.read(source / "complete.json")
    x5.checked(source / "predictions.npz", study["files"]["predictions.npz"])
    with np.load(source / "predictions.npz", allow_pickle=False) as archive:
        same = all(np.array_equal(archive[part], published[part]) for part in published)
    return dict(
        published_best_epoch=study["best_epoch"], published_epochs_run=study["epochs_run"],
        published_trace_reproduced=study["tune_loss_trace"] == record["chunked_loss_trace"],
        published_epoch_reproduced=study["best_epoch"] == record["chunked_best_epoch"],
        published_predictions_reproduced=bool(same), epoch_changed=study["best_epoch"] != record["best_epoch"])


def fit_job(job):
    out, study, inputs, stage, fold, config, seeds = job
    if stage == "oof":
        paths = primary.input_paths(inputs, fold, config)
        data, bank = primary.load_inputs(paths, fold, config)
        identity, models = dict(fold=fold), Path("folds") / str(fold) / "models"
    else:
        data, bank, paths = confirm_stage.load_confirm(study / "confirm/inputs", config)
        paths = {"split": study / "confirm/inputs/split.npz", **paths}
        identity, models = dict(stage="confirm"), Path("confirm/models")
    identity.update(host=HOST, config=config, rule=RULE, torch=str(torch.__version__),
                    inputs={name: x5.sha(path) for name, path in paths.items()},
                    sources={p.name: x5.sha(p) for p in [Path(__file__), *stable.source_files(HOST)]})
    for seed in seeds:
        name = f"{HOST.lower()}_{seed}_{config}"
        folder = out / models / name
        with FileLock(str(folder) + ".lock"):
            if (folder / "complete.json").exists():
                stable.write_fit(folder, None, None, None, data, identity, seed)
                continue
            scores, published, state, record = train(seed, bank, data)
            record.update(compare(record, published, study / models / name))
            stable.write_fit(folder, scores, state, record, data, identity, seed)
        print(f"{stage} {fold if stage == 'oof' else '-'} {config} seed {seed}: study epoch "
              f"{record['published_best_epoch']}, whole-split epoch {record['best_epoch']}, "
              f"retraced {all(record[c] for c in CHECKS)}, {record['runtime_seconds']:.1f}s", flush=True)


def summary(out):
    """One row per fit: the study's epoch, the whole-split epoch and whether the refit retraced the study."""
    rows = []
    for marker in sorted(out.glob("**/models/*/complete.json")):
        record = x5.read(marker)
        identity = record["identity"]
        stage = "confirm" if identity.get("stage") == "confirm" else "oof"
        rows.append(dict(
            stage=stage, fold="" if stage == "confirm" else identity["fold"] + 1, configuration=identity["config"],
            seed=record["seed"], study_epoch=record["published_best_epoch"], whole_split_epoch=record["best_epoch"],
            epoch_changed=record["epoch_changed"], study_epochs_run=record["published_epochs_run"],
            whole_split_epochs_run=record["epochs_run"], whole_split_loss=record["best_tune_loss"],
            retraced=all(record[c] for c in CHECKS)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--inputs", type=Path, default=stable.INPUTS)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--pilot", action="store_true",
                        help="Fit the first seed of fold 1 Original and of the test-stage Original")
    parser.add_argument("--summary", type=Path, help="Write one row per finished fit to this CSV and stop")
    args = parser.parse_args()
    out, study, inputs = args.out.resolve(), args.study.resolve(), args.inputs.resolve()
    if args.summary:
        table = summary(out)
        table.to_csv(args.summary, index=False, lineterminator="\n")
        print(f"{len(table)} fits, {int(table.epoch_changed.sum())} with another epoch, "
              f"{int((~table.retraced).sum())} not retraced", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    seeds = stable.ALL_SEEDS[:1] if args.pilot else stable.ALL_SEEDS
    design = dict(rule=RULE, seeds=list(seeds), folds=list(stable.FOLDS), hosts=[HOST],
                  configurations=list(CORE), study_design_sha256=x5.sha(study / "design.json"))
    path = out / "design.json"
    if path.exists() and x5.read(path) != design:
        raise ValueError("Existing run has a different design")
    x5.write(path, design)
    configs = ["Original"] if args.pilot else list(CORE)
    jobs = [(out, study, inputs, "confirm", None, config, seeds) for config in configs]
    jobs += [(out, study, inputs, "oof", fold, config, seeds) for config in configs
             for fold in (list(stable.FOLDS)[:1] if args.pilot else stable.FOLDS)]
    with FileLock(str(out / "hosts.lock"), timeout=0), \
            ProcessPoolExecutor(max_workers=args.workers, initializer=stable.init_worker) as pool:
        active = {pool.submit(fit_job, job) for job in jobs}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
    print(f"Completed {len(jobs)} CHAUN jobs", flush=True)


if __name__ == "__main__":
    main()
