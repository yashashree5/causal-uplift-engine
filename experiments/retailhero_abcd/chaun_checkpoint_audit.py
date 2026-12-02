"""Replay the first ten epochs of the five-fold CHAUN Original fits to audit checkpoint selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run as x5  # Set the same numerical-library thread limits as the archived training run.

import chaun
import corrected_hosts
import numpy as np
import pandas as pd
import torch
from chaun_config import SEEDS
from chaun_model import CHAUNPaper
from ten_seed_extension import NEW


REACHES = (0.10, 0.30)
EPOCHS = 10  # Every archived fit reached this epoch before early stopping.


def replay(job):
    root, fit_root, fold, seed, label, marker_hash = job
    name = f"chaun_{seed}_Original"
    folder = fit_root / "folds" / str(fold) / "models" / name
    x5.checked(folder / "complete.json", marker_hash)
    record = x5.read(folder / "complete.json")
    paths = corrected_hosts.input_paths(root, fold, "Original")
    for key, path in paths.items():
        x5.checked(path, record["identity"]["inputs"][key])
    x5.checked(folder / "predictions.npz", record["files"]["predictions.npz"])

    data, bank = corrected_hosts.load_inputs(paths, fold, "Original")
    x, _, _ = chaun.tensors(bank)
    with np.load(paths["rows"]) as split, np.load(paths["roster"]) as roster:
        held = split["hold"]
        outer = {key: roster[key][held] for key in ("id", "t", "y")}
    inner = data["validation"]

    def yields(scores, customers):
        return [x5.policy_value(scores, customers["id"], customers["t"], customers["y"], r) for r in REACHES]

    with np.load(folder / "predictions.npz") as archive:
        archived_inner, archived_outer = archive["validation"], archive["test"]
        np.testing.assert_array_equal(archive["id_validation"], inner["id"])
        np.testing.assert_array_equal(archive["id_test"], outer["id"])
    if str(torch.__version__) != record["identity"]["torch"] or len(record["validation_trace"]) < EPOCHS:
        raise ValueError(f"Cannot replay {name} with the registered environment and epoch range")

    # Match the archived training loop. Only the inner 10% yield determines the best epoch.
    torch.manual_seed(seed)
    model = CHAUNPaper(x["train"].shape[1], 64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    generator = torch.Generator().manual_seed(seed)
    t, y = (torch.as_tensor(data["train"][k], dtype=torch.float32) for k in ("t", "y"))
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(t), generator=generator).split(256):
            optimizer.zero_grad(set_to_none=True)
            logits, prop, _ = model(x["train"][batch])
            loss = model.criterion(logits, prop, t[batch], y[batch])
            loss.backward()
            optimizer.step()
        inner_scores = chaun.predict(model, x["validation"])
        outer_scores = chaun.predict(model, x["test"])
        inner_yields = yields(inner_scores, inner)
        np.testing.assert_allclose(inner_yields[0], record["validation_trace"][epoch - 1], rtol=0, atol=1e-9)
        if epoch == record["best_epoch"]:
            np.testing.assert_array_equal(inner_scores, archived_inner)
            np.testing.assert_array_equal(outer_scores, archived_outer)
        history.append((inner_yields, yields(outer_scores, outer)))

    history = np.asarray(history)
    best = int(np.argmax(history[:, 0, 0]))
    archived = (yields(archived_inner, inner), yields(archived_outer, outer))
    checks = [
        ("fixed_epoch_5", 5, history[4]),
        ("mean_of_epochs_1_to_10", None, history.mean(axis=0)),
        ("best_inner_10pct_of_epochs_1_to_10", best + 1, history[best]),
        ("archived_early_stopping", record["best_epoch"], archived),
    ]
    rows = []
    for rule, epoch, (inside, outside) in checks:
        for reach, inner_value, outer_value in zip(REACHES, inside, outside, strict=True):
            rows.append((fold + 1, label, rule, epoch, reach, inner_value, outer_value))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=corrected_hosts.OUT)
    parser.add_argument("--seed-extension", type=Path, help="Verified archive of fits for Seeds 6–10")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    primary_lock = args.run / "selection/complete.json"
    sources = [(args.run, tuple(enumerate(SEEDS, 1)), x5.read(primary_lock))]
    if args.seed_extension is not None:
        extension = args.seed_extension
        lock = x5.read(extension / "fits_complete.json")
        x5.checked(extension / "design.json", lock["design_sha256"])
        x5.checked(primary_lock, x5.read(extension / "design.json")["primary_selection_sha256"])
        sources.append((extension, tuple(enumerate(NEW, 6)), lock))
    jobs = [
        (args.run, source, fold, seed, label, lock["fits"][f"{fold}/chaun_{seed}_Original"])
        for source, seeds, lock in sources for fold in range(5) for label, seed in seeds
    ]
    filename = ("chaun-original-ten-seed-checkpoint-audit.csv" if args.seed_extension is not None
                else "chaun-original-checkpoint-audit.csv")
    output = args.out or x5.ROOT / "reports/x5-comparison" / filename
    with ProcessPoolExecutor(max_workers=args.workers, initializer=corrected_hosts.init_worker) as pool:
        rows = [row for result in pool.map(replay, jobs) for row in result]
    columns = ["fold", "seed", "rule", "epoch", "reach", "inner_yield", "outer_yield"]
    scores = pd.DataFrame(rows, columns=columns)
    scores["epoch"] = scores.epoch.astype("Int64")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    scores.to_csv(pending, index=False, lineterminator="\n")
    pending.replace(output)
    print(scores.groupby(["reach", "rule"])[["inner_yield", "outer_yield"]].mean().round(2))


if __name__ == "__main__":
    main()
