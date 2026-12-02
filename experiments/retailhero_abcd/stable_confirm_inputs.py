"""Build held-out confirmation inputs: features fitted on all 131,835 host customers, applied to test customers.

Hosts are refitted on 85% of the host pool and tuned (early stopping only) on the other 15%. The 40,008 original
test customers are scored once. This script reads test customers' IDs and pre-SMS fields only; their treatment and
outcome columns are never loaded here.

Stages: ``prepare`` (split, Original, D), ``A`` (basket encoder), ``B`` (TabPFN uplift), ``C`` (frozen Qwen scores).
"""

import argparse
import os
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "causal-uplift-engine" / "outputs"
PRIMARY = ROOT / "outputs/retailhero_corrected_oof"
OUT = ROOT / "outputs/retailhero_stable_oof/confirm"
CONFIRM_SEED = 60260
LOCAL = ("train", "tune", "hold")


def store(path, **arrays):
    from corrected_inputs import store_arrays

    store_arrays(path, **arrays)


def split(source):
    """Host-pool train/tune rows (with labels) and test rows (IDs and features only)."""
    import numpy as np
    from sklearn.model_selection import train_test_split

    from run import checked, read

    prepared = source / "retailhero_removal/prepared.npz"
    checked(prepared, read(PRIMARY / "inputs/design.json")["prepared_sha256"])
    with np.load(PRIMARY / "inputs/roster.npz", allow_pickle=False) as roster:
        ids, t, y, index = (roster[k] for k in ("id", "t", "y", "original_index"))
    train, tune = train_test_split(np.arange(len(ids)), test_size=0.15, stratify=2 * t + y,
                                   random_state=CONFIRM_SEED)
    train, tune = np.sort(train), np.sort(tune)
    with np.load(prepared, allow_pickle=False) as data:
        x = data["x"]
        np.testing.assert_array_equal(data["client_id"][index], ids)
        test_index = data["test_index"]
        test_ids = data["client_id"][test_index]
        test_x = x[test_index]
        host_x = x[index]
    if np.intersect1d(test_ids, ids).size:
        raise ValueError("Test customers overlap the host pool")
    return dict(
        train=dict(id=ids[train], x=host_x[train], t=t[train], y=y[train]),
        validation=dict(id=ids[tune], x=host_x[tune], t=t[tune], y=y[tune]),
        test=dict(id=test_ids, x=test_x),
    )


def prepare(source, out):
    from configurations import PARTS, formula_block, impute

    data = split(source)
    inputs = out / "inputs"
    store(inputs / "split.npz", train_id=data["train"]["id"], train_t=data["train"]["t"],
          train_y=data["train"]["y"], tune_id=data["validation"]["id"], tune_t=data["validation"]["t"],
          tune_y=data["validation"]["y"], test_id=data["test"]["id"])
    raw = {p: data[p]["x"] for p in PARTS}
    store(inputs / "Original.npz", **{q: impute(raw["train"], raw[p]) for p, q in zip(PARTS, LOCAL, strict=True)})
    fixed = formula_block(raw, "D")
    store(inputs / "D.npz", **{q: fixed[p] for p, q in zip(PARTS, LOCAL, strict=True)})
    print(f"Prepared {len(data['train']['id']):,} train, {len(data['validation']['id']):,} tune and "
          f"{len(data['test']['id']):,} test customers", flush=True)
    return data


def recipe_data(source):
    """The layout the A/B recipes expect, with three inner folds on the training rows for cross-fitted B."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    from run import SEED

    data = split(source)
    train = data["train"]
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    train["fold"] = np.full(len(train["id"]), -1, dtype=np.int8)
    for group, (_, held) in enumerate(inner.split(train["x"], train["t"])):
        train["fold"][held] = group
    return data


def build(source, out, component):
    import numpy as np

    from configurations import PARTS
    from run import checked, read

    data = recipe_data(source)
    recipes = out / "recipes"
    archive = source / "retailhero_abcd"
    lane = lambda label: FileLock(str(out / "features-gpu.lock"))  # noqa: E731
    if component == "A":
        import baskets
        baskets.run("confirm", False, data=data, prepared=source / "retailhero_removal/prepared.npz",
                    store=archive / "baskets.npz", manifest=archive / "baskets.json", output=recipes, lane=lane)
    else:
        import tabular
        tabular.run("confirm", False, data=data, output=recipes, lane=lane)
    bank = recipes / f"confirm/features/{component}/values.npz"
    checked(bank, read(bank.with_name("complete.json"))["sha256"])
    with np.load(bank) as values:
        blocks = {}
        for part, local in zip(PARTS, LOCAL, strict=True):
            np.testing.assert_array_equal(values[f"id_{part}"], data[part]["id"])
            blocks[local] = values[part]
            assert blocks[local].shape == (len(data[part]["id"]), 16 if component == "A" else 1)
            assert np.isfinite(blocks[local]).all()
    store(out / f"inputs/{component}.npz", **blocks)


def build_c(out):
    import numpy as np

    from run import checked, read

    inputs = out / "inputs"
    with np.load(inputs / "split.npz") as z:
        ids = {"train": z["train_id"], "tune": z["tune_id"], "hold": z["test_id"]}
    checked(PRIMARY / "inputs/C.npz", read(PRIMARY / "inputs/C.json")["sha256"])
    test_bank = out.parent / "inputs/C_test.npz"
    checked(test_bank, read(test_bank.with_suffix(".json"))["sha256"])
    lookup = {}
    for path in (PRIMARY / "inputs/C.npz", test_bank):
        with np.load(path) as z:
            lookup.update(zip(z["id"].tolist(), z["score"].tolist(), strict=True))
    blocks = {}
    for part, customers in ids.items():
        values = np.array([lookup[c] for c in customers.tolist()], dtype=np.float32)[:, None]
        if not np.isfinite(values).all():
            raise ValueError(f"Missing Qwen scores for {part}")
        blocks[part] = values
    store(inputs / "C.npz", **blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "A", "B", "C"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    if args.stage == "B":
        os.environ["X5_TABPFN_DEPS"] = str(source / "retailhero_abcd/dependencies")
        import tabular  # noqa: F401  Install the pinned TabPFN import paths before sklearn imports joblib.
    with FileLock(str(out / f"inputs/{args.stage}.lock"), timeout=0):
        if args.stage == "prepare":
            prepare(source, out)
        elif args.stage == "C":
            build_c(out)
        else:
            build(source, out, args.stage)
    print(f"Confirmation stage {args.stage} complete", flush=True)


if __name__ == "__main__":
    main()
