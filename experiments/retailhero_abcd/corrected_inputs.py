"""Prepare fold-local X5 inputs for out-of-fold policy selection on training customers."""

import argparse
import os
from pathlib import Path

from filelock import FileLock
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT.parent / "causal-uplift-engine" / "outputs"
DEFAULT_RUN = ROOT / "outputs/retailhero_corrected_oof"
LOCAL_PARTS = ("train", "tune", "hold")
RESERVE_SEED = 60229
FOLD_SEED = 60230
TUNE_SEED = 60231


def store_arrays(path, **arrays):
    """Publish once or ensure an existing roster/block has exactly the requested contents."""
    import numpy as np
    from run import save

    if path.is_file():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(arrays):
                raise ValueError(f"Unexpected archive keys: {path}")
            for key, values in arrays.items():
                np.testing.assert_array_equal(old[key], values, err_msg=f"{path}: {key}")
        return
    save(path, **arrays)


def prepare(source, inputs):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, train_test_split

    from configurations import PARTS, formula_block, impute
    from run import checked, read, sha, write

    prepared = source / "retailhero_removal/prepared.npz"
    digest = read(prepared.with_name("data_manifest.json"))["output_sha256"][prepared.name]
    checked(prepared, digest)
    with np.load(prepared, allow_pickle=False) as data:
        original = data["train_index"]
        ids, x, t, y = [data[k][original] for k in ("client_id", "x", "t", "y")]
    if len(np.unique(ids)) != len(ids) or not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid training customer roster or binary labels")
    reserved, available = train_test_split(
        np.arange(len(ids)), train_size=8192, stratify=t, random_state=RESERVE_SEED
    )
    reserved, available = np.sort(reserved), np.sort(available)
    strata = 2 * t[available] + y[available]
    fold_id = np.full(len(available), -1, dtype=np.int8)
    splits = []
    outer = StratifiedKFold(5, shuffle=True, random_state=FOLD_SEED)
    for i, (inner, hold) in enumerate(outer.split(available, strata)):
        train, tune = train_test_split(
            inner, test_size=0.15, stratify=strata[inner], random_state=TUNE_SEED + i
        )
        train, tune = np.sort(train), np.sort(tune)
        np.testing.assert_array_equal(np.sort(np.r_[train, tune, hold]), np.arange(len(available)))
        fold_id[hold] = i
        splits.append(dict(train=train, tune=tune, hold=hold))
    assert (fold_id >= 0).all()
    store_arrays(
        inputs / "roster.npz", id=ids[available], t=t[available], y=y[available],
        original_index=original[available], reserved_id=ids[reserved], fold=fold_id,
    )
    for i, rows in enumerate(splits):
        folder = inputs / f"fold_{i}"
        store_arrays(folder / "rows.npz", **rows)
        raw = {p: x[available[rows[q]]] for p, q in zip(PARTS, LOCAL_PARTS, strict=True)}
        baseline = {q: impute(raw["train"], raw[p]) for p, q in zip(PARTS, LOCAL_PARTS, strict=True)}
        store_arrays(folder / "Original.npz", **baseline)
        fixed = formula_block(raw, "D")
        store_arrays(folder / "D.npz", **{q: fixed[p] for p, q in zip(PARTS, LOCAL_PARTS, strict=True)})
    write(inputs / "design.json", {
        "prepared_sha256": digest, "original_training_customers": len(original),
        "reserved_customers": len(reserved), "host_customers": len(available),
        "reserve_seed": RESERVE_SEED, "outer_folds": len(splits), "outer_seed": FOLD_SEED,
        "tuning_fraction_within_outer_training": 0.15, "tune_seed_plus_fold": TUNE_SEED,
        "reserve_strata": "treatment", "outer_and_tune_strata": "treatment and outcome",
        "stratification_labels_used_only_for_split": True, "roster_sha256": sha(inputs / "roster.npz"),
    })
    print(f"Prepared {len(splits)} folds on {len(available):,} training customers.", flush=True)


def fold_data(source, inputs, fold):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    from run import PARTS, SEED

    prepared = source / "retailhero_removal/prepared.npz"
    with np.load(inputs / "roster.npz") as roster, np.load(inputs / f"fold_{fold}/rows.npz") as rows:
        ix = roster["original_index"]
        with np.load(prepared) as full:
            np.testing.assert_array_equal(full["client_id"][ix], roster["id"])
            x = full["x"][ix]
        data = {}
        for part, local in zip(PARTS, LOCAL_PARTS, strict=True):
            select = rows[local]
            data[part] = dict(id=roster["id"][select], x=x[select])
            if part == "train":
                data[part].update(t=roster["t"][select], y=roster["y"][select])
    train = data["train"]
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    train["fold"] = np.full(len(train["id"]), -1, dtype=np.int8)
    for group, (_, held) in enumerate(inner.split(train["x"], train["t"])):
        train["fold"][held] = group
    assert (train["fold"] >= 0).all()
    return data


def build(source, inputs, fold, component):
    """Run the registered feature recipe with training restricted to the inner fitting customers."""
    import numpy as np
    from run import PARTS, checked, read

    folder = inputs / f"fold_{fold}"
    model_dir = folder / "recipes"
    archive = source / "retailhero_abcd"
    data = fold_data(source, inputs, fold)
    if component == "A":
        import baskets
        baskets.run(
            "inner", False, data=data, prepared=source / "retailhero_removal/prepared.npz",
            store=archive / "baskets.npz", manifest=archive / "baskets.json", output=model_dir,
            lane=lambda label: FileLock(str(inputs.parent / "features-gpu.lock")),
        )
    else:
        os.environ["X5_TABPFN_DEPS"] = str(archive / "dependencies")
        import tabular
        tabular.run(
            "inner", False, data=data, output=model_dir,
            lane=lambda label: FileLock(str(inputs.parent / "features-gpu.lock")),
        )
    bank = model_dir / f"inner/features/{component}/values.npz"
    checked(bank, read(bank.with_name("complete.json"))["sha256"])
    with np.load(bank) as values:
        blocks = {}
        for part, local in zip(PARTS, LOCAL_PARTS, strict=True):
            np.testing.assert_array_equal(values[f"id_{part}"], data[part]["id"])
            blocks[local] = values[part]
            assert blocks[local].shape == (len(data[part]["id"]), 16 if component == "A" else 1)
            assert np.isfinite(blocks[local]).all()
        store_arrays(folder / f"{component}.npz", **blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "A", "B"))
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=range(5))
    args = parser.parse_args()
    inputs = args.run.resolve() / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()
    if args.stage == "B":
        # Install the pinned TabPFN import paths before sklearn imports joblib.
        os.environ["X5_TABPFN_DEPS"] = str(source / "retailhero_abcd/dependencies")
        import tabular  # noqa: F401
    from run import checked, read

    if args.stage == "prepare" or not (inputs / "design.json").is_file():
        with FileLock(str(inputs / "prepare.lock")):
            prepare(source, inputs)
    design = read(inputs / "design.json")
    checked(inputs / "roster.npz", design["roster_sha256"])
    checked(source / "retailhero_removal/prepared.npz", design["prepared_sha256"])
    if args.stage != "prepare":
        for fold in args.folds:
            with FileLock(str(inputs / f"fold_{fold}/{args.stage}.lock")):
                build(source, inputs, fold, args.stage)


if __name__ == "__main__":
    main()
