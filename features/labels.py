"""Gold labels and folds for X5: treatment, target, and a stratified 5-fold split.

Owner: Prathmesh (work plan, "Labels and folds"). Reads bronze ``uplift_train``
and assigns each labeled client a fold 0-4 from a stratified split on
treatment x target with seed 82718 (the paper's seed), so every model trains and
tests on the same folds.

Contract (Shared contracts, ``gold.labels``): ``client_id``, ``treatment_flg``,
``target``, ``fold`` (0-4). Only ``uplift_train`` is used (EDA #14: labels need no
cleaning; ``uplift_test`` has no labels, EDA #17).

Usage::

    python features/labels.py --data-root data/x5

Writes ``<data_root>/gold/labels/data.parquet``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ingestion.x5_common import (  # noqa: E402
    ConfigError,
    atomic_write_json,
    config_get,
    data_root,
    load_config,
)

SEED = 82718
N_FOLDS = 5


def assign_folds(labels: pd.DataFrame, *, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    """Add a ``fold`` column via a stratified split on (treatment_flg, target).

    Stratifying on the treatment x target cross keeps each fold's treatment share
    and outcome rate close to the whole, so cross-validated uplift is comparable
    across folds. The split is deterministic given ``seed``.

    Implemented with numpy only (no scikit-learn): within each stratum the rows
    are shuffled with a seeded generator and dealt round-robin into the folds, so
    each fold gets an even share of every (treatment, target) cell. This matches
    the balance a stratified k-fold gives while keeping the batch pipeline free of
    a heavy dependency.
    """
    df = labels.copy().reset_index(drop=True)
    df["client_id"] = df["client_id"].astype("string")
    df["treatment_flg"] = df["treatment_flg"].astype(int)
    df["target"] = df["target"].astype(int)

    rng = np.random.default_rng(seed)
    fold = np.full(len(df), -1, dtype=int)
    strata = df["treatment_flg"].astype(str) + "_" + df["target"].astype(str)
    # Sort stratum keys so iteration order (and thus assignment) is deterministic.
    for key in sorted(strata.unique()):
        idx = np.where((strata == key).to_numpy())[0]
        shuffled = rng.permutation(idx)
        # Deal round-robin: the i-th row in the shuffled stratum goes to fold i % n.
        fold[shuffled] = np.arange(len(shuffled)) % n_folds
    df["fold"] = fold
    assert (df["fold"] >= 0).all(), "every client must be assigned to a fold"
    return df[["client_id", "treatment_flg", "target", "fold"]]


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build gold labels and folds from bronze uplift_train.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    config_path = args.config or str(_REPO_ROOT / "configs" / "x5" / "bronze.yaml")
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    root = data_root(config, args.data_root)
    bronze_root = root / config_get(config, "bronze.output_subdir", "bronze")
    uplift_glob = f"{(bronze_root / 'uplift_train').as_posix()}/**/*.parquet"

    con = duckdb.connect()
    try:
        labels = con.execute(
            f"SELECT client_id, treatment_flg, target FROM read_parquet('{uplift_glob}')"
        ).fetchdf()
    finally:
        con.close()

    folded = assign_folds(labels, n_folds=args.folds, seed=args.seed)

    out_dir = root / "gold" / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    folded.to_parquet(out_dir / "data.parquet", index=False)

    shares = folded.groupby("fold")["treatment_flg"].mean().round(4).to_dict()
    atomic_write_json(
        out_dir / "_report.json",
        {
            "layer": "gold",
            "table": "labels",
            "rows": int(len(folded)),
            "folds": args.folds,
            "seed": args.seed,
            "treatment_share_per_fold": {int(k): float(v) for k, v in shares.items()},
        },
    )
    print(
        f"[gold.labels] clients={len(folded):,} folds={args.folds} seed={args.seed} "
        f"treatment_share_per_fold={ {int(k): float(v) for k, v in shares.items()} }"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
