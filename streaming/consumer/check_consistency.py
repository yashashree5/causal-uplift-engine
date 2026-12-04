"""TEA-27: online (stream) vs gold (batch) feature consistency check.

Compares the consumer's latest online snapshot
(``online/client_features/``) against the batch ``gold/client_features``
for a deterministic sample of clients (default 1,000, the plan's
definition of done), and fails if any of the 36 features differs beyond
tolerance. The two paths must agree because they run identical code
(``features/aggregates.py``) on identical inputs; any divergence is a bug
in one of the paths (event conversion, cutoff, or profiles).

Usage::

    python streaming/consumer/check_consistency.py \\
        --gold data/x5/gold/client_features/version=v1/data.parquet \\
        --online data/x5/online/client_features \\
        --sample-clients 1000 \\
        --report /tmp/consistency_report.json

Exit codes: 0 = consistent; 1 = mismatch beyond tolerance; 2 = bad input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from features.aggregates import FEATURE_NAMES  # noqa: E402


def read_parquet_maybe_glob(path: str | Path) -> pd.DataFrame:
    """Read one parquet file or all ``*.parquet`` under a directory.

    Directory snapshots are ordered by modification time (oldest first) so
    that, when merging, the last row per client is the newest snapshot.
    (Filenames contain random tags, so lexical order is meaningless.)
    """
    p = Path(path)
    if p.is_dir():
        files = sorted(p.rglob("*.parquet"), key=lambda f: f.stat().st_mtime)
        if not files:
            raise FileNotFoundError(f"no parquet files under {p}")
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if p.is_file():
        return pd.read_parquet(p)
    # Glob fallback.
    import glob as glob_mod

    files = glob_mod.glob(str(p))
    if not files:
        raise FileNotFoundError(f"no such parquet path: {p}")
    return pd.concat(
        [pd.read_parquet(f) for f in sorted(files, key=lambda s: Path(s).stat().st_mtime)], ignore_index=True
    )


def deterministic_sample(client_ids: list[str], n: int) -> list[str]:
    """First ``n`` clients by stable hash order (reproducible, order-independent)."""

    def key(cid: str) -> int:
        return int(hashlib.md5(cid.encode("utf-8")).hexdigest(), 16)

    return sorted(client_ids, key=key)[:n]


def compare_features(
    gold: pd.DataFrame,
    online: pd.DataFrame,
    *,
    sample_clients: int = 1000,
    abs_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compare online vs gold features for a deterministic client sample."""
    for name, frame in (("gold", gold), ("online", online)):
        if "client_id" not in frame.columns:
            raise ValueError(f"{name} frame is missing client_id")

    all_ids = sorted(set(gold["client_id"].astype(str)))
    online_ids = set(online["client_id"].astype(str))
    sampled = deterministic_sample(all_ids, min(sample_clients, len(all_ids)))
    clients_missing_in_online = [cid for cid in sampled if cid not in online_ids]

    gold_idx = gold.set_index(gold["client_id"].astype(str), drop=False)
    online_idx = online.set_index(online["client_id"].astype(str), drop=False)

    mismatches = len(clients_missing_in_online)
    max_abs_diff = 0.0
    worst_feature: str | None = None
    missing = len(all_ids) - len(sampled)
    checked = 0
    for cid in sampled:
        if cid in clients_missing_in_online:
            continue
        g = gold_idx.loc[cid]
        o = online_idx.loc[cid]
        # Latest snapshot wins if a client appears twice
        # (e.g. multiple hourly snapshot files concatenated).
        if isinstance(g, pd.DataFrame):
            g = g.iloc[-1]
        if isinstance(o, pd.DataFrame):
            o = o.iloc[-1]
        for col in FEATURE_NAMES:
            gv = float(g[col]) if pd.notna(g[col]) else float("nan")
            ov = float(o[col]) if pd.notna(o[col]) else float("nan")
            checked += 1
            if pd.isna(gv) and pd.isna(ov):
                continue
            if pd.isna(gv) != pd.isna(ov):
                mismatches += 1
                continue
            diff = abs(gv - ov)
            if diff > max_abs_diff:
                max_abs_diff = diff
                worst_feature = col
            if diff > abs_tol:
                mismatches += 1

    return {
        "clients_compared": len(sampled),
        "clients_available_in_both": len(all_ids),
        "clients_missing_in_online": len(clients_missing_in_online),
        "missing_client_ids": clients_missing_in_online[:20],
        "clients_skipped_by_sampling": missing,
        "feature_cells_checked": checked,
        "mismatches": mismatches,
        "max_abs_diff": max_abs_diff,
        "worst_feature": worst_feature,
        "abs_tol": abs_tol,
        "passed": mismatches == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare online vs gold client_features.")
    parser.add_argument("--gold", required=True, help="gold parquet file or directory")
    parser.add_argument("--online", required=True, help="online snapshot parquet file or directory")
    parser.add_argument("--sample-clients", type=int, default=1000)
    parser.add_argument("--abs-tol", type=float, default=1e-6)
    parser.add_argument("--report", default=None, help="write JSON report to this path")
    args = parser.parse_args(argv)

    try:
        gold = read_parquet_maybe_glob(args.gold)
        online = read_parquet_maybe_glob(args.online)
        result = compare_features(gold, online, sample_clients=args.sample_clients, abs_tol=args.abs_tol)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"check failed to run: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
