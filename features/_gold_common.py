"""Shared helpers for the X5 gold builders (features/aggregates, sequences, summaries, labels).

Kept separate from ``features.aggregates`` so the pure feature library stays free
of config and I/O. These helpers resolve the campaign cutoff and the silver
transaction source, both of which every gold builder needs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ingestion.x5_common import config_get  # noqa: E402


def silver_transactions_glob(silver_root: Path) -> str:
    return f"{(silver_root / 'transactions').as_posix()}/**/*.parquet"


def resolve_cutoff(
    config: dict[str, Any],
    con: duckdb.DuckDBPyConnection,
    silver_relation: str,
) -> tuple[pd.Timestamp, str]:
    """Resolve the campaign cutoff.

    Returns ``(cutoff, source)``. If ``campaign.cutoff`` is set in config, use it
    (source ``"config"``). Otherwise fall back to the provisional anchor: the max
    ``tx_ts`` in silver plus one microsecond, so the latest real purchase is
    strictly before the cutoff and still counts (EDA #1). Source ``"provisional_max_tx_ts"``.
    """
    configured = config_get(config, "campaign.cutoff")
    if configured:
        return pd.Timestamp(configured), "config"
    max_ts = con.execute(f"SELECT max(tx_ts) FROM {silver_relation}").fetchone()[0]
    if max_ts is None:
        raise ValueError("silver has no transactions; cannot derive a provisional cutoff")
    anchor = pd.Timestamp(max_ts) + pd.Timedelta(microseconds=1)
    return anchor, "provisional_max_tx_ts"


def all_client_ids(con: duckdb.DuckDBPyConnection, bronze_root: Path) -> list[str]:
    """Every client_id in bronze clients (work plan: gold covers all 400k clients)."""
    glob = f"{(bronze_root / 'clients').as_posix()}/**/*.parquet"
    rows = con.execute(
        f"SELECT DISTINCT client_id FROM read_parquet('{glob}') ORDER BY client_id"
    ).fetchall()
    return [str(r[0]) for r in rows]
