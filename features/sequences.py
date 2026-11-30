"""Gold client_sequences for X5: the last 256 purchase events per client.

Owner: Prathmesh (work plan, "Gold sequences"). Reads silver transactions and
emits, per client, the most recent up-to-256 events ordered oldest -> newest, as
input for the sequence transformer (M1) and history-augmented models (M2, M4).

Contract (Shared contracts, ``gold.client_sequences``): ``client_id``, ``events``
= list of ``{ts, product_id, store_id, quantity, amount, points_received,
points_spent}``, oldest to newest, at most 256.

Silver is transaction-level (one row per transaction), so an "event" here is one
transaction. ``product_id`` is not carried at the transaction level (it is a
product-row attribute collapsed away in silver), so it is emitted as null in the
event; the sequence encodes transaction-level behaviour. ``amount`` is the
transaction ``purchase_sum`` (EDA #11: do not equate ``trn_sum_from_iss`` with a
line amount).

Only events strictly before the campaign cutoff are included (no-leakage rule).

Usage::

    python features/sequences.py --data-root data/x5 --version v1

Writes ``<data_root>/gold/client_sequences/version=<v>/data.parquet``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from features._gold_common import resolve_cutoff, silver_transactions_glob  # noqa: E402
from ingestion.x5_common import (  # noqa: E402
    ConfigError,
    atomic_write_json,
    data_root,
    load_config,
)

MAX_EVENTS = 256


def build_sequences_frame(
    transactions: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    max_events: int = MAX_EVENTS,
) -> pd.DataFrame:
    """Return a frame with one row per client: ``client_id`` and an ``events`` list.

    Events are the last ``max_events`` transactions strictly before ``cutoff``,
    ordered oldest to newest.
    """
    tx = transactions.copy()
    if len(tx) == 0:
        return pd.DataFrame({"client_id": pd.Series([], dtype="string"), "events": []})

    tx["client_id"] = tx["client_id"].astype("string")
    tx["tx_ts"] = pd.to_datetime(tx["tx_ts"])
    tx = tx.loc[tx["tx_ts"] < cutoff]
    tx = tx.sort_values(["client_id", "tx_ts"])

    records: list[dict[str, Any]] = []
    for client_id, group in tx.groupby("client_id", sort=True):
        tail = group.tail(max_events)
        events = [
            {
                "ts": pd.Timestamp(r.tx_ts).isoformat(),
                "product_id": None,
                "store_id": None if pd.isna(r.store_id) else str(r.store_id),
                "quantity": float(r.product_quantity),
                "amount": float(r.purchase_sum),
                "points_received": float(r.regular_points_received) + float(r.express_points_received),
                "points_spent": float(r.regular_points_spent) + float(r.express_points_spent),
            }
            for r in tail.itertuples(index=False)
        ]
        records.append({"client_id": client_id, "events": events})

    return pd.DataFrame(records, columns=["client_id", "events"])


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build gold client_sequences from silver.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--version", default="v1")
    args = parser.parse_args(argv)

    config_path = args.config or str(_REPO_ROOT / "configs" / "x5" / "bronze.yaml")
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    root = data_root(config, args.data_root)
    silver_root = root / "silver"
    out_dir = root / "gold" / "client_sequences" / f"version={args.version}"

    con = duckdb.connect()
    try:
        silver_relation = f"read_parquet('{silver_transactions_glob(silver_root)}')"
        cutoff, cutoff_source = resolve_cutoff(config, con, silver_relation)
        transactions = con.execute(f"SELECT * FROM {silver_relation}").fetchdf()
    finally:
        con.close()

    frame = build_sequences_frame(transactions, cutoff=cutoff)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "data.parquet", index=False)
    atomic_write_json(
        out_dir / "_report.json",
        {
            "layer": "gold",
            "table": "client_sequences",
            "version": args.version,
            "clients": int(len(frame)),
            "max_events": MAX_EVENTS,
            "cutoff": cutoff.isoformat(),
            "cutoff_source": cutoff_source,
        },
    )
    print(
        f"[gold.client_sequences] clients={len(frame):,} max_events={MAX_EVENTS} "
        f"version={args.version} cutoff={cutoff.isoformat()} ({cutoff_source})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
