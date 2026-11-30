"""Silver transactions for X5: bronze purchases -> one cleaned row per transaction.

Owner: Prathmesh (work plan, "Silver transactions"). Reads Tejas's typed bronze
``purchases`` Parquet and collapses the product rows of each transaction into a
single row keyed by ``(client_id, transaction_id)``, following the cleaning
decisions recorded in ``eda/FINDINGS_REVIEW.md``:

- **One row per (client_id, transaction_id)** (EDA #7): the transaction key is the
  pair, never ``transaction_id`` alone (28 ids are shared by two clients).
- **Collapse product rows once per transaction** (EDA #6): ``purchase_sum`` and the
  points columns repeat on every product row, so they are taken with ``max`` (any
  per-transaction value; they are identical within the group), never summed.
- **Points spent as magnitudes** (EDA #10): ``regular/express_points_spent`` are
  stored non-positive; silver stores their absolute value.
- **Items**: ``n_items`` is the number of product rows in the transaction;
  ``product_quantity`` is summed across product rows (EDA #8 keeps near-duplicate
  product rows). A transaction with every product quantity zero is kept and later
  flagged (EDA #9).
- **IDs are strings** (EDA #13): bronze already stores them as VARCHAR; silver keeps
  that.
- ``first_issue_date`` / ``first_redeem_date`` are **not** read (EDA #2, #3).

Output: ``<data_root>/silver/transactions/`` as Parquet, one row per transaction,
with the ``silver.transactions`` schema from the Shared contracts.

Usage::

    python features/silver.py --data-root data/x5

Exit codes: 0 OK; 1 validation failed (missing bronze); 2 configuration error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path
from typing import Any

import duckdb

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ingestion.x5_common import (  # noqa: E402
    ConfigError,
    atomic_write_json,
    config_get,
    data_root,
    load_config,
    resolve_path,
)

EXIT_OK = 0
EXIT_VALIDATION = 1
EXIT_CONFIG = 2

# silver.transactions schema (Shared contracts), column order fixed.
SILVER_COLUMNS = (
    "client_id",
    "transaction_id",
    "tx_ts",
    "purchase_sum",
    "store_id",
    "n_items",
    "product_quantity",
    "trn_sum_from_iss",
    "regular_points_received",
    "express_points_received",
    "regular_points_spent",
    "express_points_spent",
)


class SilverError(RuntimeError):
    """A silver build step failed; the run must stop."""


def _bronze_purchases_glob(bronze_root: Path) -> str:
    """Parquet glob for the partitioned bronze purchases table."""
    return f"{(bronze_root / 'purchases').as_posix()}/**/*.parquet"


def silver_select_sql(purchases_relation: str) -> str:
    """SQL that collapses bronze purchase product rows to one row per transaction.

    ``purchases_relation`` is any SQL expression usable in a FROM clause (a
    ``read_parquet(...)`` call in production, or a table name in tests).
    """
    return f"""
    SELECT
        client_id,
        transaction_id,
        max(transaction_datetime)                              AS tx_ts,
        max(purchase_sum)                                      AS purchase_sum,
        max(store_id)                                          AS store_id,
        count(*)                                               AS n_items,
        COALESCE(sum(product_quantity), 0.0)                   AS product_quantity,
        max(trn_sum_from_iss)                                  AS trn_sum_from_iss,
        max(regular_points_received)                           AS regular_points_received,
        max(express_points_received)                           AS express_points_received,
        abs(max(regular_points_spent))                         AS regular_points_spent,
        abs(max(express_points_spent))                         AS express_points_spent
    FROM {purchases_relation}
    GROUP BY client_id, transaction_id
    """


def build_silver(
    con: duckdb.DuckDBPyConnection,
    *,
    bronze_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Build silver transactions from bronze purchases; return a report."""
    purchases_dir = bronze_root / "purchases"
    if not purchases_dir.is_dir():
        raise SilverError(f"bronze purchases not found at {purchases_dir}")

    glob = _bronze_purchases_glob(bronze_root)
    purchases_relation = f"read_parquet('{glob}', hive_partitioning=true)"

    bronze_product_rows = int(
        con.execute(f"SELECT count(*) FROM {purchases_relation}").fetchone()[0]
    )
    select_sql = silver_select_sql(purchases_relation)

    out_dir = output_root / "transactions"
    staging = output_root / ".staging-transactions"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    con.execute(
        f"COPY ({select_sql}) TO '{(staging / 'data.parquet').as_posix()}' (FORMAT PARQUET)"
    )

    silver_rows = int(
        con.execute(
            f"SELECT count(*) FROM read_parquet('{(staging / 'data.parquet').as_posix()}')"
        ).fetchone()[0]
    )
    distinct_tx = int(
        con.execute(
            f"SELECT count(*) FROM ("
            f"SELECT 1 FROM {purchases_relation} GROUP BY client_id, transaction_id)"
        ).fetchone()[0]
    )
    if silver_rows != distinct_tx:
        shutil.rmtree(staging, ignore_errors=True)
        raise SilverError(
            f"silver rows ({silver_rows}) != distinct (client_id, transaction_id) pairs ({distinct_tx})"
        )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(out_dir)

    return {
        "layer": "silver",
        "table": "transactions",
        "bronze_product_rows": bronze_product_rows,
        "silver_transaction_rows": silver_rows,
        "columns": list(SILVER_COLUMNS),
        "output": str(out_dir),
    }


def run(
    *,
    config: dict[str, Any],
    data_root_override: str | None,
    output_override: str | None,
) -> tuple[int, dict[str, Any]]:
    root = data_root(config, data_root_override)
    bronze_root = root / config_get(config, "bronze.output_subdir", "bronze")
    output_root = (
        resolve_path(output_override) if output_override else root / "silver"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "bronze_dir": str(bronze_root),
        "output_dir": str(output_root),
        "errors": [],
    }
    con = duckdb.connect()
    code = EXIT_OK
    try:
        report["transactions"] = build_silver(
            con, bronze_root=bronze_root, output_root=output_root
        )
    except SilverError as exc:
        report["errors"].append(str(exc))
        code = EXIT_VALIDATION
    finally:
        con.close()

    report["status"] = "ok" if code == EXIT_OK else "failed"
    atomic_write_json(output_root / "_silver_report.json", report)
    return code, report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="X5 silver: bronze purchases -> cleaned transactions.")
    parser.add_argument("--config", default=None, help="default configs/x5/bronze.yaml")
    parser.add_argument("--data-root", default=None, help="override paths.data_root")
    parser.add_argument("--output-dir", default=None, help="override <data_root>/silver")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config_path = args.config or str(_REPO_ROOT / "configs" / "x5" / "bronze.yaml")
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        code, report = run(
            config=config,
            data_root_override=args.data_root,
            output_override=args.output_dir,
        )
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    if "transactions" in report:
        info = report["transactions"]
        print(
            f"[silver] bronze_product_rows={info['bronze_product_rows']:,} "
            f"silver_transaction_rows={info['silver_transaction_rows']:,}"
        )
    for err in report["errors"]:
        print(f"ERROR: {err}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
