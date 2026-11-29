"""Bronze layer for X5 RetailHero: raw CSV artifacts -> typed Parquet.

Owner: Tejas (work plan, "Bronze layer"). Input is the byte-for-byte artifact Ameya's
download step wrote (``<data_root>/downloads/<table>.csv[.gz]``). Output is typed Parquet
under ``<data_root>/bronze/<table>/``; ``purchases`` is partitioned by month.

Rules this module enforces:

* every source row is kept (row counts must equal the source; mismatch is an error);
* every column is read as text first, then cast, so IDs keep leading zeros;
* a value that fails its declared type becomes NULL and is counted in the bronze report
  (cleaning and dropping rows happen in silver, not here);
* the output directory is replaced in one step per table, so reruns are idempotent.

Usage::

    python ingestion/to_bronze.py                       # all tables from configs/x5/bronze.yaml
    python ingestion/to_bronze.py --tables purchases    # one table
    python ingestion/to_bronze.py --data-root /path/to/data/x5

Exit codes: 0 OK; 1 validation failed (missing file or column, row-count mismatch);
2 configuration error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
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
    configured_tables,
    data_root,
    load_config,
    resolve_path,
)

EXIT_OK = 0
EXIT_VALIDATION = 1
EXIT_CONFIG = 2

#: Declared bronze types, column by column, in source order. ID-like columns stay VARCHAR.
BRONZE_SCHEMA: dict[str, dict[str, str]] = {
    "uplift_train": {
        "client_id": "VARCHAR",
        "treatment_flg": "INTEGER",
        "target": "INTEGER",
    },
    "uplift_test": {
        "client_id": "VARCHAR",
    },
    "clients": {
        "client_id": "VARCHAR",
        "first_issue_date": "DATE",
        "first_redeem_date": "DATE",
        "age": "INTEGER",
        "gender": "VARCHAR",
    },
    "products": {
        "product_id": "VARCHAR",
        "level_1": "VARCHAR",
        "level_2": "VARCHAR",
        "level_3": "VARCHAR",
        "level_4": "VARCHAR",
        "segment_id": "VARCHAR",
        "brand_id": "VARCHAR",
        "vendor_id": "VARCHAR",
        "netto": "DOUBLE",
        "is_own_trademark": "INTEGER",
        "is_alcohol": "INTEGER",
    },
    "purchases": {
        "client_id": "VARCHAR",
        "transaction_id": "VARCHAR",
        "transaction_datetime": "TIMESTAMP",
        "regular_points_received": "DOUBLE",
        "express_points_received": "DOUBLE",
        "regular_points_spent": "DOUBLE",
        "express_points_spent": "DOUBLE",
        "purchase_sum": "DOUBLE",
        "store_id": "VARCHAR",
        "product_id": "VARCHAR",
        "product_quantity": "DOUBLE",
        "trn_sum_from_iss": "DOUBLE",
        "trn_sum_from_red": "DOUBLE",
    },
}


class BronzeError(RuntimeError):
    """A table failed a bronze check; the run must stop."""


def _find_source(input_dir: Path, table: str) -> Path | None:
    for name in (f"{table}.csv.gz", f"{table}.csv"):
        candidate = input_dir / name
        if candidate.is_file():
            return candidate
    return None


def _read_text_sql(path: Path) -> str:
    """SQL that reads the raw CSV with every column as text; empty fields become NULL."""
    return (
        f"read_csv('{path.as_posix()}', header=true, all_varchar=true, nullstr='', "
        "quote='\"', escape='\"', strict_mode=false, ignore_errors=false)"
    )


def _source_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM {_read_text_sql(path)}").fetchall()
    return [str(row[0]) for row in rows]


def _typed_select(table: str, source_columns: Sequence[str]) -> tuple[str, dict[str, str]]:
    """Return a SELECT list that casts each declared column with TRY_CAST, and the schema used."""
    schema = BRONZE_SCHEMA[table]
    missing = [c for c in schema if c not in source_columns]
    if missing:
        raise BronzeError(f"{table}: required column(s) missing from source: {', '.join(missing)}")
    exprs = []
    for column, dtype in schema.items():
        exprs.append(f'TRY_CAST(NULLIF(TRIM("{column}"), \'\') AS {dtype}) AS "{column}"')
    return ", ".join(exprs), schema


def _count_cast_failures(
    con: duckdb.DuckDBPyConnection, source_sql: str, schema: dict[str, str]
) -> dict[str, int]:
    """Per column: rows whose text was non-empty but could not be cast to the declared type."""
    failures: dict[str, int] = {}
    for column, dtype in schema.items():
        n = con.execute(
            f"SELECT count(*) FROM {source_sql} WHERE NULLIF(TRIM(\"{column}\"), '') IS NOT NULL "
            f"AND TRY_CAST(NULLIF(TRIM(\"{column}\"), '') AS {dtype}) IS NULL"
        ).fetchone()[0]
        if n:
            failures[column] = int(n)
    return failures


def _expected_rows_from_manifest(manifests_root: Path, table: str) -> int | None:
    """Row count from the newest raw-landing manifest for this table, if one exists."""
    table_dir = manifests_root / table
    if not table_dir.is_dir():
        return None
    candidates = sorted(table_dir.glob("ingest_date=*/manifest.json"))
    if not candidates:
        return None
    payload = json.loads(candidates[-1].read_text(encoding="utf-8"))
    value = payload.get("row_count")
    return int(value) if value is not None else None


def convert_table(
    con: duckdb.DuckDBPyConnection,
    *,
    table: str,
    source: Path,
    output_root: Path,
    manifests_root: Path,
    unknown_label: str,
) -> dict[str, Any]:
    """Convert one raw table to typed Parquet under ``output_root/<table>``; return its report."""
    started = time.monotonic()
    source_sql = _read_text_sql(source)
    select_list, schema = _typed_select(table, _source_columns(con, source))

    source_rows = int(con.execute(f"SELECT count(*) FROM {source_sql}").fetchone()[0])
    expected = _expected_rows_from_manifest(manifests_root, table)
    if expected is not None and expected != source_rows:
        raise BronzeError(
            f"{table}: source has {source_rows} rows but its raw-landing manifest says {expected}"
        )

    typed_sql = f"SELECT {select_list} FROM {source_sql}"
    cast_failures = _count_cast_failures(con, source_sql, schema)

    staging = output_root / f".staging-{table}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    partitions = 0
    if table == "purchases":
        label = unknown_label
        partitioned_sql = (
            f"SELECT *, COALESCE(strftime(transaction_datetime, '%Y-%m'), '{label}') AS ym FROM ({typed_sql})"
        )
        con.execute(
            f"COPY ({partitioned_sql}) TO '{staging.as_posix()}' "
            "(FORMAT PARQUET, PARTITION_BY (ym), OVERWRITE_OR_IGNORE)"
        )
        partitions = len([p for p in staging.iterdir() if p.is_dir() and p.name.startswith("ym=")])
    else:
        con.execute(f"COPY ({typed_sql}) TO '{(staging / 'data.parquet').as_posix()}' (FORMAT PARQUET)")

    if table == "purchases":
        parquet_glob = f"{staging.as_posix()}/**/*.parquet"
        bronze_rows = int(
            con.execute(
                f"SELECT count(*) FROM read_parquet('{parquet_glob}', hive_partitioning=true)"
            ).fetchone()[0]
        )
    else:
        bronze_rows = int(
            con.execute(
                f"SELECT count(*) FROM read_parquet('{(staging / 'data.parquet').as_posix()}')"
            ).fetchone()[0]
        )
    if bronze_rows != source_rows:
        shutil.rmtree(staging, ignore_errors=True)
        raise BronzeError(f"{table}: wrote {bronze_rows} rows from {source_rows} source rows")

    final = output_root / table
    if final.exists():
        shutil.rmtree(final)
    os.replace(staging, final)

    return {
        "table": table,
        "source_file": source.name,
        "source_rows": source_rows,
        "bronze_rows": bronze_rows,
        "row_count_matches_source": True,
        "manifest_rows_checked": expected is not None,
        "columns": list(schema.keys()),
        "types": schema,
        "cast_failures": cast_failures,
        "partitions": partitions if table == "purchases" else None,
        "output": final.name,
        "seconds": round(time.monotonic() - started, 2),
    }


def run(
    *,
    config: dict[str, Any],
    data_root_override: str | None,
    tables: Sequence[str] | None,
    output_override: str | None,
) -> tuple[int, dict[str, Any]]:
    root = data_root(config, data_root_override)
    input_dir = resolve_path(root / config_get(config, "bronze.input_subdir", "downloads"))
    output_root = (
        resolve_path(output_override)
        if output_override
        else root / config_get(config, "bronze.output_subdir", "bronze")
    )
    manifests_root = root / config_get(config, "bronze.manifests_subdir", "manifests")
    unknown_label = str(config_get(config, "bronze.partition_unknown_label", "unknown"))
    report_name = str(config_get(config, "bronze.report_file", "_bronze_report.json"))

    selected = list(tables) if tables else list(configured_tables(config))
    unknown = [t for t in selected if t not in BRONZE_SCHEMA]
    if unknown:
        raise ConfigError(f"no bronze schema for table(s): {', '.join(unknown)}")

    output_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "layer": "bronze",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "input_dir": str(input_dir),
        "output_dir": str(output_root),
        "tables": {},
        "errors": [],
    }
    con = duckdb.connect()
    code = EXIT_OK
    try:
        for table in selected:
            source = _find_source(input_dir, table)
            if source is None:
                report["errors"].append(f"{table}: no source file in {input_dir}")
                code = EXIT_VALIDATION
                continue
            try:
                report["tables"][table] = convert_table(
                    con,
                    table=table,
                    source=source,
                    output_root=output_root,
                    manifests_root=manifests_root,
                    unknown_label=unknown_label,
                )
            except BronzeError as exc:
                report["errors"].append(str(exc))
                code = EXIT_VALIDATION
    finally:
        con.close()

    report["status"] = "ok" if code == EXIT_OK else "failed"
    atomic_write_json(output_root / report_name, report)
    return code, report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="X5 bronze layer: raw CSV -> typed Parquet.")
    parser.add_argument("--config", default=None, help="default configs/x5/bronze.yaml")
    parser.add_argument("--data-root", default=None, help="override paths.data_root")
    parser.add_argument("--output-dir", default=None, help="override <data_root>/bronze")
    parser.add_argument("--tables", nargs="+", default=None, help="subset of tables to convert")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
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
            tables=args.tables,
            output_override=args.output_dir,
        )
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    for table, info in report["tables"].items():
        print(
            f"[{table}] source_rows={info['source_rows']:,} bronze_rows={info['bronze_rows']:,} "
            f"cast_failures={sum(info['cast_failures'].values())}"
        )
    for err in report["errors"]:
        print(f"ERROR: {err}", file=sys.stderr)
    print(
        f"report: {Path(report['output_dir']) / config_get(config, 'bronze.report_file', '_bronze_report.json')}"
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
