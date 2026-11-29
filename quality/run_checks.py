"""Gold data-quality runner for X5 (DAG task ``gold_quality``).

Owner: Prathmesh. Loads the silver and gold tables and runs the pure checks in
``quality.checks`` against them, then exits non-zero if any check failed so the
Airflow DAG stops loudly. The leakage check is skipped (not failed) when
``campaign.cutoff`` is unset (EDA #1).

Usage::

    python quality/run_checks.py --data-root data/x5 --version v1

Exit codes: 0 all checks pass (or are skipped); 1 a check failed or an input is
missing; 2 configuration error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
)
from quality.checks import QualityCheckError, assert_gold_quality, run_gold_checks  # noqa: E402


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run gold data-quality checks on the X5 tables.")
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
    bronze_root = root / config_get(config, "bronze.output_subdir", "bronze")
    silver_glob = f"{(root / 'silver' / 'transactions').as_posix()}/**/*.parquet"
    features_path = (
        root / "gold" / "client_features" / f"version={args.version}" / "data.parquet"
    )
    labels_path = root / "gold" / "labels" / "data.parquet"

    for path, label in (
        (features_path, "gold client_features"),
        (labels_path, "gold labels"),
    ):
        if not path.is_file():
            print(f"ERROR: {label} not found at {path}", file=sys.stderr)
            return 1

    con = duckdb.connect()
    try:
        silver = con.execute(f"SELECT * FROM read_parquet('{silver_glob}')").fetchdf()
        gold_features = con.execute(
            f"SELECT * FROM read_parquet('{features_path.as_posix()}')"
        ).fetchdf()
        labels = con.execute(
            f"SELECT * FROM read_parquet('{labels_path.as_posix()}')"
        ).fetchdf()
        bronze_purchases_glob = f"{(bronze_root / 'purchases').as_posix()}/**/*.parquet"
        bronze_tx_count = int(
            con.execute(
                "SELECT count(*) FROM ("
                f"SELECT 1 FROM read_parquet('{bronze_purchases_glob}', hive_partitioning=true) "
                "GROUP BY client_id, transaction_id)"
            ).fetchone()[0]
        )
    finally:
        con.close()

    cutoff = config_get(config, "campaign.cutoff")  # None -> leakage check is skipped

    results = run_gold_checks(
        silver=silver,
        gold_features=gold_features,
        labels=labels,
        bronze_row_count=bronze_tx_count,
        cutoff=cutoff,
    )

    for r in results:
        status = "SKIP" if r.skipped else ("PASS" if r.passed else "FAIL")
        print(f"[{status}] {r.name}: {r.detail}")

    report = {
        "layer": "gold",
        "version": args.version,
        "cutoff_configured": cutoff is not None,
        "results": [
            {"name": r.name, "passed": r.passed, "detail": r.detail} for r in results
        ],
    }
    atomic_write_json(root / "gold" / "_quality_report.json", report)

    try:
        assert_gold_quality(results)
    except QualityCheckError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("gold_quality OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
