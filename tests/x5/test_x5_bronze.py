"""Tests for ingestion/to_bronze.py (TEA-20). Synthetic data only; never the real dataset."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import duckdb
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from x5_fixtures import build_tiny_x5  # noqa: E402

from ingestion import to_bronze as bronze  # noqa: E402
from ingestion.x5_common import load_config  # noqa: E402

BRONZE_CONFIG = REPO_ROOT / "configs" / "x5" / "bronze.yaml"


def _config():
    return load_config(BRONZE_CONFIG)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture()
def tiny_root(tmp_path: Path) -> Path:
    """A data root with gzip-compressed raw artifacts, as download_x5.py leaves them."""
    root = tmp_path / "data"
    build_tiny_x5(root / "downloads", gzip_files=True)
    return root


def test_every_row_kept_and_counts_match_source(tiny_root: Path):
    code, report = bronze.run(
        config=_config(), data_root_override=str(tiny_root), tables=None, output_override=None
    )
    assert code == bronze.EXIT_OK, report["errors"]
    assert report["status"] == "ok"

    downloads = tiny_root / "downloads"
    for table, info in report["tables"].items():
        source_rows = len(_csv_rows(downloads / f"{table}.csv.gz"))
        assert info["source_rows"] == source_rows
        assert info["bronze_rows"] == source_rows
        assert info["row_count_matches_source"] is True


def test_ids_keep_leading_zeros_and_are_strings(tiny_root: Path):
    code, _ = bronze.run(
        config=_config(), data_root_override=str(tiny_root), tables=["clients"], output_override=None
    )
    assert code == bronze.EXIT_OK

    raw_ids = {row["client_id"] for row in _csv_rows(tiny_root / "downloads" / "clients.csv.gz")}
    assert any(cid.startswith("0") for cid in raw_ids), "fixture should contain leading-zero IDs"

    parquet = tiny_root / "bronze" / "clients" / "data.parquet"
    con = duckdb.connect()
    try:
        dtype = con.execute(
            f"DESCRIBE SELECT client_id FROM read_parquet('{parquet.as_posix()}')"
        ).fetchone()[1]
        bronze_ids = {
            row[0]
            for row in con.execute(f"SELECT client_id FROM read_parquet('{parquet.as_posix()}')").fetchall()
        }
    finally:
        con.close()
    assert dtype == "VARCHAR"
    assert bronze_ids == raw_ids


def test_purchases_partitioned_by_month_and_typed(tiny_root: Path):
    code, report = bronze.run(
        config=_config(), data_root_override=str(tiny_root), tables=["purchases"], output_override=None
    )
    assert code == bronze.EXIT_OK, report["errors"]
    info = report["tables"]["purchases"]
    assert info["partitions"] and info["partitions"] >= 1

    out = tiny_root / "bronze" / "purchases"
    partition_dirs = sorted(p.name for p in out.iterdir() if p.is_dir())
    assert partition_dirs, "expected hive partition folders"
    assert all(name.startswith("ym=") for name in partition_dirs)

    con = duckdb.connect()
    try:
        types = dict(
            (row[0], row[1])
            for row in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{out.as_posix()}/**/*.parquet', hive_partitioning=true)"
            ).fetchall()
        )
        total = con.execute(
            f"SELECT count(*) FROM read_parquet('{out.as_posix()}/**/*.parquet', hive_partitioning=true)"
        ).fetchone()[0]
    finally:
        con.close()
    assert types["transaction_datetime"] == "TIMESTAMP"
    assert types["purchase_sum"] == "DOUBLE"
    assert types["client_id"] == "VARCHAR"
    assert total == info["source_rows"]


def test_bad_values_become_null_and_are_counted_not_dropped(tmp_path: Path):
    root = tmp_path / "data"
    _write_csv(
        root / "downloads" / "clients.csv",
        ["client_id", "first_issue_date", "first_redeem_date", "age", "gender"],
        [
            ["0001", "2017-05-01", "2017-05-02", "34", "U"],
            ["0002", "2017-05-03", "2017-05-04", "n/a", "F"],
            ["0003", "not-a-date", "", "", "M"],
        ],
    )
    code, report = bronze.run(
        config=_config(), data_root_override=str(root), tables=["clients"], output_override=None
    )
    assert code == bronze.EXIT_OK, report["errors"]
    info = report["tables"]["clients"]
    assert info["bronze_rows"] == 3
    assert info["cast_failures"] == {"age": 1, "first_issue_date": 1}

    con = duckdb.connect()
    try:
        ages = dict(
            con.execute(
                f"SELECT client_id, age FROM read_parquet('{(root / 'bronze' / 'clients' / 'data.parquet').as_posix()}')"
            ).fetchall()
        )
    finally:
        con.close()
    assert ages == {"0001": 34, "0002": None, "0003": None}


def test_manifest_row_count_mismatch_fails(tmp_path: Path):
    root = tmp_path / "data"
    _write_csv(
        root / "downloads" / "uplift_test.csv",
        ["client_id"],
        [["0001"], ["0002"], ["0003"]],
    )
    manifest = root / "manifests" / "uplift_test" / "ingest_date=2026-11-28" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"row_count": 5}), encoding="utf-8")

    code, report = bronze.run(
        config=_config(), data_root_override=str(root), tables=["uplift_test"], output_override=None
    )
    assert code == bronze.EXIT_VALIDATION
    assert report["status"] == "failed"
    assert any("manifest says 5" in err for err in report["errors"])
    assert "uplift_test" not in report["tables"]
    assert not (root / "bronze" / "uplift_test").exists()


def test_missing_required_column_fails(tmp_path: Path):
    root = tmp_path / "data"
    _write_csv(
        root / "downloads" / "clients.csv",
        ["client_id", "first_issue_date", "first_redeem_date", "age"],
        [["0001", "2017-05-01", "2017-05-02", "34"]],
    )
    code, report = bronze.run(
        config=_config(), data_root_override=str(root), tables=["clients"], output_override=None
    )
    assert code == bronze.EXIT_VALIDATION
    assert any("gender" in err for err in report["errors"])


def test_missing_source_file_fails(tmp_path: Path):
    code, report = bronze.run(
        config=_config(), data_root_override=str(tmp_path / "empty"), tables=["clients"], output_override=None
    )
    assert code == bronze.EXIT_VALIDATION
    assert any("no source file" in err for err in report["errors"])


def test_rerun_is_idempotent(tiny_root: Path):
    first_code, first = bronze.run(
        config=_config(), data_root_override=str(tiny_root), tables=None, output_override=None
    )
    second_code, second = bronze.run(
        config=_config(), data_root_override=str(tiny_root), tables=None, output_override=None
    )
    assert first_code == second_code == bronze.EXIT_OK
    for table in first["tables"]:
        assert first["tables"][table]["bronze_rows"] == second["tables"][table]["bronze_rows"]
    leftovers = [p.name for p in (tiny_root / "bronze").iterdir() if p.name.startswith(".staging-")]
    assert leftovers == []


def test_cli_returns_config_error_for_unknown_table(tmp_path: Path, capsys):
    code = bronze.main(["--data-root", str(tmp_path / "data"), "--tables", "not_a_table"])
    assert code == bronze.EXIT_CONFIG
    assert "not_a_table" in capsys.readouterr().err
