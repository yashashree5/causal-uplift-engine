"""Tests for streaming/sink/raw_sink.py (TEA-23)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from streaming.sink.raw_sink import (
    LocalArchiveWriter,
    ReceivedMessage,
    SinkValidationError,
    archive_batch,
    main,
    parse_and_validate_event,
)


def _sample_event(event_id: str = "tx-1", tx_ts: str = "2019-01-15T18:42:00") -> bytes:
    payload = {
        "event_id": event_id,
        "client_id": "0001234567",
        "tx_ts": tx_ts,
        "purchase_sum": 512.3,
        "store_id": "st-1",
        "items": [{"product_id": "p-1", "quantity": 1.0, "amount": 99.0}],
        "points": {
            "regular_received": 5.1,
            "express_received": 0.0,
            "regular_spent": 0.0,
            "express_spent": 0.0,
        },
        "schema_version": 1,
    }
    return json.dumps(payload).encode("utf-8")


def test_parse_and_validate_event_extracts_date():
    event, event_date = parse_and_validate_event(_sample_event(tx_ts="2019-02-03T09:11:00"))
    assert event["event_id"] == "tx-1"
    assert event_date == "2019-02-03"


def test_parse_rejects_bad_json_missing_fields_and_wrong_version():
    with pytest.raises(SinkValidationError, match="invalid JSON"):
        parse_and_validate_event(b"{not-json")

    bad_missing = json.dumps({"event_id": "1"}).encode("utf-8")
    with pytest.raises(SinkValidationError, match="missing required"):
        parse_and_validate_event(bad_missing)

    bad_ver = json.loads(_sample_event())
    bad_ver["schema_version"] = 99
    with pytest.raises(SinkValidationError, match="unsupported schema_version"):
        parse_and_validate_event(json.dumps(bad_ver).encode("utf-8"))


def test_archive_batch_partitions_by_date_and_nacks_invalid(tmp_path: Path):
    writer = LocalArchiveWriter(tmp_path)
    msgs = [
        ReceivedMessage(ack_id="a1", data=_sample_event("tx-1", "2019-01-15T10:00:00"), attributes={}),
        ReceivedMessage(ack_id="a2", data=_sample_event("tx-2", "2019-01-16T11:00:00"), attributes={}),
        ReceivedMessage(ack_id="a3", data=_sample_event("tx-3", "2019-01-15T22:30:00"), attributes={}),
        ReceivedMessage(ack_id="bad1", data=b"not-json", attributes={}),
    ]
    res = archive_batch(msgs, writer=writer, batch_id="testbatch")
    assert res["acked"] == 3
    assert res["nacked"] == 1
    assert res["ack_ids"] == ["a1", "a2", "a3"]
    assert res["nack_ids"] == ["bad1"]

    day15 = tmp_path / "raw/stream/transactions/dt=2019-01-15/events-testbatch.jsonl"
    day16 = tmp_path / "raw/stream/transactions/dt=2019-01-16/events-testbatch.jsonl"
    assert day15.is_file()
    assert day16.is_file()
    assert len(day15.read_text(encoding="utf-8").strip().splitlines()) == 2
    assert len(day16.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_sink_cli_dry_run(capsys):
    code = main(["--project", "demo-x5", "--bucket", "demo-x5-x5", "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "x5-raw-sink" in out
    assert "demo-x5-x5" in out
