"""TEA-24: streaming consumer — batch-vs-stream agreement, dedup, snapshot."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from features.aggregates import FEATURE_NAMES, client_features_from_tx
from streaming.consumer.update_features import (
    ACKED,
    DUPLICATE,
    ConsumerValidationError,
    InMemoryClientStore,
    LocalSnapshotWriter,
    StreamConsumer,
    event_to_silver_row,
    parse_and_validate_event,
    transactions_frame,
    write_snapshot,
)

CUTOFF = "2019-03-19T00:00:00"
PROFILE = {"age": 41, "gender": "F"}


def make_event(
    client_id: str,
    tx_ts: str,
    purchase_sum: float,
    items: list[tuple[str, float, float]],
    points: tuple[float, float, float, float],
    store_id: str = "S1",
    event_id: str = "TX-1",
) -> bytes:
    event = {
        "event_id": event_id,
        "client_id": client_id,
        "tx_ts": tx_ts,
        "purchase_sum": purchase_sum,
        "store_id": store_id,
        "items": [{"product_id": pid, "quantity": qty, "amount": amt} for pid, qty, amt in items],
        "points": {
            "regular_received": points[0],
            "express_received": points[1],
            "regular_spent": points[2],
            "express_spent": points[3],
        },
        "schema_version": 1,
    }
    return json.dumps(event).encode("utf-8")


def silver_rows_for_client() -> list[dict]:
    """One client's transactions as Prathmesh's silver.py would emit them."""
    return [
        {
            "client_id": "C1",
            "transaction_id": "TX-1",
            "tx_ts": "2019-01-05T10:00:00",
            "purchase_sum": 120.0,
            "store_id": "S1",
            "n_items": 2,
            "product_quantity": 3.0,
            "regular_points_received": 10.0,
            "express_points_received": 4.0,
            "regular_points_spent": 0.0,
            "express_points_spent": 0.0,
        },
        {
            "client_id": "C1",
            "transaction_id": "TX-2",
            "tx_ts": "2019-02-11T09:30:00",
            "purchase_sum": 80.0,
            "store_id": "S2",
            "n_items": 1,
            "product_quantity": 1.0,
            "regular_points_received": 6.0,
            "express_points_received": 0.0,
            "regular_points_spent": 5.0,
            "express_points_spent": 2.0,
        },
        {
            "client_id": "C1",
            "transaction_id": "TX-3",
            "tx_ts": "2019-03-01T18:15:00",
            "purchase_sum": 200.5,
            "store_id": "S1",
            "n_items": 3,
            "product_quantity": 5.0,
            "regular_points_received": 20.0,
            "express_points_received": 8.0,
            "regular_points_spent": 0.0,
            "express_points_spent": 0.0,
        },
    ]


def consumer_store_events() -> list[bytes]:
    """The same transactions as contract events (points spent as stored: negative)."""
    return [
        make_event(
            "C1",
            "2019-01-05T10:00:00",
            120.0,
            [("P1", 1.0, 50.0), ("P2", 2.0, 70.0)],
            (10.0, 4.0, 0.0, 0.0),
            event_id="TX-1",
        ),
        make_event(
            "C1",
            "2019-02-11T09:30:00",
            80.0,
            [("P3", 1.0, 80.0)],
            (6.0, 0.0, -5.0, -2.0),
            store_id="S2",
            event_id="TX-2",
        ),
        make_event(
            "C1",
            "2019-03-01T18:15:00",
            200.5,
            [("P1", 2.0, 100.0), ("P4", 1.0, 60.0), ("P5", 2.0, 40.5)],
            (20.0, 8.0, 0.0, 0.0),
            event_id="TX-3",
        ),
    ]


def test_batch_and_stream_feature_values_are_identical():
    """Shared plan test: one client through batch vs stream gives the same 36 features."""
    silver = silver_rows_for_client()
    batch = client_features_from_tx(transactions_frame(silver), cutoff=CUTOFF, profile=PROFILE)

    consumer = StreamConsumer(store=InMemoryClientStore(), profiles={"C1": PROFILE}, cutoff=CUTOFF)
    for raw in consumer_store_events():
        assert consumer.process_event(raw) == ACKED

    streamed = consumer.latest_features["C1"]
    for name in FEATURE_NAMES:
        if pd.isna(batch[name]) or pd.isna(streamed[name]):
            assert pd.isna(batch[name]) and pd.isna(streamed[name]), f"{name}: NaN mismatch"
        else:
            assert streamed[name] == pytest.approx(batch[name]), f"{name} differs"


def test_event_to_silver_row_matches_silver_collapse():
    event = parse_and_validate_event(consumer_store_events()[1])
    row = event_to_silver_row(event)
    expected = silver_rows_for_client()[1]
    assert row["n_items"] == expected["n_items"]
    assert row["product_quantity"] == expected["product_quantity"]
    # Points spent published as-source (negative) become magnitudes, as in silver.
    assert row["regular_points_spent"] == 5.0
    assert row["express_points_spent"] == 2.0


def test_duplicate_event_id_is_acked_once_but_not_double_counted():
    consumer = StreamConsumer(store=InMemoryClientStore(), profiles={"C1": PROFILE}, cutoff=CUTOFF)
    raw = consumer_store_events()[0]
    assert consumer.process_event(raw) == ACKED
    assert consumer.process_event(raw) == DUPLICATE
    rows = consumer.store.client_rows("C1")
    assert len(rows) == 1
    assert consumer.events_seen == 1
    assert consumer.events_duplicate == 1


def test_invalid_message_raises_and_counts_nacked():
    consumer = StreamConsumer(store=InMemoryClientStore(), cutoff=CUTOFF)
    with pytest.raises(ConsumerValidationError):
        consumer.process_event(b"not json")
    assert consumer.events_nacked == 1
    with pytest.raises(ConsumerValidationError):
        consumer.process_event(json.dumps({"event_id": "X"}).encode())
    assert consumer.events_nacked == 2


def test_invalid_schema_version_raises():
    event = {
        "event_id": "TX-9",
        "client_id": "C1",
        "tx_ts": "2019-01-01T00:00:00",
        "purchase_sum": 1.0,
        "store_id": "S1",
        "items": [{"product_id": "P", "quantity": 1.0, "amount": 1.0}],
        "points": {
            "regular_received": 0.0,
            "express_received": 0.0,
            "regular_spent": 0.0,
            "express_spent": 0.0,
        },
        "schema_version": 999,
    }
    with pytest.raises(ConsumerValidationError):
        parse_and_validate_event(json.dumps(event).encode())


def test_snapshot_writes_only_dirty_clients(tmp_path: Path):
    consumer = StreamConsumer(store=InMemoryClientStore(), profiles={"C1": PROFILE}, cutoff=CUTOFF)
    for raw in consumer_store_events():
        consumer.process_event(raw)

    writer = LocalSnapshotWriter(tmp_path / "online")
    when = dt.datetime(2019, 3, 19, 12, 30, tzinfo=dt.timezone.utc)
    path = write_snapshot(consumer, writer, wall_time=when)
    assert path is not None
    frame = pd.read_parquet(path)
    assert list(frame.columns) == ["client_id", *FEATURE_NAMES, "feature_version"]
    assert frame["client_id"].tolist() == ["C1"]
    assert frame.iloc[0]["total_spend"] == pytest.approx(400.5)
    # Second snapshot with nothing dirty writes nothing.
    assert write_snapshot(consumer, writer, wall_time=when) is None


def test_event_after_cutoff_does_not_change_features():
    consumer = StreamConsumer(store=InMemoryClientStore(), profiles={"C1": PROFILE}, cutoff=CUTOFF)
    consumer.process_event(consumer_store_events()[0])
    before = dict(consumer.latest_features["C1"])
    late = make_event(
        "C1", "2019-04-01T00:00:00", 999.0, [("PX", 1.0, 999.0)], (0.0, 0.0, 0.0, 0.0), event_id="TX-LATE"
    )
    assert consumer.process_event(late) == ACKED  # stored, but after cutoff
    after = consumer.latest_features["C1"]
    assert after["total_spend"] == pytest.approx(before["total_spend"])
