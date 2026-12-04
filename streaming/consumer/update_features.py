"""X5 streaming consumer: per-client feature updates from transactions (TEA-24).

Subscribes to the ``x5-features`` subscription (topic ``x5-transactions``),
keeps each client's transactions so far in Redis, recomputes that client's
features on every event with :mod:`features.aggregates` (the same code the batch
path runs, so batch and stream must agree — TEA-27), and writes an hourly
snapshot of feature rows to ``online/client_features/`` (local directory or
GCS). Invalid messages are nacked so Pub/Sub routes them to the DLQ.

Usage::

    # Rehearse locally against the Pub/Sub emulator + local Redis
    PUBSUB_EMULATOR_HOST=localhost:8085 python streaming/consumer/update_features.py \\
        --project demo-x5 --local-output-dir /tmp/online --data-root data/x5 \\
        --cutoff 2019-03-19T00:00:00

    # Live consumer writing into the GCS bucket
    python streaming/consumer/update_features.py \\
        --project <project-id> --bucket <project-id>-x5 --data-root data/x5 \\
        --cutoff <campaign cutoff>

Design notes (details in README.md next to this file):
- Event -> silver row conversion mirrors ``features/silver.py`` exactly:
  ``n_items`` = product-row count, ``product_quantity`` summed,
  points-spent stored as magnitudes. This is what makes TEA-27 pass.
- Deduplication is by ``event_id`` (stable, at-least-once delivery). The
  producer disambiguates ids shared by 28 transaction pairs
  (``<transaction_id>-<client_id>``), so dedup keys never collide across clients.
- The cutoff must match the batch build (``campaign.cutoff`` from
  ``configs/x5/x5.yaml``, or the provisional max-tx_ts anchor). Pass the same
  ``--cutoff`` the gold build used; otherwise recency features will differ.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd  # noqa: E402

from features.aggregates import (  # noqa: E402
    FEATURE_NAMES,
    FEATURE_VERSION,
    client_features_from_tx,
)
from ingestion.x5_common import ConfigError, config_get, load_config  # noqa: E402
from streaming.producer.events import EVENT_FIELDS, SCHEMA_VERSION, validate_event  # noqa: E402

DEFAULT_CONFIG = _REPO_ROOT / "configs" / "x5" / "consumer.yaml"

# Silver columns the aggregates library reads (features/silver.py contract).
_SILVER_FEATURE_COLUMNS = (
    "tx_ts",
    "purchase_sum",
    "store_id",
    "n_items",
    "product_quantity",
    "regular_points_received",
    "express_points_received",
    "regular_points_spent",
    "express_points_spent",
)

# Status strings returned by StreamConsumer.process_event.
ACKED = "acked"
DUPLICATE = "duplicate"
NACKED = "nacked"


class ConsumerValidationError(ValueError):
    """Incoming Pub/Sub message does not match the schema_version 1 event contract."""


@dataclass
class ReceivedMessage:
    """Minimal message wrapper decoupled from google-cloud-pubsub for unit tests."""

    ack_id: str
    data: bytes
    attributes: Mapping[str, str]


# ---------------------------------------------------------------------------
# Event parsing -> silver row (must mirror features/silver.py)


def parse_and_validate_event(raw: bytes) -> dict[str, Any]:
    """Decode a JSON event and check it against the shared contract.

    Raises :class:`ConsumerValidationError` for malformed JSON, missing
    fields, unsupported ``schema_version``, or any :func:`validate_event`
    violation. The caller nacks these messages so they dead-letter.
    """
    try:
        event = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConsumerValidationError(f"invalid JSON payload: {exc}") from exc
    if not isinstance(event, dict):
        raise ConsumerValidationError("event payload must be a JSON object")
    missing = [f for f in EVENT_FIELDS if f not in event]
    if missing:
        raise ConsumerValidationError(f"missing required event field(s): {', '.join(missing)}")
    if event.get("schema_version") != SCHEMA_VERSION:
        raise ConsumerValidationError(
            f"unsupported schema_version: {event.get('schema_version')!r} (expected {SCHEMA_VERSION})"
        )
    problems = validate_event(event)
    if problems:
        raise ConsumerValidationError("; ".join(problems))
    return event


def event_to_silver_row(event: Mapping[str, Any]) -> dict[str, Any]:
    """Collapse one contract event into a ``silver.transactions`` row.

    Mirrors ``silver_select_sql`` (features/silver.py): ``purchase_sum`` and
    the points columns are per-transaction values taken once; ``n_items`` is
    the product-row count and ``product_quantity`` sums the items; points
    spent are stored as magnitudes (the producer publishes them ``as_source``
    per ``configs/x5/replay.yaml``, silver applies ``abs``). Dropping or
    re-deriving anything differently here breaks the TEA-27 consistency
    check, so this function is covered by a batch-vs-stream unit test.
    """
    items = event["items"]
    points = event["points"]
    return {
        "client_id": str(event["client_id"]),
        "transaction_id": str(event["event_id"]),
        "tx_ts": event["tx_ts"],
        "purchase_sum": float(event["purchase_sum"]),
        "store_id": str(event["store_id"]),
        "n_items": int(len(items)),
        "product_quantity": float(sum(float(item["quantity"]) for item in items)),
        "regular_points_received": float(points["regular_received"]),
        "express_points_received": float(points["express_received"]),
        "regular_points_spent": abs(float(points["regular_spent"])),
        "express_points_spent": abs(float(points["express_spent"])),
    }


def transactions_frame(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Build the DataFrame ``client_features_from_tx`` expects from silver rows."""
    if not rows:
        return pd.DataFrame(columns=list(_SILVER_FEATURE_COLUMNS))
    frame = pd.DataFrame(list(rows), columns=list(_SILVER_FEATURE_COLUMNS))
    frame["tx_ts"] = pd.to_datetime(frame["tx_ts"])
    for col in (
        "purchase_sum",
        "n_items",
        "product_quantity",
        "regular_points_received",
        "express_points_received",
        "regular_points_spent",
        "express_points_spent",
    ):
        frame[col] = frame[col].astype(float)
    return frame


def load_profiles(
    data_root: str | Path | None,
    clients_parquet: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load ``{client_id: {age, gender}}`` from bronze clients (same source as gold).

    The aggregates library needs the profile for the age/gender features;
    without one the batch path would give ``age_invalid=1`` and zeroed gender
    flags, so the stream must read the same ``bronze/clients`` table. Returns
    ``{}`` when no clients table is found (documented behaviour: all profiles
    missing, matching a batch build with no profile input).
    """
    if clients_parquet:
        glob = clients_parquet
    elif data_root:
        glob = f"{(Path(data_root) / 'bronze' / 'clients').as_posix()}/**/*.parquet"
    else:
        return {}
    try:
        import duckdb

        con = duckdb.connect()
        try:
            rows = con.execute(f"SELECT client_id, age, gender FROM read_parquet('{glob}')").fetchall()
        finally:
            con.close()
    except Exception:  # noqa: BLE001 — no table yet (e.g. tests), profiles stay empty.
        return {}
    return {str(cid): {"age": age, "gender": gender} for cid, age, gender in rows}


# ---------------------------------------------------------------------------
# Per-client transaction stores


class ClientStateStore(Protocol):
    def add_transaction(self, client_id: str, event_id: str, row: Mapping[str, Any]) -> bool:
        """Persist one transaction; True if new, False if event_id already seen."""
        ...


class InMemoryClientStore:
    """Dict-backed store for unit tests and dry runs (no Redis needed)."""

    def __init__(self) -> None:
        self._txs: dict[str, list[dict[str, Any]]] = {}
        self._seen: dict[str, set[str]] = {}

    def add_transaction(self, client_id: str, event_id: str, row: Mapping[str, Any]) -> bool:
        seen = self._seen.setdefault(client_id, set())
        if event_id in seen:
            return False
        seen.add(event_id)
        self._txs.setdefault(client_id, []).append(dict(row))
        return True

    def client_rows(self, client_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._txs.get(client_id, [])]

    def is_seen(self, client_id: str, event_id: str) -> bool:
        return event_id in self._seen.get(client_id, set())


class RedisClientStore:
    """Redis-backed per-client history (production). Keys per client::

    client:seen:{client_id}  -- set of event_ids (dedup)
    client:txs:{client_id}   -- list of silver rows as JSON
    """

    def __init__(self, redis_url: str) -> None:
        import redis  # lazy: keeps CI/tests free of the dependency

        self._redis = redis.Redis.from_url(redis_url, decode_responses=True)

    def add_transaction(self, client_id: str, event_id: str, row: Mapping[str, Any]) -> bool:
        added = self._redis.sadd(f"client:seen:{client_id}", event_id)
        if not added:
            return False
        self._redis.rpush(f"client:txs:{client_id}", json.dumps(row, default=str))
        return True

    def client_rows(self, client_id: str) -> list[dict[str, Any]]:
        raw = self._redis.lrange(f"client:txs:{client_id}", 0, -1)
        return [json.loads(item) for item in raw]

    def is_seen(self, client_id: str, event_id: str) -> bool:
        return bool(self._redis.sismember(f"client:seen:{client_id}", event_id))


# ---------------------------------------------------------------------------
# Snapshot writers (online/client_features/)


class SnapshotWriter(Protocol):
    def write_snapshot(self, rows: Sequence[dict[str, Any]], *, wall_time: dt.datetime, tag: str) -> str: ...


def _frame_from_rows(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    cols = ["client_id", *FEATURE_NAMES, "feature_version"]
    return pd.DataFrame(rows, columns=cols)


def _snapshot_objects(payload: bytes, tag: str, wall_time: dt.datetime) -> tuple[str, str]:
    partition = f"dt={wall_time.strftime('%Y-%m-%d')}/hour={wall_time.strftime('%H')}"
    return (
        f"{partition}/data_{tag}.parquet",
        f"{partition}/_snapshot_report.json",
    )


class LocalSnapshotWriter:
    """Writes online/client_features snapshots under a local directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def write_snapshot(self, rows: Sequence[dict[str, Any]], *, wall_time: dt.datetime, tag: str) -> str:
        relative, report_relative = _snapshot_objects(b"", tag, wall_time)
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        _frame_from_rows(rows).to_parquet(target, index=False)
        report = {
            "layer": "online",
            "table": "client_features",
            "rows": len(rows),
            "wall_time": wall_time.isoformat(),
            "snapshot": relative,
        }
        (self.root / report_relative).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return str(target)


class GCSSnapshotWriter:
    """Writes snapshots to ``gs://<bucket>/online/client_features/`` (ADC only)."""

    def __init__(self, bucket_name: str, object_prefix: str = "online/client_features") -> None:
        from google.cloud import storage

        self._bucket = storage.Client().bucket(bucket_name)
        self._prefix = object_prefix.strip("/")

    def write_snapshot(self, rows: Sequence[dict[str, Any]], *, wall_time: dt.datetime, tag: str) -> str:
        import io

        relative, report_name = _snapshot_objects(b"", tag, wall_time)
        buffer = io.BytesIO()
        _frame_from_rows(rows).to_parquet(buffer, index=False)
        object_name = f"{self._prefix}/{relative}"
        self._bucket.blob(object_name).upload_from_string(
            buffer.getvalue(), content_type="application/x-parquet"
        )
        report = {
            "layer": "online",
            "table": "client_features",
            "rows": len(rows),
            "wall_time": wall_time.isoformat(),
            "snapshot": object_name,
        }
        self._bucket.blob(f"{self._prefix}/{report_name}").upload_from_string(
            json.dumps(report, indent=2), content_type="application/json"
        )
        return f"gs://{self._bucket.name}/{object_name}"


# ---------------------------------------------------------------------------
# Consumer core


@dataclass
class StreamConsumer:
    """Event path: validate -> dedup/store -> recompute features -> snapshot."""

    store: ClientStateStore
    profiles: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    cutoff: dt.datetime | str | pd.Timestamp | None = None
    feature_version: str = FEATURE_VERSION
    latest_features: dict[str, dict[str, Any]] = field(default_factory=dict)
    dirty_clients: set[str] = field(default_factory=set)
    events_seen: int = 0
    events_duplicate: int = 0
    events_nacked: int = 0
    events_store_errors: int = 0

    def _effective_cutoff(self, rows: list[dict[str, Any]]) -> Any:
        if self.cutoff is not None:
            return self.cutoff
        # No campaign cutoff configured: provisional anchor (same rule as
        # features/_gold_common.resolve_cutoff) — latest known purchase + 1us.
        if not rows:
            return dt.datetime.max
        return max(pd.to_datetime(r["tx_ts"]) for r in rows) + pd.Timedelta(microseconds=1)

    def process_event(self, raw: bytes) -> str:
        """Process one raw message; returns ACKED / DUPLICATE / NACKED."""
        try:
            event = parse_and_validate_event(raw)
        except ConsumerValidationError:
            self.events_nacked += 1
            raise
        client_id = str(event["client_id"])
        event_id = str(event["event_id"])
        row = event_to_silver_row(event)
        try:
            added = self.store.add_transaction(client_id, event_id, row)
        except Exception:  # noqa: BLE001 — transient store failure: nack for redelivery.
            self.events_store_errors += 1
            raise
        if not added:
            self.events_duplicate += 1
            return DUPLICATE
        tx_rows = (
            self.store.client_rows(client_id)
            if isinstance(self.store, (InMemoryClientStore, RedisClientStore))
            else list(getattr(self.store, "_txs", {}).get(client_id, []))
        )
        # Recompute with the shared library, exactly as the batch path does.
        frame = transactions_frame(tx_rows)
        feats = client_features_from_tx(
            frame,
            cutoff=self._effective_cutoff(tx_rows),
            profile=self.profiles.get(client_id),
        )
        self.latest_features[client_id] = {
            "client_id": client_id,
            **feats,
            "feature_version": self.feature_version,
        }
        self.dirty_clients.add(client_id)
        self.events_seen += 1
        return ACKED

    def snapshot_rows(self) -> list[dict[str, Any]]:
        """Feature rows for dirty clients, in client order; clears the dirty set."""
        rows = [self.latest_features[cid] for cid in sorted(self.dirty_clients)]
        self.dirty_clients.clear()
        return rows


def write_snapshot(
    consumer: StreamConsumer,
    writer: SnapshotWriter,
    *,
    wall_time: dt.datetime | None = None,
) -> str | None:
    """Write the current snapshot of dirty clients; None when nothing is dirty."""
    rows = consumer.snapshot_rows()
    if not rows:
        return None
    return writer.write_snapshot(
        rows, wall_time=wall_time or dt.datetime.now(dt.timezone.utc), tag=uuid.uuid4().hex[:8]
    )


# ---------------------------------------------------------------------------
# Pub/Sub pull loop


def pull_and_consume(
    *,
    project: str,
    subscription: str,
    consumer: StreamConsumer,
    writer: SnapshotWriter,
    max_messages: int | None = None,
    pull_max_messages: int = 100,
    pull_timeout_s: float = 5.0,
    snapshot_interval_s: float = 3600.0,
) -> dict[str, int | float]:
    """Pull from Pub/Sub, update features, ack/nack, and snapshot hourly.

    Poison messages (validation errors) are nacked so they dead-letter after
    the subscription's maxDeliveryAttempts. Transient errors (e.g. Redis
    unavailable) are left unacked — the ack deadline provides backoff, and
    immediately nacking would burn all delivery attempts and send good
    messages to the DLQ. Bounded runs (``max_messages`` set) stop after
    several consecutive empty polls, so a briefly stalled ordering key or a
    leased batch does not end the run early.
    """
    from google.api_core.exceptions import DeadlineExceeded
    from google.cloud import pubsub_v1

    subscriber = pubsub_v1.SubscriberClient()
    sub_path = subscriber.subscription_path(project, subscription)
    total_acked = total_duplicate = total_nacked = total_transient_errors = 0
    snapshots_written = 0
    last_snapshot = time.monotonic()
    started = time.monotonic()
    empty_polls = 0
    transient_traceback_logged = False

    while max_messages is None or (total_acked + total_duplicate + total_nacked) < max_messages:
        limit = pull_max_messages
        if max_messages is not None:
            limit = min(limit, max_messages - (total_acked + total_duplicate + total_nacked))
        try:
            response = subscriber.pull(
                request={"subscription": sub_path, "max_messages": limit},
                timeout=pull_timeout_s,
            )
        except DeadlineExceeded:
            empty_polls += 1
            if max_messages is not None and empty_polls >= 12:
                break
            continue
        received = response.received_messages
        empty_polls = empty_polls + 1 if not received else 0
        if received:
            ack_ids: list[str] = []
            nack_ids: list[str] = []
            for entry in received:
                try:
                    status = consumer.process_event(bytes(entry.message.data))
                except ConsumerValidationError:
                    nack_ids.append(entry.ack_id)
                    total_nacked += 1
                    continue
                except Exception:  # noqa: BLE001 — transient: leave unacked (deadline = backoff).
                    total_transient_errors += 1
                    if not transient_traceback_logged:
                        import traceback

                        traceback.print_exc()
                        transient_traceback_logged = True
                    continue
                ack_ids.append(entry.ack_id)
                if status == DUPLICATE:
                    total_duplicate += 1
                else:
                    total_acked += 1
            if ack_ids:
                subscriber.acknowledge(request={"subscription": sub_path, "ack_ids": ack_ids})
            if nack_ids:
                subscriber.modify_ack_deadline(
                    request={"subscription": sub_path, "ack_ids": nack_ids, "ack_deadline_seconds": 0}
                )
        if time.monotonic() - last_snapshot >= snapshot_interval_s:
            if write_snapshot(consumer, writer):
                snapshots_written += 1
            last_snapshot = time.monotonic()
        if max_messages is not None and empty_polls >= 12:
            break
        if total_transient_errors and not received:
            time.sleep(2)

    # Final snapshot on shutdown so a bounded replay always lands in online/.
    if write_snapshot(consumer, writer):
        snapshots_written += 1
    elapsed = time.monotonic() - started
    total = total_acked + total_duplicate + total_nacked
    return {
        "acked": total_acked,
        "duplicate": total_duplicate,
        "nacked": total_nacked,
        "transient_errors": total_transient_errors,
        "snapshots": snapshots_written,
        "events_per_second": (total / elapsed) if elapsed > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# CLI


def _resolve_cutoff(config: Mapping[str, Any], cli_cutoff: str | None) -> str | pd.Timestamp | None:
    if cli_cutoff:
        return cli_cutoff
    configured = config_get(config, "campaign.cutoff")
    return configured if configured else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X5 streaming consumer: live per-client features.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--project", default=None)
    parser.add_argument("--subscription", default=None)
    parser.add_argument("--redis-url", default=None, help="default REDIS_URL env or redis://127.0.0.1:6379/0")
    parser.add_argument(
        "--in-memory-store", action="store_true", help="demo/tests: keep state in process, ignore Redis"
    )
    parser.add_argument(
        "--local-output-dir", default=None, help="write snapshots to a local dir instead of GCS"
    )
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--object-prefix", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--clients-parquet", default=None, help="glob for bronze clients parquet")
    parser.add_argument("--cutoff", default=None, help="campaign cutoff; must match the gold build")
    parser.add_argument("--feature-version", default=FEATURE_VERSION)
    parser.add_argument("--snapshot-interval-s", type=float, default=3600.0)
    parser.add_argument("--max-messages", type=int, default=None, help="stop after N deliveries (demos)")
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings and exit")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    project = args.project or os.environ.get("GOOGLE_CLOUD_PROJECT") or config_get(cfg, "gcp.project")
    bucket = args.bucket or os.environ.get("X5_GCS_BUCKET") or config_get(cfg, "gcp.bucket")
    subscription = args.subscription or config_get(cfg, "consumer.subscription", "x5-features")
    object_prefix = args.object_prefix or config_get(cfg, "consumer.object_prefix", "online/client_features")
    data_root = args.data_root or config_get(cfg, "paths.data_root", "data/x5")
    redis_url = args.redis_url or os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")

    if args.dry_run:
        dest = args.local_output_dir or f"gs://{bucket}/{object_prefix}"
        print(f"[dry-run] project={project} subscription={subscription} dest={dest} redis={redis_url}")
        return 0
    if not project:
        print("ERROR: --project or GOOGLE_CLOUD_PROJECT is required.", file=sys.stderr)
        return 2
    if not args.local_output_dir and not bucket:
        print("ERROR: --bucket, X5_GCS_BUCKET, or --local-output-dir is required.", file=sys.stderr)
        return 2

    store: ClientStateStore
    if args.in_memory_store:
        store = InMemoryClientStore()
    else:
        store = RedisClientStore(redis_url)

    profiles = load_profiles(data_root, args.clients_parquet)
    consumer = StreamConsumer(
        store=store,
        profiles=profiles,
        cutoff=_resolve_cutoff(cfg, args.cutoff),
        feature_version=args.feature_version,
    )
    writer: SnapshotWriter
    if args.local_output_dir:
        writer = LocalSnapshotWriter(Path(args.local_output_dir))
    else:
        writer = GCSSnapshotWriter(str(bucket).removeprefix("gs://"), object_prefix=str(object_prefix))

    stats = pull_and_consume(
        project=str(project),
        subscription=str(subscription),
        consumer=consumer,
        writer=writer,
        max_messages=args.max_messages,
        pull_max_messages=int(config_get(cfg, "consumer.pull_max_messages", 100)),
        pull_timeout_s=float(config_get(cfg, "consumer.pull_timeout_s", 5.0)),
        snapshot_interval_s=float(args.snapshot_interval_s),
    )
    print(
        f"consumer finished: acked={stats['acked']} duplicate={stats['duplicate']} "
        f"nacked={stats['nacked']} transient_errors={stats['transient_errors']} "
        f"snapshots={stats['snapshots']} rate={stats['events_per_second']:.2f} events/sec"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
