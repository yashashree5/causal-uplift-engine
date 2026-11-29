"""Raw stream sink: archive Pub/Sub events as JSONL to raw/stream/transactions/dt=YYYY-MM-DD/ (TEA-23).

Subscribes to ``x5-raw-sink``, validates each incoming JSON event against the shared
``schema_version == 1`` contract (``streaming/producer/events.py``), groups valid events
by event date (``tx_ts[:10]``), and writes JSON lines to GCS or a local bucket directory.
Invalid messages are nacked so Pub/Sub routes them to the dead-letter topic.

Usage::

    # Rehearse locally against the Pub/Sub emulator
    PUBSUB_EMULATOR_HOST=localhost:8085 python streaming/sink/raw_sink.py \\
        --project demo-x5 --local-bucket-dir /tmp/fake-gcs --max-messages 100

    # Archive into the live GCS bucket
    python streaming/sink/raw_sink.py --project <project-id> --bucket <project-id>-x5
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ingestion.x5_common import ConfigError, config_get, load_config  # noqa: E402
from streaming.producer.events import EVENT_FIELDS, SCHEMA_VERSION  # noqa: E402

DEFAULT_CONFIG = _REPO_ROOT / "configs" / "x5" / "sink.yaml"


class SinkValidationError(ValueError):
    """Incoming Pub/Sub message does not match the shared X5 event schema."""


@dataclass
class ReceivedMessage:
    """Minimal message wrapper decoupled from google-cloud-pubsub for unit tests."""

    ack_id: str
    data: bytes
    attributes: Mapping[str, str]


class ArchiveWriter(Protocol):
    def write_jsonl(self, object_name: str, lines: Sequence[str]) -> str: ...


class LocalArchiveWriter:
    """Writes JSONL batches under a local directory standing in for gs://<bucket>."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def write_jsonl(self, object_name: str, lines: Sequence[str]) -> str:
        target = self.root / object_name
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(lines) + "\n"
        target.write_text(payload, encoding="utf-8")
        return str(target)


class GCSArchiveWriter:
    """Writes JSONL batches to Google Cloud Storage using Application Default Credentials."""

    def __init__(self, bucket_name: str, project: str | None = None) -> None:
        from google.cloud import storage

        client = storage.Client(project=project)
        self._bucket = client.bucket(bucket_name)
        self._bucket_name = bucket_name

    def write_jsonl(self, object_name: str, lines: Sequence[str]) -> str:
        blob = self._bucket.blob(object_name)
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        blob.upload_from_string(payload, content_type="application/x-ndjson")
        return f"gs://{self._bucket_name}/{object_name}"


def parse_and_validate_event(raw: bytes) -> tuple[dict[str, Any], str]:
    """Decode a JSON event, check required fields, and return (event, YYYY-MM-DD partition)."""
    try:
        event = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SinkValidationError(f"invalid JSON payload: {exc}") from exc

    if not isinstance(event, dict):
        raise SinkValidationError("event payload must be a JSON object")

    missing = [field for field in EVENT_FIELDS if field not in event]
    if missing:
        raise SinkValidationError(f"missing required event field(s): {', '.join(missing)}")

    if event.get("schema_version") != SCHEMA_VERSION:
        raise SinkValidationError(
            f"unsupported schema_version: {event.get('schema_version')!r} (expected {SCHEMA_VERSION})"
        )

    tx_ts = str(event.get("tx_ts") or "")
    try:
        event_date = dt.date.fromisoformat(tx_ts[:10]).isoformat()
    except ValueError as exc:
        raise SinkValidationError(f"invalid tx_ts date prefix: {tx_ts!r}") from exc

    return event, event_date


def archive_batch(
    messages: Iterable[ReceivedMessage],
    *,
    writer: ArchiveWriter,
    object_prefix: str = "raw/stream/transactions",
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Validate a batch of messages and write valid ones partitioned by ``dt=YYYY-MM-DD``.

    Returns ack_ids for valid messages, nack_ids for invalid messages, and written paths.
    """
    grouped: dict[str, list[str]] = defaultdict(list)
    ack_ids: list[str] = []
    nack_ids: list[str] = []
    errors: list[str] = []

    for msg in messages:
        try:
            event, event_date = parse_and_validate_event(msg.data)
        except SinkValidationError as exc:
            nack_ids.append(msg.ack_id)
            errors.append(str(exc))
            continue
        grouped[event_date].append(json.dumps(event, separators=(",", ":"), ensure_ascii=False))
        ack_ids.append(msg.ack_id)

    tag = batch_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    written: list[str] = []
    prefix = object_prefix.strip("/")
    for event_date, lines in sorted(grouped.items()):
        object_name = f"{prefix}/dt={event_date}/events-{tag}.jsonl"
        written.append(writer.write_jsonl(object_name, lines))

    return {
        "acked": len(ack_ids),
        "nacked": len(nack_ids),
        "ack_ids": ack_ids,
        "nack_ids": nack_ids,
        "written": written,
        "errors": errors,
    }


def pull_and_archive(
    *,
    project: str,
    subscription: str,
    writer: ArchiveWriter,
    object_prefix: str,
    max_messages: int | None = None,
    pull_max_messages: int = 100,
    pull_timeout_s: float = 5.0,
) -> dict[str, int]:
    """Pull messages from Pub/Sub, archive them as JSONL, and ack valid / nack invalid ones."""
    from google.api_core.exceptions import DeadlineExceeded
    from google.cloud import pubsub_v1

    subscriber = pubsub_v1.SubscriberClient()
    sub_path = subscriber.subscription_path(project, subscription)
    total_acked = 0
    total_nacked = 0

    while max_messages is None or (total_acked + total_nacked) < max_messages:
        limit = pull_max_messages
        if max_messages is not None:
            limit = min(limit, max_messages - (total_acked + total_nacked))
        try:
            response = subscriber.pull(
                request={"subscription": sub_path, "max_messages": limit},
                timeout=pull_timeout_s,
            )
        except DeadlineExceeded:
            if max_messages is not None:
                break
            continue

        if not response.received_messages:
            if max_messages is not None:
                break
            continue

        batch = [
            ReceivedMessage(
                ack_id=rm.ack_id,
                data=bytes(rm.message.data),
                attributes=dict(rm.message.attributes),
            )
            for rm in response.received_messages
        ]
        result = archive_batch(batch, writer=writer, object_prefix=object_prefix)
        if result["ack_ids"]:
            subscriber.acknowledge(request={"subscription": sub_path, "ack_ids": result["ack_ids"]})
        if result["nack_ids"]:
            subscriber.modify_ack_deadline(
                request={"subscription": sub_path, "ack_ids": result["nack_ids"], "ack_deadline_seconds": 0}
            )
        total_acked += result["acked"]
        total_nacked += result["nacked"]

    return {"acked": total_acked, "nacked": total_nacked}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Archive X5 Pub/Sub events to raw/stream as JSONL.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--project", default=None)
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--subscription", default=None)
    parser.add_argument("--local-bucket-dir", default=None, help="write to a local dir instead of GCS")
    parser.add_argument("--max-messages", type=int, default=None, help="stop after N messages (useful for demos)")
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings and exit")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    project = args.project or os.environ.get("GOOGLE_CLOUD_PROJECT") or config_get(cfg, "gcp.project")
    bucket = args.bucket or os.environ.get("X5_GCS_BUCKET") or config_get(cfg, "gcp.bucket")
    subscription = args.subscription or config_get(cfg, "sink.subscription", "x5-raw-sink")
    object_prefix = str(config_get(cfg, "sink.object_prefix", "raw/stream/transactions"))

    if args.dry_run:
        dest = args.local_bucket_dir or f"gs://{bucket}/{object_prefix}"
        print(f"[dry-run] project={project} subscription={subscription} dest={dest}")
        return 0

    if not project:
        print("ERROR: --project or GOOGLE_CLOUD_PROJECT is required.", file=sys.stderr)
        return 2

    if args.local_bucket_dir:
        writer: ArchiveWriter = LocalArchiveWriter(Path(args.local_bucket_dir))
    elif bucket:
        writer = GCSArchiveWriter(str(bucket).removeprefix("gs://"), project=project)
    else:
        print("ERROR: --bucket, X5_GCS_BUCKET, or --local-bucket-dir is required.", file=sys.stderr)
        return 2

    stats = pull_and_archive(
        project=project,
        subscription=str(subscription),
        writer=writer,
        object_prefix=object_prefix,
        max_messages=args.max_messages,
        pull_max_messages=int(config_get(cfg, "sink.pull_max_messages", 100)),
        pull_timeout_s=float(config_get(cfg, "sink.pull_timeout_s", 5.0)),
    )
    print(f"sink finished: acked={stats['acked']} nacked={stats['nacked']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
