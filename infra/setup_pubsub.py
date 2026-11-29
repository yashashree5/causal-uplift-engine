"""Provision X5 Pub/Sub topic, dead-letter topic, and subscriptions (TEA-22).

Works against both live Google Cloud Pub/Sub and the local Pub/Sub emulator
(when ``PUBSUB_EMULATOR_HOST`` is set). Idempotent: existing resources are kept.

Usage::

    PUBSUB_EMULATOR_HOST=localhost:8085 python infra/setup_pubsub.py --project demo-x5
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

DEFAULT_TOPIC = "x5-transactions"
DEFAULT_DLQ_TOPIC = "x5-transactions-dlq"
DEFAULT_SUBSCRIPTIONS = ("x5-raw-sink", "x5-features")


def provision_pubsub(
    *,
    project: str,
    topic: str = DEFAULT_TOPIC,
    dlq_topic: str = DEFAULT_DLQ_TOPIC,
    subscriptions: Sequence[str] = DEFAULT_SUBSCRIPTIONS,
    max_delivery_attempts: int = 5,
    ack_deadline_seconds: int = 60,
    dry_run: bool = False,
) -> dict[str, object]:
    """Create topic, dead-letter topic, and subscriptions if they do not exist."""
    summary: dict[str, object] = {
        "project": project,
        "emulator": os.environ.get("PUBSUB_EMULATOR_HOST"),
        "topic": f"projects/{project}/topics/{topic}",
        "dlq_topic": f"projects/{project}/topics/{dlq_topic}",
        "subscriptions": [f"projects/{project}/subscriptions/{s}" for s in subscriptions],
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    from google.api_core.exceptions import AlreadyExists
    from google.cloud import pubsub_v1

    publisher = pubsub_v1.PublisherClient()
    subscriber = pubsub_v1.SubscriberClient()

    topic_path = publisher.topic_path(project, topic)
    dlq_path = publisher.topic_path(project, dlq_topic)

    for path in (topic_path, dlq_path):
        try:
            publisher.create_topic(request={"name": path})
        except AlreadyExists:
            pass

    for sub_name in subscriptions:
        sub_path = subscriber.subscription_path(project, sub_name)
        request = {
            "name": sub_path,
            "topic": topic_path,
            "ack_deadline_seconds": ack_deadline_seconds,
            "enable_message_ordering": True,
            "dead_letter_policy": {
                "dead_letter_topic": dlq_path,
                "max_delivery_attempts": max_delivery_attempts,
            },
        }
        try:
            subscriber.create_subscription(request=request)
        except AlreadyExists:
            pass

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Provision X5 Pub/Sub topics and subscriptions.")
    parser.add_argument(
        "--project",
        default=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        help="GCP project ID (or GOOGLE_CLOUD_PROJECT)",
    )
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--dlq-topic", default=DEFAULT_DLQ_TOPIC)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.project:
        print("ERROR: --project or GOOGLE_CLOUD_PROJECT is required.", file=sys.stderr)
        return 2

    info = provision_pubsub(
        project=args.project,
        topic=args.topic,
        dlq_topic=args.dlq_topic,
        dry_run=args.dry_run,
    )
    print(f"topic:         {info['topic']}")
    print(f"dlq_topic:     {info['dlq_topic']}")
    print(f"subscriptions: {', '.join(info['subscriptions'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
