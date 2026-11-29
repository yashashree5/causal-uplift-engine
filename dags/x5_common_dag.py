"""Shared configuration and alerting callback for X5 Airflow DAGs (TEA-25, TEA-28).

No feature logic lives here: only path/version resolution from environment/configs
and the failure notification hook.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = os.environ.get("X5_DATA_ROOT", str(REPO_ROOT / "data" / "x5"))
DEFAULT_FEATURE_VERSION = os.environ.get("X5_FEATURE_VERSION", "v1")
DEFAULT_PYTHON = os.environ.get("X5_PYTHON", "python3")


def on_task_failure(context: dict[str, Any]) -> None:
    """Airflow on_failure_callback: log the failure and post to X5_ALERT_WEBHOOK_URL if set."""
    ti = context.get("task_instance")
    dag_id = getattr(ti, "dag_id", context.get("dag_id", "unknown"))
    task_id = getattr(ti, "task_id", context.get("task_id", "unknown"))
    run_id = context.get("run_id", "unknown")
    exc = context.get("exception")
    message = f"[X5 ALERT] DAG={dag_id} task={task_id} run={run_id} failed: {exc}"
    LOGGER.error(message)

    webhook = os.environ.get("X5_ALERT_WEBHOOK_URL")
    if not webhook:
        return

    payload = json.dumps({"text": message}).encode("utf-8")
    req = urllib.request.Request(
        webhook,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as err:  # pragma: no cover - network failure should not mask task error
        LOGGER.warning("failed to deliver alert webhook: %s", err)
