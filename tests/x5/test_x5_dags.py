"""Tests for X5 Airflow DAGs, GCP/Pub/Sub infra scripts, and monitoring config (TEA-21..29)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

from dags import x5_batch_pipeline, x5_common_dag, x5_stream_replay
from infra import setup_pubsub

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_batch_dag_task_order_and_commands():
    assert x5_batch_pipeline.DAG_ID == "x5_batch_pipeline"
    assert x5_batch_pipeline.TASK_ORDER == (
        "download_raw",
        "raw_to_bronze",
        "bronze_quality",
        "build_silver",
        "build_gold_features",
        "build_gold_sequences",
        "build_gold_summaries",
        "build_labels_folds",
        "gold_quality",
        "notify",
    )
    cmds = x5_batch_pipeline.build_task_commands(
        repo_root="/repo", data_root="/data/x5", feature_version="v1", python_bin="python3"
    )
    assert set(cmds.keys()) == set(x5_batch_pipeline.TASK_ORDER)
    assert "ingestion/to_bronze.py" in cmds["raw_to_bronze"]
    assert "features/aggregates.py" in cmds["build_gold_features"]
    assert "--version 'v1'" in cmds["build_gold_features"]


def test_replay_dag_command_builder():
    assert x5_stream_replay.DAG_ID == "x5_stream_replay"
    cmd = x5_stream_replay.build_replay_command(
        repo_root="/repo",
        data_root="/data/x5",
        speed="1d/1m",
        start="2019-01-01",
        end="2019-01-07",
        dry_run=True,
    )
    assert "streaming/producer/replay.py" in cmd
    assert "--speed '1d/1m'" in cmd
    assert "--start '2019-01-01'" in cmd
    assert "--end '2019-01-07'" in cmd
    assert "--dry-run" in cmd


def test_failure_callback_handles_missing_webhook(monkeypatch):
    monkeypatch.delenv("X5_ALERT_WEBHOOK_URL", raising=False)
    x5_common_dag.on_task_failure({"dag_id": "x5_batch_pipeline", "task_id": "raw_to_bronze", "exception": "boom"})


def test_setup_gcp_script_syntax_and_dry_run():
    script = REPO_ROOT / "infra" / "setup_gcp.sh"
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    env = {**os.environ, "PROJECT_ID": "demo-project-123"}
    dry = subprocess.run(["bash", str(script), "--dry-run"], env=env, capture_output=True, text=True, check=False)
    assert dry.returncode == 0, dry.stderr
    assert "gs://demo-project-123-x5" in dry.stdout
    assert "x5-transactions-dlq" in dry.stdout
    assert "x5-raw-sink" in dry.stdout
    assert "x5-features" in dry.stdout


def test_setup_pubsub_dry_run():
    summary = setup_pubsub.provision_pubsub(project="demo-x5", dry_run=True)
    assert summary["topic"] == "projects/demo-x5/topics/x5-transactions"
    assert summary["dlq_topic"] == "projects/demo-x5/topics/x5-transactions-dlq"
    assert len(summary["subscriptions"]) == 2


def test_monitoring_alerts_yaml_has_required_policies():
    alerts_path = REPO_ROOT / "infra" / "monitoring" / "alerts.yaml"
    data = yaml.safe_load(alerts_path.read_text(encoding="utf-8"))
    names = {a["name"] for a in data["alerts"]}
    assert {
        "x5-pubsub-backlog-age",
        "x5-pubsub-dead-letter-messages",
        "x5-consumer-events-per-second",
        "x5-airflow-task-failure",
    }.issubset(names)
