"""Airflow batch DAG ``x5_batch_pipeline`` (TEA-25).

Task order from the Semester 1 Work Plan:
    download_raw (Ameya) -> raw_to_bronze (Tejas) -> bronze_quality
    -> build_silver (Prathamesh) -> build_gold_features -> build_gold_sequences
    -> build_gold_summaries -> build_labels_folds -> gold_quality -> notify

Each task calls the owner's script with paths and versions only; no feature logic
lives in the DAG. Re-running overwrites the same version cleanly (idempotent).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from dags.x5_common_dag import (
    DEFAULT_DATA_ROOT,
    DEFAULT_FEATURE_VERSION,
    DEFAULT_PYTHON,
    REPO_ROOT,
    on_task_failure,
)

DAG_ID = "x5_batch_pipeline"

TASK_ORDER = (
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


def build_task_commands(
    *,
    repo_root: str = str(REPO_ROOT),
    data_root: str = DEFAULT_DATA_ROOT,
    feature_version: str = DEFAULT_FEATURE_VERSION,
    python_bin: str = DEFAULT_PYTHON,
) -> dict[str, str]:
    """Return the shell command for each task in ``x5_batch_pipeline``."""
    return {
        "download_raw": (
            f"cd '{repo_root}' && {python_bin} ingestion/download_x5.py --data-root '{data_root}' "
            f"&& {python_bin} ingestion/land_raw.py --manifest-only --data-root '{data_root}'"
        ),
        "raw_to_bronze": (
            f"cd '{repo_root}' && {python_bin} ingestion/to_bronze.py --data-root '{data_root}'"
        ),
        "bronze_quality": (
            f"cd '{repo_root}' && {python_bin} -c \""
            f"import json, sys; r = json.load(open('{data_root}/bronze/_bronze_report.json')); "
            "assert r['status'] == 'ok' and not r['errors'], r['errors']; "
            "print('bronze_quality OK:', list(r['tables']))\""
        ),
        "build_silver": (
            f"cd '{repo_root}' && {python_bin} features/silver.py --data-root '{data_root}'"
        ),
        "build_gold_features": (
            f"cd '{repo_root}' && {python_bin} features/aggregates.py "
            f"--data-root '{data_root}' --version '{feature_version}'"
        ),
        "build_gold_sequences": (
            f"cd '{repo_root}' && {python_bin} features/sequences.py "
            f"--data-root '{data_root}' --version '{feature_version}'"
        ),
        "build_gold_summaries": (
            f"cd '{repo_root}' && {python_bin} features/summaries.py "
            f"--data-root '{data_root}' --version '{feature_version}'"
        ),
        "build_labels_folds": (
            f"cd '{repo_root}' && {python_bin} features/labels.py --data-root '{data_root}'"
        ),
        "gold_quality": (
            f"cd '{repo_root}' && {python_bin} quality/run_checks.py "
            f"--data-root '{data_root}' --version '{feature_version}'"
        ),
        "notify": (
            f"echo '[X5] x5_batch_pipeline finished for version={feature_version} data_root={data_root}'"
        ),
    }


def create_dag():
    """Construct the Airflow DAG when ``apache-airflow`` is installed."""
    from airflow import DAG
    from airflow.operators.bash import BashOperator

    commands = build_task_commands()
    default_args = {
        "owner": "tejas",
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
        "on_failure_callback": on_task_failure,
    }
    with DAG(
        dag_id=DAG_ID,
        description="X5 RetailHero batch pipeline: raw -> bronze -> silver -> gold -> quality",
        start_date=datetime(2026, 11, 1),
        schedule=None,
        catchup=False,
        max_active_runs=1,
        default_args=default_args,
        tags=["x5", "batch", "uplift"],
    ) as dag:
        tasks = [
            BashOperator(task_id=task_id, bash_command=commands[task_id])
            for task_id in TASK_ORDER
        ]
        for upstream, downstream in zip(tasks, tasks[1:], strict=False):
            upstream >> downstream
    return dag


try:
    dag = create_dag()
except ImportError:  # pragma: no cover - allows importing/testing without apache-airflow installed
    dag = None
