"""Airflow manual replay DAG ``x5_stream_replay`` (TEA-26).

Manually triggered: starts Ameya's replay producer (``streaming/producer/replay.py``)
with a chosen speed, date range, and optional client sample, and stops cleanly when done.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from dags.x5_common_dag import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PYTHON,
    REPO_ROOT,
    on_task_failure,
)

DAG_ID = "x5_stream_replay"

DEFAULT_PARAMS = {
    "speed": "1d/1m",
    "start": "",
    "end": "",
    "clients_sample": "",
    "dry_run": False,
}


def build_replay_command(
    *,
    repo_root: str = str(REPO_ROOT),
    data_root: str = DEFAULT_DATA_ROOT,
    python_bin: str = DEFAULT_PYTHON,
    speed: str = "1d/1m",
    start: str = "",
    end: str = "",
    clients_sample: str = "",
    dry_run: bool = False,
) -> str:
    """Build the CLI invocation for ``streaming/producer/replay.py``."""
    parts = [
        f"cd '{repo_root}' &&",
        python_bin,
        "streaming/producer/replay.py",
        f"--input-dir '{data_root}/downloads'",
        f"--speed '{speed}'",
    ]
    if start:
        parts.append(f"--start '{start}'")
    if end:
        parts.append(f"--end '{end}'")
    if clients_sample:
        parts.append(f"--clients-sample '{clients_sample}'")
    if dry_run:
        parts.append("--dry-run")
    return " ".join(parts)


def create_dag():
    """Construct the Airflow DAG when ``apache-airflow`` is installed."""
    from airflow import DAG
    from airflow.operators.bash import BashOperator

    default_args = {
        "owner": "tejas",
        "retries": 0,
        "retry_delay": timedelta(minutes=1),
        "on_failure_callback": on_task_failure,
    }
    bash_cmd = (
        f"cd '{REPO_ROOT}' && {DEFAULT_PYTHON} streaming/producer/replay.py "
        f"--input-dir '{DEFAULT_DATA_ROOT}/downloads' "
        "--speed '{{ params.speed }}' "
        "{% if params.start %}--start '{{ params.start }}' {% endif %}"
        "{% if params.end %}--end '{{ params.end }}' {% endif %}"
        "{% if params.clients_sample %}--clients-sample '{{ params.clients_sample }}' {% endif %}"
        "{% if params.dry_run %}--dry-run{% endif %}"
    )
    with DAG(
        dag_id=DAG_ID,
        description="Manually triggered X5 purchase replay into Pub/Sub x5-transactions",
        start_date=datetime(2026, 11, 1),
        schedule=None,
        catchup=False,
        max_active_runs=1,
        params=DEFAULT_PARAMS,
        default_args=default_args,
        tags=["x5", "streaming", "replay"],
    ) as dag:
        BashOperator(task_id="run_replay_producer", bash_command=bash_cmd)
    return dag


try:
    dag = create_dag()
except ImportError:  # pragma: no cover - allows importing/testing without apache-airflow installed
    dag = None
