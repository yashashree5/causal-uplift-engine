"""Gold client_summaries for X5: one short English summary per client.

Owner: Prathmesh (work plan, "Gold text summaries"). Builds one template-based
English summary per client from the gold client_features numbers (no LLM calls,
under about 120 words), as input for the LLM model (M3). Product IDs are hashed,
so the summary carries the behaviour in words.

Input is the gold ``client_features`` table (so the summary and the numeric
features always agree). Output: ``gold.client_summaries`` = ``client_id``,
``summary`` (text).

Usage::

    python features/summaries.py --data-root data/x5 --version v1

Writes ``<data_root>/gold/client_summaries/version=<v>/data.parquet``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ingestion.x5_common import (  # noqa: E402
    ConfigError,
    atomic_write_json,
    data_root,
    load_config,
)

MAX_WORDS = 120


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _gender_word(row) -> str:
    if int(row.get("gender_F", 0)) == 1:
        return "female"
    if int(row.get("gender_M", 0)) == 1:
        return "male"
    return "unknown-gender"


def summarize_client(row: dict) -> str:
    """Build a template summary for one gold client_features row.

    ``row`` is a mapping with the gold client_features columns.
    """
    if int(row.get("has_purchases", 0)) == 0:
        age = row.get("age")
        age_part = "" if _is_missing(age) else f" The client is {int(age)} years old."
        return (
            f"This {_gender_word(row)} client has no recorded purchases before the "
            f"campaign cutoff.{age_part}"
        ).strip()

    n_tx = int(row.get("n_transactions", 0))
    total_spend = float(row.get("total_spend", 0.0))
    mean_spend = float(row.get("mean_tx_spend", 0.0))
    n_days = int(row.get("n_active_days", 0))
    recency = row.get("days_since_last_tx")
    n_stores = int(row.get("n_unique_stores", 0))
    top_share = float(row.get("top_store_share", 0.0))
    spend_30 = float(row.get("spend_30d", 0.0))
    spend_90 = float(row.get("spend_90d", 0.0))

    parts: list[str] = []
    age = row.get("age")
    who = _gender_word(row)
    if _is_missing(age):
        parts.append(f"This {who} client made {n_tx} purchases on {n_days} active days.")
    else:
        parts.append(f"This {who} client aged {int(age)} made {n_tx} purchases on {n_days} active days.")

    parts.append(
        f"They spent {total_spend:.0f} in total, about {mean_spend:.0f} per visit."
    )

    # Spend trend: compare the most recent 30 days with the 60 days before it.
    older_60 = spend_90 - spend_30
    if spend_30 > older_60 * 1.1:
        trend = "rising"
    elif spend_30 < older_60 * 0.9:
        trend = "falling"
    else:
        trend = "steady"
    parts.append(f"Recent spending is {trend} ({spend_30:.0f} in the last 30 days).")

    if not _is_missing(recency):
        parts.append(f"Their last purchase was {float(recency):.0f} days before the cutoff.")

    if n_stores <= 1:
        parts.append("They shop at a single store.")
    else:
        parts.append(
            f"They shop across {n_stores} stores, with {top_share * 100:.0f}% of visits at their main store."
        )

    if int(row.get("any_points_spent", 0)) == 1:
        parts.append("They actively redeem loyalty points.")
    else:
        parts.append("They earn but do not redeem loyalty points.")

    summary = " ".join(parts)
    words = summary.split()
    if len(words) > MAX_WORDS:
        summary = " ".join(words[:MAX_WORDS]).rstrip(".,") + "."
    return summary


def build_summaries_frame(client_features: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with ``client_id`` and ``summary`` for every client."""
    records = []
    for row in client_features.to_dict("records"):
        records.append(
            {"client_id": str(row["client_id"]), "summary": summarize_client(row)}
        )
    return pd.DataFrame(records, columns=["client_id", "summary"])


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build gold client_summaries from gold client_features.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--version", default="v1")
    args = parser.parse_args(argv)

    config_path = args.config or str(_REPO_ROOT / "configs" / "x5" / "bronze.yaml")
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    root = data_root(config, args.data_root)
    features_path = (
        root / "gold" / "client_features" / f"version={args.version}" / "data.parquet"
    )
    if not features_path.is_file():
        print(f"ERROR: gold client_features not found at {features_path}", file=sys.stderr)
        return 1

    client_features = pd.read_parquet(features_path)
    frame = build_summaries_frame(client_features)

    out_dir = root / "gold" / "client_summaries" / f"version={args.version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "data.parquet", index=False)
    atomic_write_json(
        out_dir / "_report.json",
        {
            "layer": "gold",
            "table": "client_summaries",
            "version": args.version,
            "clients": int(len(frame)),
            "max_words": MAX_WORDS,
        },
    )
    print(f"[gold.client_summaries] clients={len(frame):,} version={args.version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
