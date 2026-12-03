"""TEA-27: online-vs-gold consistency checker unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.aggregates import FEATURE_NAMES
from streaming.consumer.check_consistency import (
    compare_features,
    deterministic_sample,
)


def _frames(n_clients: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for i in range(n_clients):
        row = {"client_id": f"C{i:04d}"}
        for j, name in enumerate(FEATURE_NAMES):
            row[name] = float(i * 10 + j)
        row["feature_version"] = "v1"
        rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.copy(), frame.copy()


def test_identical_frames_pass():
    gold, online = _frames()
    result = compare_features(gold, online, sample_clients=1000)
    assert result["passed"] is True
    assert result["clients_compared"] == 5
    assert result["mismatches"] == 0


def test_perturbed_value_fails_with_worst_feature():
    gold, online = _frames()
    online.loc[2, "total_spend"] += 5.0
    result = compare_features(gold, online, sample_clients=1000)
    assert result["passed"] is False
    assert result["mismatches"] == 1
    assert result["worst_feature"] == "total_spend"


def test_sampling_is_deterministic_and_bounded():
    ids = [f"C{i:04d}" for i in range(50)]
    first = deterministic_sample(ids, 10)
    assert first == deterministic_sample(ids, 10)
    assert len(first) == 10
    assert len(set(first)) == 10
    # Sampling is stable even if the input order changes.
    assert set(deterministic_sample(list(reversed(ids)), 10)) == set(first)


def test_nan_matches_nan():
    gold, online = _frames()
    gold.loc[1, "std_tx_spend"] = np.nan
    online.loc[1, "std_tx_spend"] = np.nan
    result = compare_features(gold, online, sample_clients=1000)
    assert result["passed"] is True


def test_nan_vs_number_mismatches():
    gold, online = _frames()
    online.loc[0, "avg_days_between_tx"] = np.nan
    result = compare_features(gold, online, sample_clients=1000)
    assert result["passed"] is False
    assert result["mismatches"] >= 1
