from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.retailhero_abcd.chaun_config import CORE

pytest.importorskip("filelock")  # The scoring module locks its run folder; CI installs no model dependencies.
from experiments.retailhero_abcd.corrected_seed_scores import (  # noqa: E402
    FOLD_KEYS,
    MODELS,
    REACHES,
    summarize,
)


def test_focus_pairs_original_within_seed_and_customer_weights_each_fold():
    rows = []
    weights = [80, 90, 100, 110, 120]
    for host, configs in MODELS.items():
        for config, seed, reach, fold in product(configs, range(1, 11), REACHES, range(1, 6)):
            original = seed * 10 + fold + (10 if host == "CHAUN" else 0)
            gain = 0 if config == "Original" else fold * (seed - 5)
            n = weights[fold - 1] * seed
            rows.append((host, config, reach, seed, fold, n, round(reach * n), original + gain))
    folds = pd.DataFrame(rows, columns=[*FOLD_KEYS, "customers", "contacted", "oof_yield"])
    _, per_seed, summary = summarize(folds)
    means = summary.set_index(["host", "configuration", "reach"], verify_integrity=True)
    value = np.average(np.arange(1, 6), weights=weights)
    assert (means.seeds == 10).all()
    row = means.loc[("PTONet", "C", .3)]
    gain = value * (np.arange(1, 11) - 5)
    assert row.mean_gain == pytest.approx(gain.mean())
    assert row.seed_sd_gain == pytest.approx(gain.std(ddof=1))
    assert row.positive_seeds == 5
    sample = per_seed.set_index(["host", "configuration", "reach", "seed"])
    assert sample.at[("CHAUN", "AC", .3, 6), "original_yield"] == pytest.approx(60 + 10 + value)
    assert (sample.xs("Original", level="configuration").gain == 0).all()
    with pytest.raises(ValueError, match="each host, configuration, reach, seed and fold"):
        summarize(pd.concat([folds.iloc[1:], folds.iloc[[-1]]], ignore_index=True))


def test_full_ten_seed_publication_agrees_across_folds_seeds_and_policy_choices():
    directory = Path(__file__).resolve().parents[1] / "reports/x5-comparison"
    prefix = "corrected-oof-ten-seed-"
    folds = pd.read_csv(directory / f"{prefix}fold-scores.csv").set_index(FOLD_KEYS, verify_integrity=True)
    seed_keys = FOLD_KEYS[:-1]
    config_keys = seed_keys[:-1]
    complete = pd.MultiIndex.from_product(
        [MODELS, CORE, REACHES, range(1, 11), range(1, 6)], names=FOLD_KEYS
    )
    assert folds.index.sort_values().equals(complete.sort_values())
    individual = pd.read_csv(directory / f"{prefix}individual.csv")
    individual = individual.set_index(seed_keys, verify_integrity=True)
    sums = (folds.oof_yield * folds.customers).groupby(seed_keys).sum()
    expected_yield = sums / folds.customers.groupby(seed_keys).sum()
    np.testing.assert_allclose(individual.loc[expected_yield.index, "oof_yield"], expected_yield)
    baseline = individual.xs("Original", level="configuration").oof_yield
    lookups = individual.index.droplevel("configuration")
    expected_gain = individual.oof_yield - baseline.loc[lookups].to_numpy()
    np.testing.assert_allclose(individual.gain, expected_gain, atol=1e-10)
    mean_gain = expected_gain.groupby(config_keys).mean()
    scores = pd.read_csv(directory / f"{prefix}scores.csv").set_index(config_keys, verify_integrity=True)
    summary = pd.read_csv(directory / f"{prefix}summary.csv").set_index(config_keys, verify_integrity=True)
    np.testing.assert_allclose(scores.loc[mean_gain.index, "gain"], mean_gain, atol=1e-10)
    np.testing.assert_allclose(summary.loc[mean_gain.index, "mean_gain"], mean_gain, atol=1e-10)
    assert summary.seeds.eq(10).all()
    for _, rows in scores.reset_index().groupby(["host", "reach"]):
        group_scores = rows.set_index("configuration")
        eligible = group_scores.simultaneous_lower.gt(0) | (group_scores.index == "Original")
        pd.testing.assert_series_equal(group_scores.eligible, eligible, check_names=False)
        chosen = group_scores[group_scores.selected]
        assert len(chosen) == 1
        assert chosen.oof_yield.item() == group_scores.loc[eligible, "oof_yield"].max()
