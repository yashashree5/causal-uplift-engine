from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.retailhero_abcd.corrected_overlap import mean_seed_overlaps

TABLES = Path(__file__).resolve().parents[1] / "reports/x5-comparison"


def test_chaun_checkpoint_replay_matches_published_original_and_early_winners():
    audit = pd.read_csv(TABLES / "chaun-original-ten-seed-checkpoint-audit.csv")
    folds = pd.read_csv(TABLES / "corrected-oof-ten-seed-fold-scores.csv")
    published = folds[folds.host.eq("CHAUN") & folds.configuration.eq("Original")]
    keys = ["fold", "seed", "reach"]
    scores = audit.pivot(index=keys, columns="rule", values=["inner_yield", "outer_yield", "epoch"])
    assert len(scores) == 5 * 10 * 2
    assert scores["inner_yield"].notna().all().all() and scores["outer_yield"].notna().all().all()
    full = scores.xs("archived_early_stopping", axis=1, level="rule")
    first_ten = scores.xs("best_inner_10pct_of_epochs_1_to_10", axis=1, level="rule")
    np.testing.assert_allclose(full.outer_yield, published.set_index(keys).loc[full.index, "oof_yield"])
    early = full.epoch.le(10)
    assert early.any() and (~early).any()
    np.testing.assert_allclose(full[early], first_ten[early])
    inner = scores["inner_yield"].xs(0.10, level="reach")
    assert (inner.best_inner_10pct_of_epochs_1_to_10 >= inner.fixed_epoch_5).all()
    assert (inner.best_inner_10pct_of_epochs_1_to_10 >= inner.mean_of_epochs_1_to_10).all()


def test_overlap_uses_shared_customers_among_all_seed_pairs_at_each_cutoff():
    ranks = np.random.default_rng(143).random((5, 12)).argsort(axis=1)
    sizes = [1, 3, 5, 12]
    expected = [
        np.mean([len(set(left[:k]) & set(right[:k])) / k for left, right in combinations(ranks, 2)])
        for k in sizes
    ]
    np.testing.assert_allclose(mean_seed_overlaps(ranks, sizes), expected)
    ranks[0, 0] = ranks[0, 1]
    with pytest.raises(ValueError, match="customer once"):
        mean_seed_overlaps(ranks, sizes)


@pytest.mark.parametrize("host", ["PTONet", "CHAUN"])
def test_component_contrasts_are_exactly_the_eight_matched_pairs(host):
    pytest.importorskip("matplotlib")
    from experiments.retailhero_abcd.corrected_figures import component_effects

    scores = pd.read_csv(TABLES / "corrected-oof-ten-seed-scores.csv")
    values = scores[scores.host.eq(host)].set_index(["reach", "configuration"]).oof_yield
    effects = component_effects(scores, host).set_index(
        ["reach", "component", "without"], verify_integrity=True
    )
    assert len(effects) == 64
    for reach in (0.1, 0.3):
        for component in "ABCD":
            others = sorted(set("ABCD") - {component})
            for size in range(4):
                for subset in combinations(others, size):
                    without = "".join(subset) or "Original"
                    with_block = "".join(sorted([*subset, component]))
                    row = effects.loc[(reach, component, without)]
                    assert row["with"] == with_block
                    assert row.gain == pytest.approx(values[reach, with_block] - values[reach, without])


def test_checkpoint_stars_show_outer_decisions_and_seed_averaged_inner_yields():
    plt = pytest.importorskip("matplotlib.pyplot")
    from experiments.retailhero_abcd.corrected_figures import checkpoint_figure

    reach_scores = pd.read_csv(TABLES / "corrected-oof-ten-seed-reach-diagnostics.csv")
    scores = pd.read_csv(TABLES / "corrected-oof-ten-seed-scores.csv")
    selected = scores[scores.selected].set_index(["host", "reach"])
    fig = checkpoint_figure(reach_scores, scores)
    try:
        for ax, (host, reach) in zip(fig.axes, product(("PTONet", "CHAUN"), (0.1, 0.3)), strict=True):
            winner = selected.loc[(host, reach)]
            cells = reach_scores[
                reach_scores.host.eq(host) & reach_scores.reach.eq(reach)
                & reach_scores.configuration.eq(winner.configuration)
            ]
            assert len(cells) == 10
            expected = [[cells.inner_tune_yield.mean(), winner.oof_yield]]
            np.testing.assert_allclose(ax.collections[-1].get_offsets(), expected)
    finally:
        plt.close(fig)
