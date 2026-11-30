from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.retailhero_abcd.chaun_config import CORE, REACHES, SEEDS

plt = pytest.importorskip("matplotlib.pyplot")
from experiments.retailhero_abcd.notebook_grid import seed_panels  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "reports/x5-comparison"


@pytest.mark.parametrize("reach", REACHES)
def test_published_seed_panels_show_every_paired_gain(reach):
    scores = pd.read_csv(DATA / "five-seed-scores.csv")
    models = ["CausalPFN", "PTONet", "CHAUN", "KANITE"]
    figure = seed_panels(scores, models, reach)
    try:
        for model, axis in zip(models, figure.axes, strict=True):
            rows = scores[(scores.model == model) & (scores.reach == reach)]
            wide = rows.pivot(index="configuration", columns="seed", values="evaluation")
            gains = wide.loc[list(CORE), list(SEEDS)] - wide.loc["Original", list(SEEDS)]
            expected = np.column_stack([gains, gains.mean(axis=1)])
            np.testing.assert_allclose(axis.images[0].get_array(), expected)
            assert [tick.get_text() for tick in axis.get_xticklabels()] == [*map(str, SEEDS), "Mean"]
            assert [tick.get_text() for tick in axis.get_yticklabels()] == list(CORE)
            assert len(axis.texts) == 16 * 6
    finally:
        plt.close(figure)


def test_incomplete_seed_archive_cannot_render_a_partial_grid():
    scores = pd.read_csv(DATA / "five-seed-scores.csv")
    first = scores.iloc[0]
    with pytest.raises(ValueError, match="all five seeds"):
        seed_panels(scores.iloc[1:], [first.model], first.reach)
