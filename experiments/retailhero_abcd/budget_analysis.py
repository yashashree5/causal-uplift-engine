"""Calculate cross-budget contrasts from the study's common customer bootstrap draws.

From the repository root, run:
python -m experiments.retailhero_abcd.budget_analysis path/to/bootstrap_results.npz
"""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from .analysis import load_results


COMPONENTS = {
    "A": "History encoder",
    "B": "TabPFN uplift",
    "C": "LLM uplift",
    "D": "Fixed formulas",
}
SPECIAL_TITLES = {
    "Original": "Baseline",
    "ABCD": "All four components",
    "D_random": "Random formula control",
    "D_shuffled": "Shuffled formula control",
}


def config_title(config):
    if config in SPECIAL_TITLES:
        return SPECIAL_TITLES[config]
    return " + ".join(COMPONENTS[block] for block in config)


def budget_changes(bundle, archive):
    """Later minus earlier gain against the same host's baseline, within each draw."""
    reaches = bundle.results["reaches"]
    expected_shape = (bundle.results["bootstrap_replicates"], len(reaches))
    records = []
    core = bundle.decisions[bundle.decisions["config"].isin(bundle.design["core_configurations"])]
    for (host, config), rows in core.groupby(["host", "config"], sort=False):
        baseline = archive[f"{host}_Original"]
        policy = archive[f"{host}_{config}"]
        if policy.shape != expected_shape or baseline.shape != expected_shape:
            raise ValueError(f"Unexpected bootstrap dimensions for {host}/{config}")
        gains = policy - baseline
        rows = rows.set_index("reach").loc[reaches]
        # Confirm the archive and reach order against the published marginal intervals.
        np.testing.assert_allclose(np.quantile(gains, [.025, .975], axis=0),
                                   rows[["low_95", "high_95"]].to_numpy().T, atol=1e-8, rtol=0)
        for i, j in combinations(range(len(reaches)), 2):
            paired = gains[:, j] - gains[:, i]
            lower, upper = np.quantile(paired, [.025, .975])
            earlier, later = rows["gain"].iloc[[i, j]]
            records.append(dict(host=host, config=config, title=config_title(config),
                                earlier_reach=reaches[i], later_reach=reaches[j],
                                earlier_gain=earlier, later_gain=later,
                                change=later - earlier, low_95=lower, high_95=upper))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="bootstrap_results.npz from the full four-budget evaluation")
    args = parser.parse_args()
    bundle = load_results()
    with np.load(args.archive, allow_pickle=False) as archive:
        changes = budget_changes(bundle, archive)
    changes.to_csv(bundle.project_root / "reports/retailhero_abcd/budget-changes.csv", index=False)
