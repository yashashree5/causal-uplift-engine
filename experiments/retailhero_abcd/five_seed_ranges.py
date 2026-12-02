"""Export matched-seed evaluation ranges and paired gains over Original at four SMS budgets."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from chaun_config import BOOTSTRAP_SEED, CORE, REACHES, SEEDS
from chaun_metrics import bootstrap_values, draw_counts
from five_seed_report import DEST, HOSTS, load_fits, load_studies, x5
from numba import config, set_num_threads


def contrast(point, draws):
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {"gain": point, "low_95": low, "high_95": high}


def export(inputs, kanite):
    fits, rankings, test = load_fits(inputs, load_studies(inputs, kanite), with_curve_metrics=True)
    limits = np.array([round(r * len(test["id"])) for r in REACHES])
    set_num_threads(min(12, config.NUMBA_NUM_THREADS))
    counts = draw_counts(test["t"], BOOTSTRAP_SEED)
    unit = np.ones((1, len(test["id"])), dtype=np.uint8)
    rows, seed_rows, effects, host_gaps, changes = [], [], [], [], []
    pfn = pfn_draws = None
    for host in HOSTS:
        ranks = np.stack([rankings[host, c, seed] for c in CORE for seed in SEEDS])
        shape = (-1, len(CORE), len(SEEDS), len(REACHES))
        values = bootstrap_values(unit, ranks, test["t"], test["y"], limits).reshape(shape)[0]
        recorded = fits[fits.model.eq(host)].set_index(["configuration", "seed"])
        for i, c in enumerate(CORE):
            expected = recorded.loc[[(c, s) for s in SEEDS], ["evaluation_10%", "evaluation_30%"]]
            np.testing.assert_allclose(values[i][:, [REACHES.index(0.1), REACHES.index(0.3)]], expected)
        draws = bootstrap_values(counts, ranks, test["t"], test["y"], limits).reshape(shape).mean(axis=2)
        baseline = CORE.index("Original")
        intervals = np.quantile(draws - draws[:, [baseline], :], [0.025, 0.975], axis=0)
        mean = values.mean(axis=1)
        if host == "CausalPFN":
            pfn, pfn_draws = mean, draws
        else:
            for i, c in enumerate(CORE):
                gaps = contrast(mean[i] - pfn[i], draws[:, i] - pfn_draws[:, i])
                for j, reach in enumerate(REACHES):
                    host_gaps.append(
                        dict(model=host, configuration=c, reach=reach, **{k: v[j] for k, v in gaps.items()})
                    )
        for block in "ABCD":
            full = [i for i, c in enumerate(CORE) if c != "Original" and block in c]
            for kind, indices in (("Marginal", full), ("Full minus removal", [CORE.index("ABCD")])):
                reduced = [CORE.index(CORE[i].replace(block, "") or "Original") for i in indices]
                points = (mean[indices] - mean[reduced]).mean(axis=0)
                samples = (draws[:, indices] - draws[:, reduced]).mean(axis=1)
                estimates = contrast(points, samples)
                for j, reach in enumerate(REACHES):
                    effects.append(
                        dict(
                            model=host,
                            component=block,
                            effect=kind,
                            reach=reach,
                            **{k: v[j] for k, v in estimates.items()},
                        )
                    )
        for i, c in enumerate(CORE):
            gains = mean[i] - mean[baseline]
            samples = draws[:, i] - draws[:, baseline]
            for lo, hi in combinations(range(len(REACHES)), 2):
                changes.append(
                    dict(
                        model=host,
                        configuration=c,
                        from_reach=REACHES[lo],
                        to_reach=REACHES[hi],
                        **contrast(gains[hi] - gains[lo], samples[:, hi] - samples[:, lo]),
                    )
                )
            for j, r in enumerate(REACHES):
                for s, seed in enumerate(SEEDS):
                    seed_rows.append(
                        dict(model=host, configuration=c, seed=seed, reach=r, evaluation=values[i, s, j])
                    )
                rows.append(
                    dict(
                        model=host,
                        configuration=c,
                        reach=r,
                        seeds=len(SEEDS),
                        mean=mean[i, j],
                        seed_min=values[i, :, j].min(),
                        seed_max=values[i, :, j].max(),
                        gain=mean[i, j] - mean[baseline, j],
                        gain_low_95=intervals[0, i, j],
                        gain_high_95=intervals[1, i, j],
                    )
                )
    DEST.mkdir(parents=True, exist_ok=True)
    for name, records in [
        ("ranges", rows),
        ("ranking", fits[["model", "configuration", "seed", "qini", "auuc"]]),
        ("scores", seed_rows),
        ("effects", effects),
        ("same-input", host_gaps),
        ("budget-changes", changes),
    ]:
        dest = DEST / f"five-seed-{name}.csv"
        pending = dest.with_suffix(".pending")
        pd.DataFrame(records).to_csv(pending, index=False, lineterminator="\n")
        pending.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=x5.ROOT / "outputs")
    parser.add_argument("--kanite", type=Path, default=x5.ROOT / "outputs/retailhero_kanite_five_seeds")
    args = parser.parse_args()
    export(args.inputs, args.kanite)
