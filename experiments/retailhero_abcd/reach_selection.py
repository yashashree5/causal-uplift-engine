"""Compare frozen X5 configurations chosen independently at 10% and 30% validation reach."""

import argparse
from pathlib import Path

import run as x5

# isort: split
import numpy as np
import pandas as pd
from chaun_config import BOOTSTRAP_SEED, CORE, REACHES
from chaun_metrics import bootstrap_values, draw_counts, uncertainty
from kanite import OUT, SEEDS
from numba import config as numba_config
from numba import set_num_threads

BUDGETS = (0.10, 0.30)
DEST = x5.ROOT / "reports/x5-comparison"
HOSTS = ("CausalPFN", "PTONet", "CHAUN", "KANITE")


def validation_scores(inputs, lock):
    data = x5.cohort(
        "full",
        prepared=inputs / "retailhero_removal/prepared.npz",
        roster_path=inputs / "retailhero_followup_v2/roster.npz",
    )
    valid = data["validation"]
    frames = []
    for reach in BUDGETS:
        pct = round(reach * 100)
        frame = pd.read_csv(x5.REPORT / f"validation-{pct}pct.csv")
        chaun_name = "validation.csv" if pct == 10 else f"validation-{pct}pct.csv"
        other = pd.read_csv(x5.REPORT / "chaun/notebook-tables" / chaun_name)
        frames.extend([frame, other[other.host.eq("chaun")]])
    rows = []
    for c in CORE:
        values = []
        for seed in SEEDS:
            cell = OUT / "models" / f"{c}_{seed}"
            marker = cell / "complete.json"
            x5.checked(marker, lock["identity"]["fits"][cell.name])
            record = x5.read(marker)
            x5.checked(cell / "scores.npz", record["files"]["scores.npz"])
            with np.load(cell / "scores.npz") as scores:
                np.testing.assert_array_equal(valid["id"], scores["id_validation"])
                values.append(
                    [
                        x5.policy_value(scores["validation"], valid["id"], valid["t"], valid["y"], r)
                        for r in BUDGETS
                    ]
                )
            np.testing.assert_allclose(values[-1][1], record["validation"], rtol=0, atol=1e-10)
        for reach, value in zip(BUDGETS, np.mean(values, axis=0), strict=True):
            rows.append(dict(host="kanite", config=c, reach=reach, validation_score=value))
    all_rows = pd.concat([*frames, pd.DataFrame(rows)], ignore_index=True)
    all_rows = all_rows[all_rows.config.isin(CORE)].copy()
    all_rows["host"] = all_rows.host.map({h.lower(): h for h in HOSTS})
    table = all_rows.set_index(["host", "config", "reach"], verify_integrity=True).validation_score
    expected = pd.MultiIndex.from_product([HOSTS, CORE, BUDGETS], names=table.index.names)
    return table.loc[expected]


def selections(validation):
    rows = []
    for reach in BUDGETS:
        for host in HOSTS:
            scores = validation.xs((host, reach), level=("host", "reach"))
            ordered = sorted(CORE, key=lambda c: (-scores[c], len(x5.selected_components(c)), CORE.index(c)))
            choices = {"Best of 16": ordered[0]}
            if host == "CausalPFN":
                choices.update(
                    {
                        "Best augmented": next(c for c in ordered if c != "Original"),
                        "Fixed baseline": "Original",
                    }
                )
            for rule, c in choices.items():
                rows.append(dict(reach=reach, host=host, selection=rule, config=c, validation=scores[c]))
    return pd.DataFrame(rows)


def paired_draws(inputs, lock, grid):
    # Reuse the same customer draws as the original studies. KANITE's archive stores rankings.
    labels = inputs / "retailhero_removal/test_labels.npz"
    manifest = x5.read(x5.REPORT / "kanite/results.json")
    x5.checked(labels, manifest["design"]["labels_sha256"])
    x5.checked(OUT / "locked_predictions.npz", lock["archive"])
    with np.load(labels) as data, np.load(OUT / "locked_predictions.npz") as archive:
        ids, t, y = data["client_id"], data["t"].astype(np.int32), data["y"].astype(np.int32)
        np.testing.assert_array_equal(ids, archive["id"])
        ranks = [x5.rank_policy(s, ids) for c in CORE for s in archive[c]]
    with np.load(inputs / "retailhero_abcd/full/locked_predictions.npz") as archive:
        np.testing.assert_array_equal(ids, archive["row_id"])
        ranks.append(x5.rank_policy(archive["causalpfn_Original"][0], ids))
    limits = np.array([round(r * len(ids)) for r in REACHES])
    ranks = np.array(ranks, dtype=np.int32)
    set_num_threads(min(12, numba_config.NUMBA_NUM_THREADS))
    point = bootstrap_values(np.ones((1, len(ids)), dtype=np.uint8), ranks, t, y, limits)[0]
    actual = point[:-1].reshape(len(CORE), len(SEEDS), len(REACHES)).mean(axis=1)
    np.testing.assert_allclose(actual, [[grid.loc[(c, r), "KANITE"] for r in REACHES] for c in CORE])
    samples = bootstrap_values(draw_counts(t, BOOTSTRAP_SEED), ranks, t, y, limits)
    kanite = samples[:, :-1].reshape(len(samples), len(CORE), len(SEEDS), len(REACHES)).mean(axis=2)
    draws = {("KANITE", c): kanite[:, i] for i, c in enumerate(CORE)}
    for host in HOSTS[:-1]:
        folder = inputs / ("retailhero_chaun" if host == "CHAUN" else "retailhero_abcd/full")
        with np.load(folder / "bootstrap_results.npz") as archive:
            np.testing.assert_allclose(samples[:, -1], archive["causalpfn_Original"], atol=1e-10, rtol=0)
            for c in CORE:
                draws[host, c] = archive[c if host == "CHAUN" else f"{host.lower()}_{c}"]
    return draws


def export(inputs):
    lock = x5.read(OUT / "lock.json")
    x5.checked(OUT / "lock.json", x5.read(x5.REPORT / "kanite/results.json")["policies_lock_sha256"])
    validation = validation_scores(inputs, lock)
    chosen = selections(validation)
    grid = pd.read_csv(x5.REPORT / "kanite/grid.csv").set_index(["config", "reach"])
    draws = paired_draws(inputs, lock, grid)
    winners = chosen[chosen.host.eq("CausalPFN") & chosen.selection.eq("Best of 16")].set_index("reach")
    for i, row in chosen.iterrows():
        r, h, c = row.reach, row.host, row.config
        ref = winners.loc[r, "config"]
        j = REACHES.index(r)
        score = grid.loc[(c, r), h]
        chosen.loc[i, "evaluation"] = score
        chosen.loc[i, "reference_config"] = ref
        delta = score - grid.loc[(ref, r), "CausalPFN"]
        for name, value in uncertainty(delta, draws[h, c][:, j] - draws["CausalPFN", ref][:, j]).items():
            chosen.loc[i, name] = value
    effects = []
    for h in HOSTS:
        for block in "ABCD":
            pairs = []
            for c in CORE:
                active = x5.selected_components(c)
                if block in active:
                    pairs.append((c, active.replace(block, "") or "Original"))
            for effect, contrasts in [("Marginal", pairs), ("Full minus removal", [pairs[-1]])]:
                assert pairs[-1][0] == "ABCD" and len(pairs) == 8
                for j, r in enumerate(REACHES):
                    gain = np.mean([grid.loc[(a, r), h] - grid.loc[(b, r), h] for a, b in contrasts])
                    boot = np.mean([draws[h, a][:, j] - draws[h, b][:, j] for a, b in contrasts], axis=0)
                    effects.append(
                        dict(host=h, component=block, reach=r, effect=effect, **uncertainty(gain, boot))
                    )
    DEST.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("validation", validation.reset_index()),
        ("selected", chosen),
        ("components", pd.DataFrame(effects)),
    ]:
        dest = DEST / f"{name}.csv"
        pending = dest.with_suffix(".pending")
        frame.to_csv(pending, index=False, lineterminator="\n")
        pending.replace(dest)
    print(chosen.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=x5.ROOT / "outputs")
    export(parser.parse_args().inputs)
