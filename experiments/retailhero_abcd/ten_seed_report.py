"""Verify the 480 challenger fits and summarize validation selection across ten seeds."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import run as x5
from chaun_config import CORE, REACHES, SEEDS
from ten_seed_extension import NEW, OUT

TABLES = x5.ROOT / "reports/x5-comparison"
MODELS = ("PTONet", "CHAUN", "KANITE")


def fit_folder(inputs, model, config, seed):
    if seed in SEEDS:
        folders = {
            "PTONet": inputs / "retailhero_matched_seeds/full",
            "CHAUN": inputs / "retailhero_chaun",
            "KANITE": x5.ROOT / "outputs/retailhero_kanite_five_seeds",
        }
        root = folders[model]
    else:
        root = OUT / model.lower()
    name = f"{config}_{seed}" if model == "KANITE" else f"{model.lower()}_{seed}_{config}"
    return root / "models" / name


def choose(matrix):
    means = matrix.mean(axis=1)
    return min(CORE, key=lambda c: (-means[c], len(x5.selected_components(c)), CORE.index(c)))


def summarize(scores):
    summary = []
    for (model, reach), group in scores[scores.reach.isin((0.1, 0.3))].groupby(["model", "reach"]):
        val = group.pivot(index="configuration", columns="seed", values="validation")
        test = group.pivot(index="configuration", columns="seed", values="evaluation")
        first = val.loc[:, list(SEEDS)]
        second = val.loc[:, list(NEW)]
        old, new, pooled = map(choose, (first, second, val))
        loo5 = sum(choose(first.drop(columns=s)) == old for s in SEEDS)
        loo10 = sum(choose(val.drop(columns=s)) == pooled for s in val.columns)
        summary.append(
            dict(
                model=model,
                reach=reach,
                original_five_choice=old,
                new_five_choice=new,
                ten_seed_choice=pooled,
                original_five_loo_agreement=loo5,
                ten_seed_loo_agreement=loo10,
                validation_mean=val.loc[pooled].mean(),
                evaluation_mean=test.loc[pooled].mean(),
                evaluation_sd=test.loc[pooled].std(),
                baseline_evaluation_mean=test.loc["Original"].mean(),
                gain_over_baseline=(test.loc[pooled] - test.loc["Original"]).mean(),
            )
        )
    return pd.DataFrame(summary)


def export(inputs):
    inputs = inputs.resolve()
    data = x5.cohort(
        "full",
        prepared=inputs / "retailhero_removal/prepared.npz",
        roster_path=inputs / "retailhero_followup_v2/roster.npz",
    )
    previous = pd.read_csv(TABLES / "five-seed-fits.csv").set_index(["model", "configuration", "seed"])
    designs = {}
    for model, archive in (
        ("CHAUN", inputs / "retailhero_chaun"),
        ("KANITE", x5.ROOT / "outputs/retailhero_kanite_five_seeds"),
    ):
        expected = x5.read(archive / "design.json")
        expected["seeds"] = list(NEW)
        if model == "CHAUN":
            expected["configurations"] = list(CORE)
        path = OUT / model.lower() / "design.json"
        if x5.read(path) != expected:
            raise ValueError(f"Unexpected {model} extension design")
        designs[model] = x5.sha(path)
    keys = list(product(MODELS, CORE, (*SEEDS, *NEW)))
    fits = {}
    for key in keys:
        model, config, seed = key
        folder = fit_folder(inputs, *key)
        marker = folder / "complete.json"
        digest = x5.sha(marker)
        if seed in SEEDS and digest != previous.at[key, "fit_sha256"]:
            raise ValueError(f"Original fit has changed: {folder}")
        record = x5.read(marker)
        if (record["config"], record["seed"]) != (config, seed):
            raise ValueError(f"Invalid identity: {folder}")
        if seed in NEW:
            if model == "PTONet":
                original = fit_folder(inputs, model, config, SEEDS[0]) / "complete.json"
                if record["identity"] != x5.read(original)["identity"]:
                    raise ValueError(f"Inputs or implementation changed: {folder}")
            elif record["design"] != designs[model]:
                raise ValueError(f"Training design changed: {folder}")
        for filename, expected in record["files"].items():
            x5.checked(folder / filename, expected)
        fits["/".join(map(str, key))] = digest

    lock = OUT / "verified-fits.json"
    if lock.exists() and x5.read(lock) != fits:
        raise ValueError("Fit identity changed after verification")
    if not lock.exists():
        x5.write(lock, fits)

    labels = inputs / "retailhero_removal/test_labels.npz"
    x5.checked(labels, x5.read(x5.REPORT / "results.json")["labels_sha256"])
    with np.load(labels) as saved:
        np.testing.assert_array_equal(saved["client_id"], data["test"]["id"])
        data["test"].update(t=saved["t"], y=saved["y"])
    rows = []
    for key in keys:
        model, config, seed = key
        folder = fit_folder(inputs, *key)
        record = x5.read(folder / "complete.json")
        archive = folder / ("scores.npz" if model == "KANITE" else "predictions.npz")
        with np.load(archive) as saved:
            by_reach = {
                r: dict(
                    model=model,
                    configuration=config,
                    seed=seed,
                    reach=r,
                    fit_sha256=fits["/".join(map(str, key))],
                )
                for r in REACHES
            }
            for part, metric in (("validation", "validation"), ("test", "evaluation")):
                split = data[part]
                np.testing.assert_array_equal(saved["id_" + part], split["id"])
                rank = x5.rank_policy(saved[part], split["id"])
                for reach, row in by_reach.items():
                    top = rank[: round(reach * len(rank))]
                    treated = split["t"][top] == 1
                    outcomes = split["y"][top]
                    row[metric] = 1000 * (outcomes[treated].mean() - outcomes[~treated].mean())
                    if seed in SEEDS and reach in (0.1, 0.3):
                        np.testing.assert_allclose(row[metric], previous.at[key, f"{metric}_{reach:.0%}"])
            primary = 0.1 if model == "CHAUN" else 0.3
            np.testing.assert_allclose(
                by_reach[primary]["validation"], record.get("validation_value", record.get("validation"))
            )
            rows.extend(by_reach.values())

    scores = pd.DataFrame(rows)
    assert len(scores) == 1920 and np.isfinite(scores[["validation", "evaluation"]]).all().all()
    summary = summarize(scores)
    published = pd.read_csv(TABLES / "five-seed-selected.csv").query("selection == 'Best of 16'")
    check = summary.merge(published, left_on=["model", "reach"], right_on=["host", "reach"], validate="1:1")
    assert len(check) == 6 and (check.original_five_choice == check.config).all()
    for name, table in (("scores", scores), ("selection", summary)):
        dest = TABLES / f"ten-seed-{name}.csv"
        tmp = dest.with_suffix(".pending")
        table.to_csv(tmp, index=False, lineterminator="\n")
        tmp.replace(dest)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    export(parser.parse_args().inputs)
