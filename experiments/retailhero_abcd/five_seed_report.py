"""Audit and score the completed four-model X5 replication on five matched seeds."""

import argparse
from itertools import product
from pathlib import Path

import run as x5

# isort: split
import numpy as np
import pandas as pd
from chaun_config import BOOTSTRAP_SEED, CORE, SEEDS
from chaun_metrics import bootstrap_values, draw_counts, uncertainty
from numba import config, set_num_threads
from reach_selection import BUDGETS, DEST, HOSTS, selections


def load_studies(inputs, kanite):
    matched = inputs / "retailhero_matched_seeds"
    manifest = x5.read(matched / "manifest.json")
    for filename, field in [
        ("design.json", "design_sha256"),
        ("environment.json", "environment_sha256"),
        ("scores.csv", "scores_sha256"),
    ]:
        x5.checked(matched / filename, manifest[field])
    studies = {}
    for h in HOSTS[:2]:
        markers = {
            Path(c["path"]).name: c["manifest_sha256"] for c in manifest["cells"] if c["host"] == h.lower()
        }
        studies[h] = (matched / "full/models", markers)
    for h, folder, filename, key, scores_hash in [
        ("CHAUN", inputs / "retailhero_chaun", "policies_locked.json", "manifests", "predictions_sha256"),
        ("KANITE", kanite, "lock.json", "fits", "archive"),
    ]:
        lock = x5.read(folder / filename)
        x5.checked(folder / "design.json", lock["identity"]["design"])
        x5.checked(folder / "locked_predictions.npz", lock[scores_hash])
        studies[h] = (folder / "models", lock["identity"][key])
    return studies


def load_fits(inputs, studies, *, with_curve_metrics=False):
    data = x5.cohort(
        "full",
        prepared=inputs / "retailhero_removal/prepared.npz",
        roster_path=inputs / "retailhero_followup_v2/roster.npz",
    )
    label_path = inputs / "retailhero_removal/test_labels.npz"
    x5.checked(label_path, x5.read(x5.REPORT / "results.json")["labels_sha256"])
    with np.load(label_path) as labels:
        np.testing.assert_array_equal(labels["client_id"], data["test"]["id"])
        data["test"].update(t=labels["t"], y=labels["y"])
    rows, rankings = [], {}
    for host, c, seed in product(HOSTS, CORE, SEEDS):
        models, markers = studies[host]
        folder = models / (f"{c}_{seed}" if host == "KANITE" else f"{host.lower()}_{seed}_{c}")
        marker = folder / "complete.json"
        x5.checked(marker, markers[folder.name])
        fit = x5.read(marker)
        if (fit["config"], fit["seed"]) != (c, seed):
            raise ValueError(f"Unexpected fit identity in {marker}")
        if host == "CausalPFN" and fit["stratifier_random_state"] != seed:
            raise ValueError(f"Unexpected context seed in {marker}")
        for filename, digest in fit["files"].items():
            x5.checked(folder / filename, digest)
        seconds = fit["seconds" if host == "KANITE" else "runtime_seconds"]
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid recorded time in {marker}")
        row = dict(
            model=host,
            configuration=c,
            seed=seed,
            seconds=seconds,
            context_fit_seconds=fit.get("train_s"),
            inference_seconds=fit.get("inference_seconds"),
            fit_sha256=markers[folder.name],
        )
        scores_path = folder / ("scores.npz" if host == "KANITE" else "predictions.npz")
        with np.load(scores_path) as scores:
            for part, label in [("validation", "validation"), ("test", "evaluation")]:
                split = data[part]
                np.testing.assert_array_equal(split["id"], scores[f"id_{part}"])
                for reach in BUDGETS:
                    row[f"{label}_{reach:.0%}"] = x5.policy_value(
                        scores[part], split["id"], split["t"], split["y"], reach
                    )
            rankings[host, c, seed] = x5.rank_policy(scores["test"], data["test"]["id"]).astype(np.int32)
            if with_curve_metrics:
                from sklift.metrics import qini_auc_score, uplift_auc_score

                test = data["test"]
                row["qini"] = qini_auc_score(test["y"], scores["test"], test["t"])
                row["auuc"] = uplift_auc_score(test["y"], scores["test"], test["t"])
        primary = "validation_10%" if host == "CHAUN" else "validation_30%"
        np.testing.assert_allclose(
            row[primary], fit.get("validation_value", fit.get("validation")), atol=1e-8
        )
        rows.append(row)
    return pd.DataFrame(rows), rankings, data["test"]


def compare(fits, rankings, test):
    scores = fits.groupby(["model", "configuration"]).mean(numeric_only=True)
    valid = scores[["validation_10%", "validation_30%"]].copy()
    valid.columns = pd.Index(BUDGETS, name="reach")
    chosen = selections(valid.rename_axis(index=["host", "config"]).stack())
    # Draw once per customer and share the draws across seeds, reaches and model choices.
    policies = list(chosen[["host", "config"]].drop_duplicates().itertuples(index=False, name=None))
    ranks = np.stack([rankings[h, c, seed] for h, c in policies for seed in SEEDS])
    sizes = np.array([round(r * len(test["id"])) for r in BUDGETS])
    set_num_threads(min(12, config.NUMBA_NUM_THREADS))
    unit_weights = np.ones((1, len(test["id"])), dtype=np.uint8)
    points = bootstrap_values(unit_weights, ranks, test["t"], test["y"], sizes)
    points = points.reshape(len(policies), len(SEEDS), len(BUDGETS)).mean(axis=1)
    np.testing.assert_allclose(points, scores.loc[policies, ["evaluation_10%", "evaluation_30%"]], atol=1e-8)
    boot = bootstrap_values(draw_counts(test["t"], BOOTSTRAP_SEED), ranks, test["t"], test["y"], sizes)
    boot = boot.reshape(len(boot), len(policies), len(SEEDS), len(BUDGETS)).mean(axis=2)
    reference = chosen[chosen.selection.eq("Best augmented")].set_index("reach").config
    contrasts = []
    for row in chosen.itertuples():
        ref = ("CausalPFN", reference[row.reach])
        policy = (row.host, row.config)
        j = BUDGETS.index(row.reach)
        metric = f"evaluation_{row.reach:.0%}"
        value = scores.at[policy, metric]
        delta = value - scores.at[ref, metric]
        paired = boot[:, policies.index(policy), j] - boot[:, policies.index(ref), j]
        contrasts.append(dict(evaluation=value, reference_config=ref[1], **uncertainty(delta, paired)))
    return chosen.join(pd.DataFrame(contrasts))


def export(inputs, kanite):
    fits, rankings, test = load_fits(inputs, load_studies(inputs, kanite))
    chosen = compare(fits, rankings, test)
    matched = inputs / "retailhero_matched_seeds"
    environment = x5.read(matched / "environment.json")
    kde = x5.read(kanite / "design.json")
    chaun = inputs / "retailhero_chaun"
    cde = x5.read(chaun / "design.json")
    if kde["torch"] != environment["pytorch"] or cde["torch"] != environment["pytorch"]:
        raise ValueError("PyTorch versions differ across studies")
    if kde["hardware"] != environment["gpu"] or kde["device"] != "cuda" or cde["device"] != "cpu":
        raise ValueError("Unexpected five-seed training device")
    DEST.mkdir(parents=True, exist_ok=True)
    fits.to_csv(DEST / "five-seed-fits.csv", index=False, lineterminator="\n")
    chosen.to_csv(DEST / "five-seed-selected.csv", index=False, lineterminator="\n")
    x5.write(
        DEST / "five-seed-environment.json",
        dict(
            runtime={k: environment[k] for k in ("platform", "python", "pytorch", "cuda", "gpu")},
            devices={"CausalPFN": "CUDA", "PTONet": "CPU", "CHAUN": "CPU", "KANITE": "CUDA"},
            seeds=list(SEEDS),
            configurations=list(CORE),
            matched_manifest_sha256=x5.sha(matched / "manifest.json"),
            chaun_lock_sha256=x5.sha(chaun / "policies_locked.json"),
            kanite_lock_sha256=x5.sha(kanite / "lock.json"),
        ),
    )
    print(fits.groupby("model").seconds.agg(["count", "sum", "median"]))
    print(chosen.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=x5.ROOT / "outputs")
    parser.add_argument("--kanite", type=Path, default=x5.ROOT / "outputs/retailhero_kanite_five_seeds")
    args = parser.parse_args()
    export(args.inputs, args.kanite)
