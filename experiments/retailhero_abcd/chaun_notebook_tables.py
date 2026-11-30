"""Refresh aggregate inputs for the CHAUN/CausalPFN notebook on the prepared X5 project."""

import argparse
from itertools import combinations
from pathlib import Path

import chaun_metrics as original
import numpy as np
import pandas as pd
import run as x5
from chaun_config import ARCHIVED_SEED, CONFIGS, CORE, PRIMARY_REACH, REACHES, SECONDARY_REACHES, SEEDS
from numba import config as numba_config
from numba import set_num_threads

REPORT = x5.REPORT / "chaun"


def paired_seed_scores(causal_scores, chaun_scores):
    keys = ["config", "seed", "reach"]
    left = causal_scores.rename(columns={"value": "CausalPFN"})
    right = chaun_scores.rename(columns={"policy": "config", "value": "CHAUN"})
    pairs = left.merge(right[keys + ["CHAUN"]], on=keys, how="left", validate="one_to_one")
    if pairs["CHAUN"].isna().any():
        raise ValueError("Missing CHAUN score for a completed explicit-seed CausalPFN fit")
    pairs["gap"] = pairs.CHAUN - pairs.CausalPFN
    return pairs[keys + ["CHAUN", "CausalPFN", "gap"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study-root", type=Path, default=x5.ROOT, help="Checkout containing the prepared outputs"
    )
    outputs = parser.parse_args().study_root.resolve() / "outputs"
    base = outputs / "retailhero_abcd/full"
    out = outputs / "retailhero_chaun"
    x5.PREPARED = outputs / "retailhero_removal/prepared.npz"
    x5.ROSTER = outputs / "retailhero_followup_v2/roster.npz"
    target = REPORT / "notebook-tables"
    target.mkdir(exist_ok=True)

    def publish(frame, name, destination=target):
        temp = destination / (name + ".pending")
        frame.to_csv(temp, index=False)
        temp.replace(destination / name)

    design = x5.read(out / "design.json")
    cr, pr = x5.read(REPORT / "results.json"), x5.read(x5.REPORT / "results.json")
    for name, digest in cr["files"].items():
        x5.checked(REPORT / name, digest)
    x5.checked(out / "bootstrap_results.npz", cr["bootstrap_sha256"])
    x5.checked(out / "policies_locked.json", cr["lock_sha256"])
    x5.checked(base / "policies_locked.json", pr["lock_sha256"])
    lock = x5.read(out / "policies_locked.json")["identity"]
    assert cr["labels_sha256"] == pr["labels_sha256"] and cr["bootstrap_seed"] == pr["bootstrap_seed"]
    data = x5.cohort("full")
    ids = data["test"]["id"]
    assert lock["ids"] == x5.id_hash(ids) == x5.read(base / "policies_locked.json")["evaluation_ids"]
    with np.load(out / "bootstrap_results.npz") as a, np.load(base / "bootstrap_results.npz") as b:
        np.testing.assert_array_equal(a["causalpfn_Original"], b["causalpfn_Original"])
        draws = {
            **{f"chaun_{c}": a[c] for c in CONFIGS},
            **{f"causalpfn_{c}": b[f"causalpfn_{c}"] for c in CONFIGS},
        }
    old = pd.read_csv(x5.REPORT / "decision-table.csv").query("host=='causalpfn'")
    cha = (
        pd.read_csv(REPORT / "decision-table.csv")
        .rename(columns={"value": "challenger_value", "fit_seconds": "sum_wall_seconds"})
        .assign(host="chaun", gpu_hours=0.0)
    )
    cha["input_columns"] = cha.config.map(old.drop_duplicates("config").set_index("config").input_columns)
    table = pd.concat([old, cha], ignore_index=True)
    point = {
        f"{host}_{c}": rows.set_index("reach").loc[list(REACHES), "challenger_value"].to_numpy()
        for (host, c), rows in table.groupby(["host", "config"])
    }
    head_to_head = []
    for c in CONFIGS:
        left, right = f"chaun_{c}", f"causalpfn_{c}"
        for j, r in enumerate(REACHES):
            u = original.uncertainty(point[left][j] - point[right][j], draws[left][:, j] - draws[right][:, j])
            head_to_head.append(
                dict(
                    config=c,
                    reach=r,
                    chaun=point[left][j],
                    causalpfn=point[right][j],
                    gap=u["gain"],
                    low=u["low_95"],
                    high=u["high_95"],
                    p=u["p_centered"],
                )
            )
    head_to_head = pd.DataFrame(head_to_head)
    family = head_to_head.config.isin(CORE) & head_to_head.reach.eq(PRIMARY_REACH)
    head_to_head.loc[family, "holm16_at_10"] = original.holm(head_to_head.loc[family, "p"])
    publish(head_to_head, "host-comparisons.csv", REPORT)

    effects = []
    for block in "ABCD":
        pairs = [
            (c, "".join(sorted(set("" if c == "Original" else c) | {block}))) for c in CORE if block not in c
        ]
        assert len(pairs) == 8
        marginal, samples = {}, {}
        for h in ("CHAUN", "CausalPFN"):
            prefix = h.lower() + "_"
            marginal[h] = np.mean([point[prefix + b] - point[prefix + a] for a, b in pairs], axis=0)
            samples[h] = np.mean([draws[prefix + b] - draws[prefix + a] for a, b in pairs], axis=0)
        marginal["Difference"] = marginal["CHAUN"] - marginal["CausalPFN"]
        samples["Difference"] = samples["CHAUN"] - samples["CausalPFN"]
        for j, r in enumerate(REACHES):
            for h in marginal:
                low, high = np.quantile(samples[h][:, j], [0.025, 0.975])
                effects.append(
                    dict(component=block, host=h, reach=r, gain=marginal[h][j], low=low, high=high)
                )
    publish(pd.DataFrame(effects), "host-component-effects.csv", REPORT)
    changes, contrasts = [], []
    for host in ("chaun", "causalpfn"):
        baseline = f"{host}_Original"
        for c in CONFIGS:
            key = f"{host}_{c}"
            gain, boot = point[key] - point[baseline], draws[key] - draws[baseline]
            old_ci = table.query("host==@host and config==@c").sort_values("reach")[["low_95", "high_95"]]
            np.testing.assert_allclose(np.quantile(boot, [0.025, 0.975], axis=0).T, old_ci, atol=1e-9)
            for i, j in combinations(range(len(REACHES)), 2):
                low, high = np.quantile(boot[:, j] - boot[:, i], [0.025, 0.975])
                changes.append(
                    dict(
                        host=host,
                        config=c,
                        earlier_reach=REACHES[i],
                        later_reach=REACHES[j],
                        earlier_gain=gain[i],
                        later_gain=gain[j],
                        change=gain[j] - gain[i],
                        low_95=low,
                        high_95=high,
                    )
                )
        for left, right in [
            ("D", "Original"),
            ("ABCD", "Original"),
            *[("ABCD", "ABCD".replace(b, "")) for b in "ABCD"],
        ]:
            contrasts.append((f"{host}_{left}", f"{host}_{right}"))
    contrasts.append((f"chaun_{cr['selected']}", "causalpfn_Original"))
    rows = []
    for left, right in contrasts:
        for j, r in enumerate(REACHES):
            rows.append(
                dict(
                    challenger=left,
                    reference=right,
                    reach=r,
                    **original.uncertainty(
                        point[left][j] - point[right][j], draws[left][:, j] - draws[right][:, j]
                    ),
                )
            )
    comparisons = pd.DataFrame(rows)
    # Cross-check the four published confirmatory calculations on the reused cohort.
    for row in cr["primary"]:
        right = row["reference"] if row["reference"].startswith("causalpfn_") else "chaun_" + row["reference"]
        saved = comparisons[
            (comparisons.challenger == "chaun_" + row["challenger"])
            & (comparisons.reference == right)
            & (comparisons.reach == PRIMARY_REACH)
        ]
        np.testing.assert_allclose(
            saved[["gain", "low_95", "high_95"]].iloc[0], [row[k] for k in ("gain", "low_95", "high_95")]
        )
    publish(pd.DataFrame(changes), "budget-changes.csv")
    publish(comparisons, "contrasts.csv")
    val = data["validation"]
    validation = []
    scatter_reaches = (PRIMARY_REACH, *SECONDARY_REACHES)
    for c in CONFIGS:
        for host, seeds, models in (
            ("causalpfn", [ARCHIVED_SEED], base / "models"),
            ("chaun", SEEDS, out / "models"),
        ):
            seed_scores = []
            for seed in seeds:
                folder = models / f"{host}_{seed}_{c}"
                if host == "chaun":
                    x5.checked(folder / "complete.json", lock["manifests"][folder.name])
                record = x5.read(folder / "complete.json")
                x5.checked(folder / "predictions.npz", record["files"]["predictions.npz"])
                with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["id_validation"], val["id"])
                    scores = z["validation"]
                values = [x5.policy_value(scores, val["id"], val["t"], val["y"], r) for r in scatter_reaches]
                np.testing.assert_allclose(
                    values[
                        scatter_reaches.index(
                            PRIMARY_REACH if host == "chaun" else x5.DESIGN["primary_reach"]
                        )
                    ],
                    record["validation_value"],
                    rtol=0,
                    atol=1e-9,
                )
                seed_scores.append(values)
            for r, mean in zip(scatter_reaches, np.mean(seed_scores, axis=0), strict=True):
                validation.append(dict(host=host, config=c, reach=r, validation_score=mean))
    validation = pd.DataFrame(validation)
    for r in scatter_reaches:
        filename = "validation.csv" if r == PRIMARY_REACH else f"validation-{round(100 * r)}pct.csv"
        publish(validation.loc[validation.reach.eq(r)], filename)

    labels = x5.PREPARED.with_name("test_labels.npz")
    x5.checked(labels, cr["labels_sha256"])
    with np.load(labels) as z:
        np.testing.assert_array_equal(z["client_id"], ids)
        t, y = z["t"].astype(np.int32), z["y"].astype(np.int32)
    direct = outputs / "retailhero_direct_llm/full"
    ev = x5.read(direct / "evaluation/evaluation.json")
    assert ev["bootstrap_seed"] == cr["bootstrap_seed"] and ev["reference_lock_sha256"] == pr["lock_sha256"]
    assert ev["roster_sha256"] == lock["ids"] and ev["labels_sha256"] == cr["labels_sha256"]
    for filename in ("scores.csv", "contrasts.csv"):
        x5.checked(direct / "evaluation" / filename, ev["table_sha256"][filename])
    x5.checked(direct / "predictions.npz", ev["predictions_sha256"])
    with np.load(direct / "predictions.npz") as z:
        np.testing.assert_array_equal(z["row_id"], ids)
        orders = x5.rank_policy(z["score"], ids)[None, :].astype(np.int32)
    set_num_threads(min(8, numba_config.NUMBA_NUM_THREADS))
    boot = original.bootstrap_values(
        original.draw_counts(t, cr["bootstrap_seed"]),
        orders,
        t,
        y,
        np.array([round(r * len(ids)) for r in REACHES]),
    )[:, 0, :]
    scores = pd.read_csv(direct / "evaluation/scores.csv")
    diffs = pd.read_csv(direct / "evaluation/contrasts.csv")
    scores = scores[~scores.policy.str.startswith("ptonet")].copy()
    diffs = diffs[~diffs.reference.str.startswith("ptonet")].copy()
    direct_value = scores[scores.policy.eq("direct_qwen")].sort_values("reach").value.to_numpy()
    for key in ("direct_qwen", "causalpfn_Original"):
        ref = scores if key == "direct_qwen" else diffs
        ref = ref[ref["policy" if key == "direct_qwen" else "reference"].eq(key)].sort_values("reach")
        np.testing.assert_allclose(
            np.quantile(boot if key == "direct_qwen" else boot - draws[key], [0.025, 0.975], axis=0).T,
            ref[["low_95", "high_95"]],
            atol=1e-9,
        )
    extra_scores, extra_diffs = [], []
    for c in ("Original", "ABCD"):
        key = f"chaun_{c}"
        for j, r in enumerate(REACHES):
            lo, hi = np.quantile(draws[key][:, j], [0.025, 0.975])
            extra_scores.append(
                dict(
                    cohort="full",
                    policy=key,
                    reach=r,
                    customers=len(ids),
                    selected=round(r * len(ids)),
                    seeds=len(SEEDS),
                    value=point[key][j],
                    low_95=lo,
                    high_95=hi,
                )
            )
            lo, hi = np.quantile(boot[:, j] - draws[key][:, j], [0.025, 0.975])
            extra_diffs.append(
                dict(
                    cohort="full",
                    challenger="direct_qwen",
                    reference=key,
                    reach=r,
                    gain=direct_value[j] - point[key][j],
                    low_95=lo,
                    high_95=hi,
                )
            )
    publish(pd.concat([scores, pd.DataFrame(extra_scores)], ignore_index=True), "direct-scores.csv")
    publish(pd.concat([diffs, pd.DataFrame(extra_diffs)], ignore_index=True), "direct-contrasts.csv")

    matched = []
    for c in CORE:
        for s in SEEDS:
            folder = outputs / "retailhero_matched_seeds/full/models" / f"causalpfn_{s}_{c}"
            if not (folder / "complete.json").is_file():
                continue
            rec = x5.read(folder / "complete.json")
            assert (rec["config"], rec["seed"], rec["host"], rec["stratifier_random_state"]) == (
                c,
                s,
                "causalpfn",
                s,
            )
            assert rec["identity"]["roster"] == design["roster"]
            x5.checked(folder / "predictions.npz", rec["files"]["predictions.npz"])
            with np.load(folder / "predictions.npz") as z:
                np.testing.assert_array_equal(z["id_test"], ids)
                for r in REACHES:
                    matched.append(
                        dict(
                            host="causalpfn",
                            config=c,
                            seed=s,
                            reach=r,
                            value=x5.policy_value(z["test"], ids, t, y, r),
                        )
                    )
    matched = pd.DataFrame(matched, columns=["host", "config", "seed", "reach", "value"])
    publish(matched, "explicit-seeds.csv")
    publish(
        paired_seed_scores(matched, pd.read_csv(REPORT / "seed-policies.csv")),
        "explicit-seed-host-comparisons.csv",
        REPORT,
    )


if __name__ == "__main__":
    main()
