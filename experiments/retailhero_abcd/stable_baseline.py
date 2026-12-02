"""More ways to measure each policy's test gain over CausalPFN Original in the stable X5 study.

The preregistered scoring (``stable_confirm.py score``) reports Qini and the yield at 10% and 30% reach. This script
reads the same locked test predictions and the same test outcomes again and adds descriptive views of the same
comparison. Nothing here was preregistered, and no interval is adjusted for the number of comparisons.

* **By reach.** Yield and cumulative incremental buyers at every reach from 1% to 100%, with the gain over the
  baseline and its customer-bootstrap 95% interval.
* **Share of resamples ahead.** How often the policy beats the baseline when customers, or customers and seeds,
  are resampled.
* **By training seed.** Each single-seed PTONet and CHAUN ranking against the baseline.
* **Swapped customers.** At a given reach the two rankings share some customers. The gain can only come from the
  customers one ranking targets and the other does not, so their SMS effect is compared directly.
* **Qwen3 8B alone.** Two rankings that use no host model are scored the same way on the same customers: the
  frozen model's direct prompt from the earlier direct-LLM benchmark, and the adapter's score C used as the ranking.

The script first reproduces the published test scores from the locked predictions and stops if any value differs.

    python experiments/retailhero_abcd/stable_baseline.py
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import stable_scores as ss
from chaun_config import CORE
from numba import set_num_threads

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_stable_oof"
PREPARED_SOURCE = ROOT.parent / "causal-uplift-engine/outputs/retailhero_removal/prepared.npz"
DIRECT = ROOT.parent / "causal-uplift-engine/outputs/retailhero_direct_llm/full/predictions.npz"
DIRECT_RECORD = ROOT / "reports/retailhero_abcd/direct-llm-run.json"
DIRECT_SCORES = ROOT / "reports/retailhero_abcd/direct-llm-scores.csv"
HOSTS = ("PTONet", "CHAUN", "CausalPFN")
SEEDED = ("PTONet", "CHAUN")
LLM = "Qwen3 8B"
LLM_ALONE = ((LLM, "Direct prompt"), (LLM, "Score C alone"))
REFERENCE = ("CausalPFN", "Original")
REPS = 5000
CUSTOMER_SEED = 60270  # The customer and seed draws of the preregistered scoring.
SEED_DRAW_SEED = 60271
SWAP_REACHES = (5, 10, 20, 30, 50)
SWAP_CHUNK = 500
PUBLISHED = {"yield_10": 9, "yield_30": 29, "qini": ss.GRID}  # Column of each published measure in the value cube.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(confirm):
    """The locked rankings and the test treatment and outcome, after checking the preregistered scoring exists."""
    plan = json.loads((confirm / "preregistration.json").read_bytes())
    archive = confirm / "locked_test_predictions.npz"
    if sha(archive) != plan["locked_predictions_sha256"]:
        raise ValueError("The test predictions differ from the preregistered lock")
    recorded = json.loads((confirm / "results/complete.json").read_bytes())
    if recorded["preregistration_sha256"] != sha(confirm / "preregistration.json"):
        raise ValueError("Score the preregistered claims before adding descriptive views")
    for name, digest in recorded["files"].items():
        if sha(confirm / "results" / name) != digest:
            raise ValueError(f"{name} changed after test scoring")
    keys = [(h, c) for h in HOSTS for c in CORE]
    k = len(ss.SEEDS)
    with np.load(archive, allow_pickle=False) as z:
        ids = z["test_id"]
        ranks = []
        for host, config in keys:
            rows = [ss.seed_ranks(row, ids) for row in z[f"{host}|{config}"]]
            ranks.append(np.stack(rows * (k // len(rows))))  # CausalPFN's single fit fills every seed slot.
    for policy, scores in zip(LLM_ALONE, llm_alone(confirm, ids), strict=True):
        keys.append(policy)
        ranks.append(np.stack([ss.seed_ranks(scores, ids)] * k))  # One ranking fills every seed slot.
    labels = PREPARED_SOURCE.with_name("test_labels.npz")
    manifest = json.loads(labels.with_name("data_manifest.json").read_bytes())
    if sha(labels) != manifest["output_sha256"][labels.name]:
        raise ValueError("The test labels differ from their manifest")
    with np.load(PREPARED_SOURCE, allow_pickle=False) as data, np.load(labels, allow_pickle=False) as saved:
        np.testing.assert_array_equal(data["client_id"][data["test_index"]], ids)
        np.testing.assert_array_equal(saved["client_id"], ids)
        t, y = (saved[key].astype(np.int32) for key in ("t", "y"))
    return keys, np.stack(ranks).astype(np.int32), ids, t, y


def llm_alone(confirm, ids):
    """Test scores of the two rankings that use Qwen3 8B without a host model; a higher score is targeted first."""
    if sha(DIRECT) != json.loads(DIRECT_RECORD.read_bytes())["predictions_sha256"]:
        raise ValueError("The direct-prompt predictions differ from the published direct-LLM run")
    with np.load(DIRECT, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["row_id"], ids)
        direct = z["score"].astype(np.float64)
    feature = confirm.parent / "inputs/C_test.npz"
    if sha(feature) != json.loads(feature.with_suffix(".json").read_bytes())["sha256"]:
        raise ValueError("The test C scores differ from their record")
    with np.load(feature, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["id"], ids)
        adapter = z["score"].astype(np.float64)
    return direct, adapter


def check_direct(keys, values):
    """The direct prompt's yields must match the earlier direct-LLM benchmark on the same customers."""
    published = pd.read_csv(DIRECT_SCORES)
    published = published[published.cohort.eq("full") & published.policy.eq("direct_qwen")]
    p = keys.index(LLM_ALONE[0])
    for row in published.itertuples():
        ours = values["point"][0, p, round(100 * row.reach) - 1]
        np.testing.assert_allclose(ours, row.value, rtol=0, atol=1e-9, err_msg=f"Direct prompt at {row.reach}")
    return len(published)


def one_sided(gain, boot):
    """Shifted-bootstrap p-value for gain > 0 and the one-sided 95% lower bound, as in the preregistered scoring."""
    centered = boot - gain
    p = (1 + np.count_nonzero(centered >= gain)) / (len(boot) + 1)
    return float(p), float(gain - np.quantile(centered, 0.95))


def llm_table(keys, values):
    """The Qwen-alone rankings against CausalPFN Original, in the columns of the published test scores."""
    base = keys.index(REFERENCE)
    rows = []
    for policy in LLM_ALONE:
        p = keys.index(policy)
        for measure, m in PUBLISHED.items():
            gain = values["point"][0, p, m] - values["point"][0, base, m]
            row = dict(host=policy[0], configuration=policy[1], reference_host=REFERENCE[0], reference=REFERENCE[1],
                       measure=measure, value=values["point"][0, p, m], reference_value=values["point"][0, base, m],
                       gain=gain, seeds_better=int((values["seed"][:, p, m] > values["seed"][:, base, m]).sum()))
            for kind in ("joint", "customer"):
                boot = values[kind][:, p, m] - values[kind][:, base, m]
                pv, lower = one_sided(gain, boot)
                row.update({f"{kind}_p": pv, f"{kind}_lower95": lower, f"{kind}_low": np.quantile(boot, 0.025),
                            f"{kind}_high": np.quantile(boot, 0.975)})
            rows.append(row)
    return pd.DataFrame(rows)


def cubes(ranks, ids, t, y, reps):
    """Value of every policy at each reach (columns 0-99) and its Qini (column 100), for each resampling scheme."""
    n, k = len(ids), ranks.shape[1]
    idrank = np.argsort(np.argsort(ids, kind="stable"), kind="stable").astype(np.int64)
    cutoffs = np.array([round(g * n / ss.GRID) for g in range(1, ss.GRID + 1)], dtype=np.int64)
    every_reach = np.arange(ss.GRID, dtype=np.int64)
    rng = np.random.default_rng(SEED_DRAW_SEED)
    joint_seeds = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(reps)]).astype(np.int64)
    counts = ss.draw_counts(t, CUSTOMER_SEED, reps)
    runs = {"point": (np.ones((1, k), np.int64), np.ones((1, n), np.uint8)),
            "seed": (np.eye(k, dtype=np.int64), np.ones((k, n), np.uint8)),
            "joint": (joint_seeds, counts), "customer": (np.ones((reps, k), np.int64), counts)}
    values = {name: ss.values_for(name, ranks, sc, w, idrank, t, y, cutoffs, every_reach)
              for name, (sc, w) in runs.items()}
    return values, counts, cutoffs, ss.ensemble_orders(ranks, idrank)


def check_published(confirm, keys, values):
    """Stop unless the locked predictions reproduce every published contrast with CausalPFN Original."""
    published = pd.read_csv(confirm / "results/test_scores.csv")
    published = published[published.reference_host.eq(REFERENCE[0]) & published.reference.eq(REFERENCE[1])]
    base = keys.index(REFERENCE)
    for row in published.itertuples():
        p, m = keys.index((row.host, row.configuration)), PUBLISHED[row.measure]
        ours = [values["point"][0, p, m], values["point"][0, p, m] - values["point"][0, base, m]]
        theirs = [row.value, row.gain]
        for kind in ("joint", "customer"):
            boot = values[kind][:, p, m] - values[kind][:, base, m]
            ours += list(np.quantile(boot, [0.025, 0.975]))
            theirs += [getattr(row, f"{kind}_low"), getattr(row, f"{kind}_high")]
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-9, err_msg=f"{row.host} {row.configuration}")
        ahead = int((values["seed"][:, p, m] > values["seed"][:, base, m]).sum())
        if ahead != row.seeds_better:
            raise ValueError(f"Seed count differs for {row.host} {row.configuration} {row.measure}")
    return len(published)


def reach_table(keys, values, cutoffs):
    """Yield and cumulative incremental buyers at each reach, with the gain over the baseline."""
    base = keys.index(REFERENCE)
    share = cutoffs / cutoffs[-1]  # The exact share of customers targeted at each reach, as in the Qini area.
    point, boot = values["point"][0, :, :ss.GRID], values["customer"][:, :, :ss.GRID]
    rows = []
    for p, (host, config) in enumerate(keys):
        gain, draws = point[p] - point[base], boot[:, p] - boot[:, base]
        low, high = np.quantile(draws, [0.025, 0.975], axis=0)
        rows.append(pd.DataFrame(dict(
            host=host, configuration=config, reach=np.arange(1, ss.GRID + 1),
            yield_per_1000_sms=point[p], baseline_yield=point[base], yield_gain=gain, yield_gain_low=low,
            yield_gain_high=high, buyers_per_1000_customers=point[p] * share,
            baseline_buyers=point[base] * share, buyers_gain=gain * share, buyers_gain_low=low * share,
            buyers_gain_high=high * share,
            share_ahead=np.nan if p == base else (draws > 0).mean(axis=0))))
    return pd.concat(rows, ignore_index=True)


def share_table(keys, values):
    """Share of bootstrap resamples in which each policy beats the baseline on the published measures."""
    base = keys.index(REFERENCE)
    rows = []
    for p, (host, config) in enumerate(keys):
        if p == base:
            continue
        for measure, m in PUBLISHED.items():
            row = dict(host=host, configuration=config, measure=measure)
            for kind in ("joint", "customer"):
                row[f"{kind}_share_ahead"] = float((values[kind][:, p, m] > values[kind][:, base, m]).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def seed_table(keys, values):
    """Each single-seed PTONet and CHAUN ranking against CausalPFN Original."""
    base = keys.index(REFERENCE)
    rows = []
    for p, (host, config) in enumerate(keys):
        if host not in SEEDED:
            continue
        for measure, m in PUBLISHED.items():
            for seed, (value, reference) in enumerate(zip(values["seed"][:, p, m], values["seed"][:, base, m],
                                                          strict=True), 1):
                rows.append(dict(host=host, configuration=config, seed=seed, measure=measure, value=value,
                                 baseline_value=reference, gain=value - reference))
    return pd.DataFrame(rows)


def swap_table(keys, orders, counts, cutoffs, t, y):
    """SMS effect among the customers only one of the two rankings targets, at each reach in SWAP_REACHES."""
    base, n = keys.index(REFERENCE), len(t)
    arms = [(t == 1), (t == 0)]
    columns, index = [], []
    for p, (host, config) in enumerate(keys):
        if p == base:
            continue
        for reach in SWAP_REACHES:
            cut = cutoffs[reach - 1]
            ours, theirs = np.zeros(n, bool), np.zeros(n, bool)
            ours[orders[p, :cut]] = True
            theirs[orders[base, :cut]] = True
            index.append((host, config, reach, float((ours & theirs).sum() / cut), int((ours & ~theirs).sum())))
            for group in (ours & ~theirs, theirs & ~ours):
                for arm in arms:
                    columns += [group & arm, group & arm & (y == 1)]
    design = np.stack(columns, axis=1).astype(np.float32)

    def effects(weights):
        sums = (weights.astype(np.float32) @ design).reshape(len(weights), len(index), 2, 2, 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = sums[..., 1] / sums[..., 0]  # (draws, comparison, group, arm): purchase rate
        return 1000 * (rate[..., 0] - rate[..., 1])  # SMS minus no-SMS, per group

    point = effects(np.ones((1, n), np.uint8))[0]
    boot = np.concatenate([effects(counts[i:i + SWAP_CHUNK]) for i in range(0, len(counts), SWAP_CHUNK)])
    rows = []
    for j, (host, config, reach, shared, swapped) in enumerate(index):
        difference = boot[:, j, 0] - boot[:, j, 1]
        usable = np.isfinite(difference)
        low, high = np.quantile(difference[usable], [0.025, 0.975])
        rows.append(dict(
            host=host, configuration=config, reach=reach, shared_share=shared, swapped_customers=swapped,
            policy_only_yield=point[j, 0], baseline_only_yield=point[j, 1], difference=point[j, 0] - point[j, 1],
            difference_low=low, difference_high=high, share_ahead=float((difference[usable] > 0).mean()),
            usable_draws=int(usable.sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    set_num_threads(args.threads)
    confirm = args.run.resolve() / "confirm"
    keys, ranks, ids, t, y = load(confirm)
    values, counts, cutoffs, orders = cubes(ranks, ids, t, y, REPS)
    checked = check_published(confirm, keys, values)
    print(f"Reproduced {checked} published contrasts with CausalPFN Original", flush=True)
    print(f"Reproduced {check_direct(keys, values)} published direct-prompt yields", flush=True)
    tables = {"reach.csv": reach_table(keys, values, cutoffs), "share_ahead.csv": share_table(keys, values),
              "seeds.csv": seed_table(keys, values), "llm_alone.csv": llm_table(keys, values),
              "swaps.csv": swap_table(keys, orders, counts, cutoffs, t, y)}
    dest = confirm / "baseline_views"
    dest.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(dest / name, index=False, lineterminator="\n")
    record = dict(locked_predictions_sha256=sha(confirm / "locked_test_predictions.npz"),
                  test_scores_sha256=sha(confirm / "results/test_scores.csv"), reps=REPS,
                  customer_seed=CUSTOMER_SEED, seed_draw_seed=SEED_DRAW_SEED, reproduced_contrasts=checked,
                  note="Descriptive views computed after the preregistered scoring. Not preregistered or adjusted.",
                  files={name: sha(dest / name) for name in tables})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {', '.join(tables)} to {dest}", flush=True)


if __name__ == "__main__":
    main()
