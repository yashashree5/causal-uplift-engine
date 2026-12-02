"""Score X5 out-of-fold predictions as seed ensembles, with a whole-curve measure and seed-aware bounds.

Three changes from ``corrected_selection.py``:

* **Seed ensemble.** Each configuration's policy averages the ten seeds' within-fold ranks per customer and ranks
  once, instead of averaging ten separate policies' yields. This is the policy one would deploy.
* **Whole-curve measure.** Besides top-k yield at 10% and 30% reach, every policy gets a Qini-style area:
  incremental buyers per 1,000 customers in the base, averaged over reaches 1%-100%, minus random targeting.
* **Joint bootstrap.** Each draw resamples customers (stratified by treatment within fold) *and* the ten training
  seeds (with replacement, shared across configurations), so bounds cover retraining as well as customers. Bounds
  from a customer-only bootstrap with the ten seeds fixed are reported beside them.

CausalPFN, the baseline model, is scored as a third host from one deterministic fit per fold and configuration
(``stable_causalpfn.py``); ``versus_causalpfn.csv`` compares every PTONet and CHAUN configuration with CausalPFN
Original on the same held-out customers.

Configuration selection keeps the corrected study's rule: Original is always eligible; an addition qualifies when
its one-sided 95% simultaneous lower bound on gain over Original (studentized max over the 15 additions for that
host and measure) exceeds zero; the highest-scoring eligible configuration wins, ties broken by size then design
order. The primary selection uses the seed ensemble and the joint bootstrap.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads

from chaun_config import CORE
from chaun_metrics import draw_counts

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "outputs/retailhero_corrected_oof"
RUN = ROOT / "outputs/retailhero_stable_oof"
HOSTS = ("PTONet", "CHAUN", "CausalPFN")
# CausalPFN has no training epochs and is fitted once; its ranking fills every seed slot of the ensemble.
SINGLE_SEED = {"CausalPFN": 82718}
REFERENCE = ("CausalPFN", "Original")
SEEDS = (82718, 20261123, 20261124, 20261125, 20261126, 20261127, 20261128, 20261129, 20261130, 20261201)
FOLDS = range(5)
GRID = 100  # Qini cutoffs at 1%, 2%, ..., 100% reach.
MEASURES = ("yield_10", "yield_30", "qini")
REACH_INDEX = {"yield_10": 9, "yield_30": 29}
REPS = 5000
CUSTOMER_SEED = 60240  # Same customer draws as the corrected selection, per fold.
SEED_DRAW_SEED = 60250


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@njit(cache=True)
def curve(order, weights, treatment, outcome, cutoffs, out_yield, out_qini, row, policy, reach_rows):
    """Walk one ranking with integer customer weights and record top-k yields and the Qini area."""
    n_cut = len(cutoffs)
    total = sms = buy_sms = buy_no = position = unused = customer = 0
    full = cutoffs[n_cut - 1]
    uplift = np.empty(n_cut)
    for j in range(n_cut):
        limit = cutoffs[j]
        while total < limit:
            if unused == 0:
                customer = order[position]
                unused = weights[customer]
                position += 1
            step = min(limit - total, unused)
            total += step
            unused -= step
            if treatment[customer]:
                sms += step
                buy_sms += step * outcome[customer]
            else:
                buy_no += step * outcome[customer]
        control = total - sms
        diff = 0.0
        if sms > 0 and control > 0:
            diff = 1000.0 * (buy_sms / sms - buy_no / control)
        uplift[j] = diff * total / full
        for r in range(len(reach_rows)):
            if reach_rows[r] == j:
                out_yield[row, policy, r] = diff
    area = 0.0
    for j in range(n_cut):
        area += uplift[j] - (cutoffs[j] / full) * uplift[n_cut - 1]
    out_qini[row, policy] = area / n_cut


@njit(parallel=True, cache=True)
def ensemble_values(ranks, seed_counts, counts, idrank, treatment, outcome, cutoffs, reach_rows):
    """ranks: (policies, seeds, customers) 0 = best; seed_counts: (draws, seeds); counts: (draws, customers)."""
    draws, policies, n = len(seed_counts), ranks.shape[0], ranks.shape[2]
    out_yield = np.empty((draws, policies, len(reach_rows)))
    out_qini = np.empty((draws, policies))
    for r in prange(draws):
        key = np.empty(n, dtype=np.int64)
        weights = counts[r]
        for p in range(policies):
            for c in range(n):
                total = 0
                for s in range(ranks.shape[1]):
                    total += seed_counts[r, s] * ranks[p, s, c]
                key[c] = total * n + idrank[c]
            order = np.argsort(key)
            curve(order, weights, treatment, outcome, cutoffs, out_yield, out_qini, r, p, reach_rows)
    return out_yield, out_qini


@njit(parallel=True, cache=True)
def fixed_values(orders, counts, treatment, outcome, cutoffs, reach_rows):
    """Customer-only bootstrap: the policies' rankings are fixed, so only the customer weights change."""
    draws, policies = len(counts), len(orders)
    out_yield = np.empty((draws, policies, len(reach_rows)))
    out_qini = np.empty((draws, policies))
    for r in prange(draws):
        for p in range(policies):
            curve(orders[p], counts[r], treatment, outcome, cutoffs, out_yield, out_qini, r, p, reach_rows)
    return out_yield, out_qini


def ensemble_orders(ranks, idrank):
    """The all-seed ensemble ranking of each policy, ties broken by customer ID."""
    n = ranks.shape[2]
    keys = ranks.astype(np.int64).sum(axis=1) * n + idrank[None, :]
    return np.argsort(keys, axis=1, kind="stable").astype(np.int64)


def values_for(name, ranks, seed_counts, weights, idrank, t, y, cutoffs, reach_rows):
    # The kernels index both arrays by draw without bounds checks, so the two must hold the same number of draws.
    if len(seed_counts) != len(weights):
        raise ValueError(f"{len(seed_counts)} seed draws but {len(weights)} customer draws for {name}")
    # The kernels walk rankings until the last cutoff, so every draw must keep the customer total.
    if not (weights.sum(axis=1, dtype=np.int64) == cutoffs[-1]).all():
        raise ValueError("Bootstrap weights must sum to the number of customers in every draw")
    if name == "customer":
        yields, qini = fixed_values(ensemble_orders(ranks, idrank), weights, t, y, cutoffs, reach_rows)
    else:
        yields, qini = ensemble_values(ranks, seed_counts, weights, idrank, t, y, cutoffs, reach_rows)
    return np.concatenate([yields, qini[:, :, None]], axis=2)


def seed_ranks(scores, ids):
    """Rank customers by score, best first, breaking ties by customer ID."""
    order = np.lexsort((ids, -scores))
    rank = np.empty(len(scores), dtype=np.int32)
    rank[order] = np.arange(len(scores), dtype=np.int32)
    return rank


def read_roster(inputs):
    with np.load(inputs / "inputs/roster.npz") as z:
        return z["id"], z["fold"], z["t"].astype(np.int32), z["y"].astype(np.int32)


def fold_ranks(run, inputs, fold, ids, assignments, hosts=HOSTS):
    with np.load(inputs / f"inputs/fold_{fold}/rows.npz") as z:
        hold = z["hold"]
    np.testing.assert_array_equal(np.sort(hold), np.flatnonzero(assignments == fold))
    ranks = np.empty((len(hosts) * len(CORE), len(SEEDS), len(hold)), dtype=np.int32)
    hashes = {}
    for h, host in enumerate(hosts):
        for c, config in enumerate(CORE):
            for s, seed in enumerate(SEEDS):
                if host in SINGLE_SEED:
                    if s:
                        ranks[h * len(CORE) + c, s] = ranks[h * len(CORE) + c, 0]
                        continue
                    seed = SINGLE_SEED[host]
                folder = run / f"folds/{fold}/models/{host.lower()}_{seed}_{config}"
                record = json.loads((folder / "complete.json").read_bytes())
                path = folder / "predictions.npz"
                if digest(path) != record["files"]["predictions.npz"]:
                    raise ValueError(f"Changed predictions in {folder}")
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["id_test"], ids[hold])
                    scores = z["test"]
                if not np.isfinite(scores).all():
                    raise ValueError(f"Non-finite predictions in {folder}")
                ranks[h * len(CORE) + c, s] = seed_ranks(scores, ids[hold])
                hashes[f"{fold}/{folder.name}"] = record["files"]["predictions.npz"]
    return hold, ranks, hashes


def score_folds(run, inputs, reps, hosts=HOSTS):
    ids, assignments, t, y = read_roster(inputs)
    seed_rng = np.random.default_rng(SEED_DRAW_SEED)
    joint_seeds = np.stack([np.bincount(seed_rng.integers(len(SEEDS), size=len(SEEDS)), minlength=len(SEEDS))
                            for _ in range(reps)]).astype(np.int64)
    fixed_seeds = np.ones((reps, len(SEEDS)), dtype=np.int64)
    single = np.eye(len(SEEDS), dtype=np.int64)
    reach_rows = np.array([REACH_INDEX["yield_10"], REACH_INDEX["yield_30"]], dtype=np.int64)
    policies = len(hosts) * len(CORE)
    totals = {k: np.zeros(shape) for k, shape in (
        ("point", (1, policies, 3)), ("seed", (len(SEEDS), policies, 3)),
        ("joint", (reps, policies, 3)), ("customer", (reps, policies, 3)))}
    hashes, fold_rows = {}, []
    for fold in FOLDS:
        hold, ranks, fold_hashes = fold_ranks(run, inputs, fold, ids, assignments, hosts)
        hashes.update(fold_hashes)
        n = len(hold)
        weight = n / len(ids)
        tt, yy = t[hold], y[hold]
        idrank = np.argsort(np.argsort(ids[hold], kind="stable"), kind="stable").astype(np.int64)
        cutoffs = np.array([round(g * n / GRID) for g in range(1, GRID + 1)], dtype=np.int64)
        ones = np.ones((len(SEEDS), n), dtype=np.uint8)
        counts = draw_counts(tt, CUSTOMER_SEED + fold, reps)
        runs = {
            "point": (np.ones((1, len(SEEDS)), dtype=np.int64), ones[:1]),
            "seed": (single, ones[:len(SEEDS)]),
            "joint": (joint_seeds, counts),
            "customer": (fixed_seeds, counts),
        }
        for name, (seed_counts, weights) in runs.items():
            values = values_for(name, ranks, seed_counts, weights, idrank, tt, yy, cutoffs, reach_rows)
            totals[name] += weight * values
            if name in ("point", "seed"):
                for r in range(len(values)):
                    for p in range(policies):
                        fold_rows.append(dict(
                            fold=fold + 1, kind=name, seed=0 if name == "point" else r + 1,
                            host=hosts[p // len(CORE)], configuration=CORE[p % len(CORE)], customers=n,
                            **{m: values[r, p, k] for k, m in enumerate(MEASURES)}))
        print(f"Scored fold {fold + 1}/5", flush=True)
    return totals, hashes, pd.DataFrame(fold_rows)


def selection_tables(point, draws, label, hosts=HOSTS):
    """Gains over Original, pointwise 95% intervals, simultaneous lower bounds and the selected configuration."""
    baseline = CORE.index("Original")
    alternatives = [i for i in range(len(CORE)) if i != baseline]
    rows = []
    for h, host in enumerate(hosts):
        block = slice(h * len(CORE), (h + 1) * len(CORE))
        for k, measure in enumerate(MEASURES):
            values = point[block, k]
            gains = values - values[baseline]
            boot = draws[:, block, k] - draws[:, block, k][:, [baseline]]
            se = boot.std(axis=0, ddof=1)
            varied = [i for i in alternatives if se[i] > 0]
            deviations = (boot[:, varied] - gains[varied]) / se[varied]
            critical = max(0.0, float(np.quantile(deviations.max(axis=1), 0.95)))
            lower = gains - critical * se
            eligible = [baseline, *(i for i in alternatives if lower[i] > 0)]
            winner = min(eligible, key=lambda i: (-values[i], 0 if i == baseline else len(CORE[i]), i))
            for i, configuration in enumerate(CORE):
                low, high = np.quantile(boot[:, i], [0.025, 0.975])
                rows.append(dict(bootstrap=label, host=host, measure=measure, configuration=configuration,
                                 value=values[i], gain=gains[i], gain_se=se[i], pointwise_low=low,
                                 pointwise_high=high, critical=critical, simultaneous_lower=lower[i],
                                 eligible=i in eligible, selected=i == winner))
    return pd.DataFrame(rows)


def cross_host_table(point, draws, label, hosts=HOSTS, reference=REFERENCE):
    """Every configuration of the other hosts against the baseline model's Original, per measure.

    Simultaneous lower bounds adjust over all of those comparisons for the measure.
    """
    if reference[0] not in hosts:
        return pd.DataFrame()
    ref = hosts.index(reference[0]) * len(CORE) + CORE.index(reference[1])
    others = [(h, c) for h in hosts if h != reference[0] for c in CORE]
    index = [hosts.index(h) * len(CORE) + CORE.index(c) for h, c in others]
    rows = []
    for k, measure in enumerate(MEASURES):
        gains = point[index, k] - point[ref, k]
        boot = draws[:, index, k] - draws[:, [ref], k]
        se = boot.std(axis=0, ddof=1)
        critical = max(0.0, float(np.quantile(((boot - gains) / se).max(axis=1), 0.95)))
        for i, (host, configuration) in enumerate(others):
            low, high = np.quantile(boot[:, i], [0.025, 0.975])
            rows.append(dict(bootstrap=label, host=host, configuration=configuration, measure=measure,
                             reference=" ".join(reference), value=point[index[i], k], reference_value=point[ref, k],
                             gain=gains[i], gain_se=se[i], pointwise_low=low, pointwise_high=high,
                             critical=critical, simultaneous_lower=gains[i] - critical * se[i]))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--out", type=Path, help="Defaults to <run>/scoring")
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--hosts", nargs="+", choices=HOSTS, default=list(HOSTS))
    args = parser.parse_args()
    hosts = tuple(args.hosts)
    set_num_threads(args.threads)
    run, inputs = args.run.resolve(), args.inputs.resolve()
    out = (args.out or run / "scoring").resolve()
    out.mkdir(parents=True, exist_ok=True)
    totals, hashes, folds = score_folds(run, inputs, args.reps, hosts)
    point = totals["point"][0]
    tables = pd.concat([selection_tables(point, totals["joint"], "joint", hosts),
                        selection_tables(point, totals["customer"], "customer", hosts)], ignore_index=True)
    versus = pd.concat([cross_host_table(point, totals["joint"], "joint", hosts),
                        cross_host_table(point, totals["customer"], "customer", hosts)], ignore_index=True)
    seeds = []
    for s in range(len(SEEDS)):
        for p in range(point.shape[0]):
            seeds.append(dict(seed=s + 1, host=hosts[p // len(CORE)], configuration=CORE[p % len(CORE)],
                              **{m: totals["seed"][s, p, k] for k, m in enumerate(MEASURES)}))
    seeds = pd.DataFrame(seeds)
    mean_of_seeds = seeds.groupby(["host", "configuration"], sort=False)[list(MEASURES)].mean().reset_index()
    files = {"configuration_scores.csv": tables, "selected.csv": tables[tables.selected],
             "seed_scores.csv": seeds, "mean_of_seeds.csv": mean_of_seeds, "fold_scores.csv": folds}
    if len(versus):
        files["versus_causalpfn.csv"] = versus
    for name, frame in files.items():
        frame.to_csv(out / name, index=False, lineterminator="\n")
    (out / "complete.json").write_text(json.dumps(dict(
        run=str(run), inputs_roster_sha256=digest(inputs / "inputs/roster.npz"), reps=args.reps,
        customer_seed=CUSTOMER_SEED, seed_draw_seed=SEED_DRAW_SEED, grid=GRID, seeds=list(SEEDS), hosts=list(hosts),
        prediction_hashes=hashes, source_sha256=digest(__file__),
        files={name: digest(out / name) for name in files}), indent=2), encoding="utf-8")
    shown = tables[tables.selected][["bootstrap", "host", "measure", "configuration", "value", "gain",
                                     "simultaneous_lower"]]
    print(shown.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
