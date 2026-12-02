"""Post hoc pooled comparison with CausalPFN Original on every customer of the stable X5 study.

The out-of-fold stage scores 131,835 customers in five folds and the test stage scores 40,008 more. No customer is
scored by a model that was fitted or tuned on that customer, so the six groups can be pooled: each measure is computed
inside every group and the groups are averaged by customer count, which is how the out-of-fold stage already combines
its folds. Pooling roughly quadruples the customers behind each comparison.

This comparison was chosen after both stages had been scored. The out-of-fold customers were used to select each
model's policy, and an earlier study had already evaluated these configurations on the test customers. Read it as a
check on the size of the gain, not as a confirmation.

The bootstrap resamples customers within each group and treatment arm, independently between groups, and resamples
the ten training seeds once per draw for all six groups. The script first reproduces the published out-of-fold
contrasts and the published test contrasts and stops if any value differs.

    python experiments/retailhero_abcd/stable_pooled.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import stable_baseline as sb
import stable_scores as ss
from chaun_config import CORE
from numba import set_num_threads

REPS = 5000
KINDS = ("joint", "customer")
POLICIES = [(host, config) for host in ss.HOSTS for config in CORE]


def out_of_fold(run, inputs):
    """The out-of-fold value cubes, checked against the published contrasts with CausalPFN Original."""
    totals, _, _ = ss.score_folds(run, inputs, REPS)
    published = pd.read_csv(run / "scoring/versus_causalpfn.csv")
    base = POLICIES.index(sb.REFERENCE)
    for row in published.itertuples():
        p, k = POLICIES.index((row.host, row.configuration)), ss.MEASURES.index(row.measure)
        boot = totals[row.bootstrap][:, p, k] - totals[row.bootstrap][:, base, k]
        ours = [totals["point"][0, p, k] - totals["point"][0, base, k], *np.quantile(boot, [0.025, 0.975])]
        np.testing.assert_allclose(ours, [row.gain, row.pointwise_low, row.pointwise_high], rtol=0, atol=1e-9,
                                   err_msg=f"Out of fold {row.host} {row.configuration} {row.measure}")
    return totals, len(published)


def test_stage(confirm):
    """The test value cubes with the out-of-fold seed draws, checked against the published test contrasts."""
    keys, ranks, ids, t, y = sb.load(confirm)
    if keys[:len(POLICIES)] != POLICIES:
        raise ValueError("Unexpected policy order in the locked test predictions")
    ranks = ranks[:len(POLICIES)]
    n, k = len(ids), ranks.shape[1]
    idrank = np.argsort(np.argsort(ids, kind="stable"), kind="stable").astype(np.int64)
    cutoffs = np.array([round(g * n / ss.GRID) for g in range(1, ss.GRID + 1)], dtype=np.int64)
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)
    rng = np.random.default_rng(ss.SEED_DRAW_SEED)  # The seed draws of the out-of-fold stage, shared by every group.
    shared = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(REPS)]).astype(np.int64)
    counts = ss.draw_counts(t, sb.CUSTOMER_SEED, REPS)
    runs = {"point": (np.ones((1, k), np.int64), np.ones((1, n), np.uint8)),
            "seed": (np.eye(k, dtype=np.int64), np.ones((k, n), np.uint8)),
            "joint": (shared, counts), "customer": (np.ones((REPS, k), np.int64), counts)}
    values = {name: ss.values_for(name, ranks, sc, w, idrank, t, y, cutoffs, reach_rows)
              for name, (sc, w) in runs.items()}
    published = pd.read_csv(confirm / "results/test_scores.csv")
    published = published[published.reference_host.eq(sb.REFERENCE[0]) & published.reference.eq(sb.REFERENCE[1])]
    base = POLICIES.index(sb.REFERENCE)
    for row in published.itertuples():
        p, m = POLICIES.index((row.host, row.configuration)), ss.MEASURES.index(row.measure)
        boot = values["customer"][:, p, m] - values["customer"][:, base, m]
        ours = [values["point"][0, p, m], values["point"][0, p, m] - values["point"][0, base, m],
                *np.quantile(boot, [0.025, 0.975])]
        np.testing.assert_allclose(ours, [row.value, row.gain, row.customer_low, row.customer_high], rtol=0,
                                   atol=1e-9, err_msg=f"Test {row.host} {row.configuration} {row.measure}")
    return values, n, len(published)


def pooled_table(oof, test, weights):
    """Every policy against CausalPFN Original on all customers, with each stage's own gain beside it."""
    base = POLICIES.index(sb.REFERENCE)
    pooled = {name: weights[0] * oof[name] + weights[1] * test[name] for name in oof}
    rows = []
    for p, (host, config) in enumerate(POLICIES):
        if p == base:
            continue
        for k, measure in enumerate(ss.MEASURES):
            def gain(block, name="point", p=p, k=k):
                return block[name][:, p, k] - block[name][:, base, k]

            point = float(gain(pooled)[0])
            row = dict(host=host, configuration=config, measure=measure, value=pooled["point"][0, p, k],
                       baseline_value=pooled["point"][0, base, k], gain=point,
                       seeds_better=int((gain(pooled, "seed") > 0).sum()),
                       out_of_fold_gain=float(gain(oof)[0]), test_gain=float(gain(test)[0]))
            for kind in KINDS:
                boot = gain(pooled, kind)
                p_value, lower = sb.one_sided(point, boot)
                row.update({f"{kind}_p": p_value, f"{kind}_lower95": lower,
                            f"{kind}_low": np.quantile(boot, 0.025), f"{kind}_high": np.quantile(boot, 0.975),
                            f"{kind}_share_ahead": float((boot > 0).mean())})
            # Do the two stages disagree by more than resampling explains? Their customers are independent.
            between = gain(test, "customer") - gain(oof, "customer")
            row.update(stage_difference=row["test_gain"] - row["out_of_fold_gain"],
                       stage_difference_low=np.quantile(between, 0.025),
                       stage_difference_high=np.quantile(between, 0.975))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ss.RUN)
    parser.add_argument("--inputs", type=Path, default=ss.INPUTS)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    set_num_threads(args.threads)
    run, inputs = args.run.resolve(), args.inputs.resolve()
    oof, checked_oof = out_of_fold(run, inputs)
    print(f"Reproduced {checked_oof} published out-of-fold contrasts", flush=True)
    test, test_customers, checked_test = test_stage(run / "confirm")
    print(f"Reproduced {checked_test} published test contrasts", flush=True)
    oof_customers = len(ss.read_roster(inputs)[0])
    total = oof_customers + test_customers
    table = pooled_table(oof, test, (oof_customers / total, test_customers / total))
    dest = run / "pooled"
    dest.mkdir(exist_ok=True)
    table.to_csv(dest / "versus_causalpfn.csv", index=False, lineterminator="\n")
    record = dict(out_of_fold_customers=oof_customers, test_customers=test_customers, customers=total, reps=REPS,
                  oof_scores_sha256=sb.sha(run / "scoring/versus_causalpfn.csv"),
                  test_scores_sha256=sb.sha(run / "confirm/results/test_scores.csv"),
                  reproduced_out_of_fold=checked_oof, reproduced_test=checked_test,
                  note="Post hoc. Chosen after both stages were scored. Not preregistered.",
                  files={"versus_causalpfn.csv": sb.sha(dest / "versus_causalpfn.csv")})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    shown = table[table.configuration.eq("Original")]
    print(shown[["host", "measure", "gain", "joint_low", "joint_high", "joint_p", "out_of_fold_gain",
                 "test_gain"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
