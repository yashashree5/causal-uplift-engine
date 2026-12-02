"""Held-out confirmation of the stable X5 policies on the 40,008 original test customers.

Stages, in order:

``fit``          Refit PTONet and CHAUN (16 configurations x 10 seeds) on the confirmation inputs with the stable
                 checkpoint rule. CausalPFN's 16 confirmation fits come from ``stable_causalpfn.py``. No outcomes
                 of test customers exist in the inputs.
``lock``         Freeze every test prediction of all three hosts under one hash.
``preregister``  Read the out-of-fold selection (Qini, joint customer-and-seed bootstrap) and write the claims, the
                 scoring plan and the prediction lock hash. Written once. Claims, for each host including the
                 CausalPFN baseline: C vs Original (LLM), AC vs A (LLM on top of purchase history) and the
                 out-of-fold selection vs Original; plus the best PTONet and CHAUN policies vs CausalPFN Original.
``score``        Verify the preregistration and the lock, then (and only then) read test treatment and outcome.
                 Claims get one-sided bootstrap p-values with a Holm adjustment within each family (Qini primary,
                 30% yield secondary); everything else is descriptive.

Caveat recorded in the output: an earlier study in this repository evaluated these configurations on the same
test customers, so the cohort is not pristine. It is still independent of every fit and selection made here.
"""

import argparse
import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import run as x5  # Set numerical-library thread limits before importing torch.

# isort: split
import numpy as np
import pandas as pd
import stable_hosts as stable
from chaun_config import CORE
from filelock import FileLock

OUT = x5.ROOT / "outputs/retailhero_stable_oof"
CONFIRM = OUT / "confirm"
PREPARED_SOURCE = x5.ROOT.parent / "causal-uplift-engine/outputs/retailhero_removal/prepared.npz"
PARTS = {"train": "train", "validation": "tune", "test": "hold"}
REPS = 5000
CUSTOMER_SEED = 60270
SEED_DRAW_SEED = 60271
HOSTS = ("PTONet", "CHAUN", "CausalPFN")
REFERENCE = ("CausalPFN", "Original")
CAUSALPFN_SEED = 82718
PRIMARY_MEASURE = "qini"
CAVEAT = ("An earlier study in this repository evaluated these configurations on the same 40,008 test "
          "customers, so this cohort is not pristine. No fit, checkpoint or selection in the stable study used it.")


def load_confirm(inputs, config):
    with np.load(inputs / "split.npz", allow_pickle=False) as z:
        data = {"train": dict(id=z["train_id"], t=z["train_t"], y=z["train_y"]),
                "validation": dict(id=z["tune_id"], t=z["tune_t"], y=z["tune_y"]),
                "test": dict(id=z["test_id"])}
    blocks = {p: [] for p in PARTS}
    paths = {name: inputs / f"{name}.npz" for name in ["Original", *x5.selected_components(config)]}
    for name, path in paths.items():
        with np.load(path, allow_pickle=False) as z:
            for part, key in PARTS.items():
                block = z[key]
                if block.shape[0] != len(data[part]["id"]) or not np.isfinite(block).all():
                    raise ValueError(f"Invalid {name} block for {part}")
                blocks[part].append(block)
    bank = {p: np.column_stack(m).astype(np.float32) for p, m in blocks.items()}
    return data, bank, paths


def fit_job(job):
    confirm, host, config, rule = job
    inputs = confirm / "inputs"
    data, bank, paths = load_confirm(inputs, config)
    identity = dict(stage="confirm", host=host, config=config, rule=rule,
                    inputs={name: x5.sha(path) for name, path in {"split": inputs / "split.npz", **paths}.items()},
                    sources={p.name: x5.sha(p) for p in stable.source_files(host)})
    for seed in stable.ALL_SEEDS:
        folder = confirm / "models" / f"{host.lower()}_{seed}_{config}"
        with FileLock(str(folder) + ".lock"):
            if (folder / "complete.json").exists():
                stable.write_fit(folder, None, None, None, data, identity, seed)
                continue
            scores, state, record = stable.train_host(host, seed, bank, data, rule)
            stable.write_fit(folder, scores, state, record, data, identity, seed)
        print(f"Confirm {host} {config} seed {seed}: epoch {record['best_epoch']}/{record['epochs_run']}, "
              f"{record['runtime_seconds']:.1f}s", flush=True)


def fit(confirm, workers, phase, rule):
    stable.set_ptonet_source()
    configs = [c for c in CORE if phase == "all" or ("C" in c) == (phase == "c")]
    jobs = [(confirm, host, config, rule) for host in ("CHAUN", "PTONet") for config in configs]
    with ProcessPoolExecutor(max_workers=workers, initializer=stable.init_worker) as pool:
        active = {pool.submit(fit_job, job) for job in jobs}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()


def host_seeds(host):
    return (CAUSALPFN_SEED,) if host == "CausalPFN" else stable.ALL_SEEDS


def lock(confirm):
    """Freeze every test prediction of all three hosts in one archive before any test outcome is read."""
    with np.load(confirm / "inputs/split.npz", allow_pickle=False) as z:
        test_id = z["test_id"]
    matrices, manifests = {}, {}
    for host in HOSTS:
        for config in CORE:
            rows = []
            for seed in host_seeds(host):
                folder = confirm / "models" / f"{host.lower()}_{seed}_{config}"
                record = x5.read(folder / "complete.json")
                x5.checked(folder / "predictions.npz", record["files"]["predictions.npz"])
                with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["id_test"], test_id)
                    rows.append(z["test"])
                manifests[folder.name] = x5.sha(folder / "complete.json")
            matrices[f"{host}|{config}"] = np.stack(rows)
    archive = confirm / "locked_test_predictions.npz"
    marker = confirm / "locked_test_predictions.json"
    if marker.exists():
        x5.checked(archive, x5.read(marker)["sha256"])
        if x5.read(marker)["manifests"] != manifests:
            raise ValueError("Confirmation fits differ from the locked predictions")
        return
    x5.save(archive, test_id=test_id, **matrices)
    x5.write(marker, dict(sha256=x5.sha(archive), manifests=manifests,
                          seeds={h: list(host_seeds(h)) for h in HOSTS}))
    print(f"Locked {len(matrices)} host-configuration test predictions", flush=True)


def contrasts(scoring):
    """The preregistered claims, built from the out-of-fold (training-pool) selection only."""
    chosen = scoring[(scoring.bootstrap == "joint") & scoring.selected & (scoring.measure == PRIMARY_MEASURE)]
    selected = dict(zip(chosen.host, chosen.configuration, strict=True))
    claims = []
    for host in HOSTS:
        claims.append(dict(claim="LLM score added", host=host, configuration="C",
                           reference_host=host, reference="Original"))
        claims.append(dict(claim="LLM score added on top of purchase history", host=host, configuration="AC",
                           reference_host=host, reference="A"))
        if selected[host] != "Original":
            claims.append(dict(claim="Best augmentation chosen out of fold", host=host,
                               configuration=selected[host], reference_host=host, reference="Original"))
    for host in ("PTONet", "CHAUN"):
        claims.append(dict(claim="Best out-of-fold policy against the CausalPFN baseline", host=host,
                           configuration=selected[host], reference_host=REFERENCE[0], reference=REFERENCE[1]))
    unique, seen = [], set()
    for claim in claims:
        key = (claim["host"], claim["configuration"], claim["reference_host"], claim["reference"])
        if key not in seen:
            seen.add(key)
            unique.append(claim)
    return unique, selected


def preregister(confirm, oof_scoring):
    marker = confirm / "locked_test_predictions.json"
    lock_record = x5.read(marker)
    x5.checked(confirm / "locked_test_predictions.npz", lock_record["sha256"])
    scores_path = oof_scoring / "configuration_scores.csv"
    claims, selected = contrasts(pd.read_csv(scores_path))
    plan = dict(
        created_before_test_outcomes=True,
        locked_predictions_sha256=lock_record["sha256"],
        oof_scores_sha256=x5.sha(scores_path),
        oof_complete_sha256=x5.sha(oof_scoring / "complete.json"),
        baseline="CausalPFN with the six Original pre-SMS fields",
        policy=("PTONet and CHAUN: seed ensemble that averages each customer's rank across ten seeds and ranks "
                "once. CausalPFN: one deterministic fit. Ties are broken by customer ID."),
        measures=dict(qini="Incremental buyers per 1,000 customers above random targeting, averaged over "
                           "reaches 1%-100% (primary)",
                      yield_30="Incremental buyers per 1,000 SMS among the top 30% of test customers (secondary)",
                      yield_10="Incremental buyers per 1,000 SMS among the top 10% of test customers "
                               "(exploratory)"),
        out_of_fold_selection=dict(measure=PRIMARY_MEASURE, bootstrap="joint", selected=selected),
        claims=claims,
        families={"primary": PRIMARY_MEASURE, "secondary": "yield_30"},
        rule=("Each claim tests gain over its reference on the same test customers, one-sided, with joint "
              "customer-and-seed bootstrap p-values (5,000 paired draws) and a Holm adjustment across the claims "
              "within each family at alpha 0.05. yield_10 and every other configuration are descriptive."),
        bootstrap=dict(reps=REPS, customer_seed=CUSTOMER_SEED, seed_draw_seed=SEED_DRAW_SEED,
                       customers="resampled within treatment arm",
                       seeds="ten seeds resampled with replacement; CausalPFN is unaffected"),
        caveat=CAVEAT,
    )
    path = confirm / "preregistration.json"
    if path.exists():
        if x5.read(path) != plan:
            raise ValueError("A different preregistration already exists")
    else:
        x5.write(path, plan)
    print(json.dumps(dict(selected=selected, claims=claims), indent=2), flush=True)


def one_sided(gain, boot):
    """Shifted-bootstrap p-value for gain > 0 and the one-sided 95% lower bound."""
    centered = boot - gain
    p = (1 + np.count_nonzero(centered >= gain)) / (len(boot) + 1)
    return float(p), float(gain - np.quantile(centered, 0.95))


def score(confirm, reps, threads):
    from numba import set_num_threads

    import stable_scores as ss
    from chaun_metrics import holm

    set_num_threads(threads)
    plan_path = confirm / "preregistration.json"
    plan = x5.read(plan_path)
    archive = confirm / "locked_test_predictions.npz"
    x5.checked(archive, plan["locked_predictions_sha256"])
    k = len(stable.ALL_SEEDS)
    keys = [f"{h}|{c}" for h in HOSTS for c in CORE]
    with np.load(archive, allow_pickle=False) as z:
        ids = z["test_id"]
        ranks = []
        for key in keys:
            rows = [ss.seed_ranks(row, ids) for row in z[key]]
            ranks.append(np.stack(rows * (k // len(rows))))  # CausalPFN's single fit fills every seed slot.
        ranks = np.stack(ranks).astype(np.int32)
    # Test outcomes are read here for the first time in the stable study. prepared.npz stores -1 for every test
    # outcome (labels removed for modelling); the evaluation labels live in test_labels.npz, as in chaun_evaluate.py.
    labels = PREPARED_SOURCE.with_name("test_labels.npz")
    x5.checked(labels, x5.read(labels.with_name("data_manifest.json"))["output_sha256"][labels.name])
    with np.load(PREPARED_SOURCE, allow_pickle=False) as data, np.load(labels, allow_pickle=False) as archive:
        np.testing.assert_array_equal(data["client_id"][data["test_index"]], ids)
        np.testing.assert_array_equal(archive["client_id"], ids)
        np.testing.assert_array_equal(archive["t"], data["t"][data["test_index"]])
        t, y = (archive[key].astype(np.int32) for key in ("t", "y"))
    if not (np.isin(t, [0, 1]).all() and np.isin(y, [0, 1]).all()):
        raise ValueError("Test treatment and outcome must be binary")
    n = len(ids)
    idrank = np.argsort(np.argsort(ids, kind="stable"), kind="stable").astype(np.int64)
    cutoffs = np.array([round(g * n / ss.GRID) for g in range(1, ss.GRID + 1)], dtype=np.int64)
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)
    rng = np.random.default_rng(SEED_DRAW_SEED)
    joint_seeds = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(reps)]).astype(np.int64)
    counts = ss.draw_counts(t, CUSTOMER_SEED, reps)
    runs = {"point": (np.ones((1, k), np.int64), np.ones((1, n), np.uint8)),
            "seed": (np.eye(k, dtype=np.int64), np.ones((k, n), np.uint8)),
            "joint": (joint_seeds, counts), "customer": (np.ones((reps, k), np.int64), counts)}
    values = {name: ss.values_for(name, ranks, sc, w, idrank, t, y, cutoffs, reach_rows)
              for name, (sc, w) in runs.items()}
    point = values["point"][0]

    def compare(host, config, ref_host, ref_config, m):
        p, base = keys.index(f"{host}|{config}"), keys.index(f"{ref_host}|{ref_config}")
        gain = point[p, m] - point[base, m]
        row = dict(host=host, configuration=config, reference_host=ref_host, reference=ref_config,
                   measure=ss.MEASURES[m], value=point[p, m], reference_value=point[base, m], gain=gain,
                   seeds_better=int((values["seed"][:, p, m] > values["seed"][:, base, m]).sum()))
        for label in ("joint", "customer"):
            boot = values[label][:, p, m] - values[label][:, base, m]
            pv, lower = (np.nan, 0.0) if p == base else one_sided(gain, boot)
            row.update({f"{label}_p": pv, f"{label}_lower95": lower,
                        f"{label}_low": np.quantile(boot, 0.025), f"{label}_high": np.quantile(boot, 0.975)})
        return row

    measures = range(len(ss.MEASURES))
    table = pd.DataFrame([compare(h, c, h, "Original", m) for h in HOSTS for c in CORE for m in measures]
                         + [compare(h, c, *REFERENCE, m) for h in ("PTONet", "CHAUN") for c in CORE
                            for m in measures])
    results = []
    for family, measure in plan["families"].items():
        m = ss.MEASURES.index(measure)
        picked = [dict(claim=c["claim"], **compare(c["host"], c["configuration"], c["reference_host"],
                                                    c["reference"], m)) for c in plan["claims"]]
        adjusted = holm([r["joint_p"] for r in picked]) if picked else []
        for r, a in zip(picked, adjusted, strict=True):
            results.append(dict(family=family, **r, holm_p=a, confirmed=bool(a < 0.05)))
    results = pd.DataFrame(results)
    dest = confirm / "results"
    dest.mkdir(exist_ok=True)
    table.to_csv(dest / "test_scores.csv", index=False, lineterminator="\n")
    results.to_csv(dest / "claims.csv", index=False, lineterminator="\n")
    x5.write(dest / "complete.json", dict(preregistration_sha256=x5.sha(plan_path), reps=reps, caveat=CAVEAT,
                                          files={f: x5.sha(dest / f) for f in ("test_scores.csv", "claims.csv")}))
    print(results[["family", "claim", "host", "configuration", "reference_host", "reference", "gain",
                   "joint_lower95", "holm_p", "confirmed"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "lock", "preregister", "score"))
    parser.add_argument("--confirm", type=Path, default=CONFIRM)
    parser.add_argument("--oof-scoring", type=Path, default=OUT / "scoring")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--phase", choices=("all", "no-c", "c"), default="all")
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--published-rule", action="store_true",
                        help="For the fit stage: average CHAUN's tune loss over chunks, as the published study did. "
                             "New fits should use the default, the whole tune split.")
    args = parser.parse_args()
    confirm = args.confirm.resolve()
    if args.stage == "fit":
        with FileLock(str(confirm / f"fit-{args.phase}.lock"), timeout=0):
            fit(confirm, args.workers, args.phase, stable.PUBLISHED_RULE if args.published_rule else stable.RULE)
    elif args.stage == "lock":
        lock(confirm)
    elif args.stage == "preregister":
        preregister(confirm, args.oof_scoring.resolve())
    else:
        if args.reps != REPS:
            raise ValueError("The preregistered confirmation uses 5,000 bootstrap draws")
        score(confirm, args.reps, args.threads)


if __name__ == "__main__":
    main()
