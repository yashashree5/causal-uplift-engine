"""Check whether the CausalPFN baseline has seed variance that a seed ensemble could average away.

The study fitted CausalPFN once per fold with seed 82718, while PTONet, CHAUN and KANITE are ten-seed ensembles.
CausalPFN has no training run: it stratifies customers with a fixed-seed model and retrieves each query's context
by nearest neighbours, so its seed should matter little. This script measures that. It fits CausalPFN Original
with further study seeds in the five folds and on the confirmation inputs, then compares each fit and their rank
ensemble with the published single fit, out of fold, on test and on all customers.

    python experiments/retailhero_abcd/stable_causalpfn_seeds.py fit --seeds 2
    python experiments/retailhero_abcd/stable_causalpfn_seeds.py score

No test outcome is read by ``fit``. ``score`` is descriptive and was not preregistered.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import stable_causalpfn as causalpfn  # Sets numerical-library thread limits before importing torch.

# isort: split
import numpy as np
import pandas as pd
import run as x5
import stable_hosts as stable
import stable_learners as learners

HOST = "CausalPFN"
CONFIG = "Original"
OUT = x5.ROOT / "outputs/retailhero_stable_causalpfn_seeds"
REPORT = x5.ROOT / "reports/x5-comparison"
PUBLISHED = "stable-causalpfn-seeds.csv"
MEASURES = ("yield_10", "yield_30", "qini")
PUBLISHED_SEED = causalpfn.SEED  # The seed of the study's single fit. ``fit`` changes the module constant.


def folder_of(run, fold, seed):
    models = run / "confirm/models" if fold is None else run / "folds" / str(fold) / "models"
    return models / f"{HOST.lower()}_{seed}_{CONFIG}"


def fit(out, inputs, study_run, count):
    causalpfn.set_sources()
    import hosts

    sources = {Path(p).name: x5.sha(p) for p in hosts.source_files("causalpfn")[:1]}
    sources.update(tree=hosts.CAUSALPFN_TREE_SHA256,
                   **{p.name: x5.sha(p) for p in (Path(__file__), Path(causalpfn.__file__))})
    confirm_inputs = study_run / "confirm/inputs"
    for seed in stable.ALL_SEEDS[1:1 + count]:
        causalpfn.SEED = seed  # ``fit_and_predict`` seeds Python, NumPy and PyTorch with this module constant.
        for fold in (*learners.FOLDS, None):
            data, query, query_ids, paths, stage = learners.stage_inputs(inputs, confirm_inputs, fold, CONFIG)
            identity = dict(**stage, config=CONFIG, settings={**causalpfn.SETTINGS, "seed": seed}, sources=sources,
                            inputs={name: x5.sha(path) for name, path in paths.items()})
            folder = folder_of(out, fold, seed)
            if (folder / "complete.json").exists():
                learners.publish(folder, None, None, None, identity, seed)
                continue
            started = perf_counter()
            score, record = causalpfn.fit_and_predict(data["x"], data["t"], data["y"], query, out / "gpu.lock")
            x5.rank_policy(score, query_ids)
            record["runtime_seconds"] = perf_counter() - started
            learners.publish(folder, query_ids, score, record, identity, seed)
            label = "Confirm" if fold is None else f"Fold {fold}"
            print(f"{label} {HOST} {CONFIG} seed {seed}: {record['runtime_seconds']:.0f}s", flush=True)


def scores_of(run, fold, seed, ids):
    folder = folder_of(run, fold, seed)
    x5.checked(folder / "predictions.npz", x5.read(folder / "complete.json")["files"]["predictions.npz"])
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["id_test"], ids)
        return z["test"].astype(np.float64)


def score(out, inputs, study_run):
    """Each fit alone and the rank ensemble of all fits, with the rank agreement between fits, in every group."""
    import stable_baseline as sb
    import stable_scores as ss
    from scipy.stats import spearmanr

    extra = sorted(int(p.name.split("_")[1]) for p in (out / "confirm/models").glob(f"{HOST.lower()}_*_{CONFIG}"))
    seeds = [PUBLISHED_SEED, *extra]
    k = len(seeds)
    ids, assignments, t, y = ss.read_roster(inputs)
    groups = []
    for fold in ss.FOLDS:
        with np.load(inputs / f"inputs/fold_{fold}/rows.npz") as z:
            hold = z["hold"]
        groups.append((f"fold {fold + 1}", fold, ids[hold], t[hold], y[hold]))
    _, _, test_ids, test_t, test_y = sb.load(study_run / "confirm")
    groups.append(("test", None, test_ids, test_t, test_y))
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)
    values, agreement, sizes = [], [], []
    for name, fold, group_ids, tt, yy in groups:
        fitted = [scores_of(study_run if seed == PUBLISHED_SEED else out, fold, seed, group_ids) for seed in seeds]
        ranks = np.stack([ss.seed_ranks(s, group_ids) for s in fitted])
        # One policy per fit, its ranking in every slot, then the ensemble of all fits.
        policies = np.stack([*(np.stack([r] * k) for r in ranks), ranks]).astype(np.int32)
        n = len(group_ids)
        idrank = np.argsort(np.argsort(group_ids, kind="stable"), kind="stable").astype(np.int64)
        cutoffs = np.array([round(g * n / ss.GRID) for g in range(1, ss.GRID + 1)], dtype=np.int64)
        values.append(ss.values_for("point", policies, np.ones((1, k), np.int64), np.ones((1, n), np.uint8), idrank,
                                    tt, yy, cutoffs, reach_rows)[0])
        sizes.append(n)
        for a in range(k):
            for b in range(a + 1, k):
                agreement.append(dict(group=name, seed_a=seeds[a], seed_b=seeds[b],
                                      spearman=float(spearmanr(fitted[a], fitted[b]).statistic),
                                      top_decile_overlap=float(np.mean(np.isin(np.flatnonzero(ranks[a] < n // 10),
                                                                               np.flatnonzero(ranks[b] < n // 10))))))
    values, sizes = np.stack(values), np.array(sizes, dtype=np.float64)
    stages = {"out of fold": slice(0, 5), "test": slice(5, 6), "pooled": slice(0, 6)}
    labels = [*(f"seed {seed}" for seed in seeds), f"rank ensemble of {k} fits"]
    rows = []
    for stage, part in stages.items():
        combined = np.average(values[part], axis=0, weights=sizes[part])
        for p, label in enumerate(labels):
            row = dict(stage=stage, policy=label, fits=k if p == k else 1, published=p == 0)
            row.update({m: combined[p, i] for i, m in enumerate(MEASURES)})
            row.update({f"{m}_change": combined[p, i] - combined[0, i] for i, m in enumerate(MEASURES)})
            rows.append(row)
    table, agreement = pd.DataFrame(rows), pd.DataFrame(agreement)
    dest = out / "scoring"
    dest.mkdir(exist_ok=True)
    table.to_csv(dest / "seeds.csv", index=False, lineterminator="\n")
    agreement.to_csv(dest / "agreement.csv", index=False, lineterminator="\n")
    record = dict(seeds=seeds, note="Descriptive. Not preregistered.",
                  files={name: x5.sha(dest / name) for name in ("seeds.csv", "agreement.csv")})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(table.round(3).to_string(index=False), flush=True)
    print(agreement.groupby("group", sort=False)[["spearman", "top_decile_overlap"]].mean().round(4), flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score", "publish"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--inputs", type=Path, default=causalpfn.INPUTS)
    parser.add_argument("--study-run", type=Path, default=causalpfn.OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--seeds", type=int, default=2, help="How many further study seeds to fit")
    args = parser.parse_args()
    out, inputs, study_run = args.out.resolve(), args.inputs.resolve(), args.study_run.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "fit":
        fit(out, inputs, study_run, args.seeds)
    elif args.action == "score":
        score(out, inputs, study_run)
    else:
        report = args.report.resolve()
        record = x5.read(out / "scoring/complete.json")
        for name, target in (("seeds.csv", PUBLISHED), ("agreement.csv", "stable-causalpfn-seed-agreement.csv")):
            x5.checked(out / "scoring" / name, record["files"][name])
            (report / target).write_bytes((out / "scoring" / name).read_bytes())
        print(f"Published the CausalPFN seed check to {report}", flush=True)


if __name__ == "__main__":
    main()
