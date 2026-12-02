"""How much does the training seed change TabPFN's ranking, and does that depend on the sample size?

TabPFN is fitted once in every fold, like CausalPFN, while PTONet, CHAUN, KANITE and the classical learners are
ten-seed ensembles. This check fits three seeds of TabPFN Original in the first fold at two sample sizes and
compares the three rankings and their rank ensemble on that fold's 26,367 held-out customers. The seed sets the
customers each purchase model sees when the sample is smaller than the training set, the three inner folds and
the boosted regressor.

    python experiments/retailhero_abcd/stable_learners.py TabPFN --context 8192 --pilot 3 --out <run>/context_8192
    python experiments/retailhero_abcd/stable_learners.py TabPFN --context 1000000 --pilot 3 \
        --out <run>/context_1000000
    python experiments/retailhero_abcd/stable_tabpfn_seed_check.py

A context larger than the training set uses every training customer. One fold cannot rank the sample sizes, so
the table is only read for the agreement between seeds. Descriptive and not preregistered.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import stable_scores as ss
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/retailhero_stable_tabpfn_seed_check"
REPORT = ROOT / "reports/x5-comparison"
FOLD = 0
MEASURES = ("yield_10", "yield_30", "qini")
PUBLISHED = {"seeds.csv": "stable-tabpfn-seed-check.csv", "agreement.csv": "stable-tabpfn-seed-agreement.csv"}


def sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--inputs", type=Path, default=ss.INPUTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    run, inputs, report = args.run.resolve(), args.inputs.resolve(), args.report.resolve()
    ids, _, t, y = ss.read_roster(inputs)
    with np.load(inputs / f"inputs/fold_{FOLD}/rows.npz") as z:
        hold = z["hold"]
    hold_ids, tt, yy = ids[hold], t[hold], y[hold]
    n = len(hold)
    idrank = np.argsort(np.argsort(hold_ids, kind="stable"), kind="stable").astype(np.int64)
    cutoffs = np.array([round(g * n / ss.GRID) for g in range(1, ss.GRID + 1)], dtype=np.int64)
    reach_rows = np.array([ss.REACH_INDEX["yield_10"], ss.REACH_INDEX["yield_30"]], dtype=np.int64)

    def value(ranks):
        """The three measures of the rank ensemble of the given single-fit rankings."""
        k = len(ranks)
        out = ss.values_for("point", np.stack(ranks)[None].astype(np.int32), np.ones((1, k), np.int64),
                            np.ones((1, n), np.uint8), idrank, tt, yy, cutoffs, reach_rows)[0, 0]
        return dict(zip(MEASURES, map(float, out), strict=True))

    values, agreement, sources = [], [], {}
    for folder in sorted(run.glob("context_*"), key=lambda p: int(p.name.split("_")[1])):
        design = json.loads((folder / "design-tabpfn.json").read_bytes())
        context = design["settings"]["context"]
        scores = {}
        for fit in sorted((folder / f"folds/{FOLD}/models").glob("tabpfn_*_Original")):
            record = json.loads((fit / "complete.json").read_bytes())
            if sha(fit / "predictions.npz") != record["files"]["predictions.npz"]:
                raise ValueError(f"Changed predictions in {fit}")
            with np.load(fit / "predictions.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["id_test"], hold_ids)
                scores[record["seed"]] = z["test"].astype(np.float64)
            sources[f"{folder.name}/{fit.name}"] = record["files"]["predictions.npz"]
            training_rows = record["training_rows"]
        ranks = {seed: ss.seed_ranks(score, hold_ids) for seed, score in scores.items()}
        sample = "all training customers" if context >= training_rows else f"{context:,} customers"
        for seed, rank in ranks.items():
            values.append(dict(sample=sample, context=context, policy=f"seed {seed}", fits=1, **value([rank])))
        values.append(dict(sample=sample, context=context, policy="rank ensemble", fits=len(ranks),
                           **value(list(ranks.values()))))
        seeds = list(ranks)
        for i, a in enumerate(seeds):
            for b in seeds[i + 1:]:
                top = np.mean(np.isin(np.flatnonzero(ranks[a] < n // 10), np.flatnonzero(ranks[b] < n // 10)))
                agreement.append(dict(sample=sample, context=context, seed_a=a, seed_b=b,
                                      spearman=float(spearmanr(scores[a], scores[b]).statistic),
                                      top_decile_overlap=float(top)))
    if not values:
        raise FileNotFoundError(f"No context_* folders with fits in {run}")
    dest = run / "scoring"
    dest.mkdir(exist_ok=True)
    tables = {"seeds.csv": pd.DataFrame(values), "agreement.csv": pd.DataFrame(agreement)}
    for name, table in tables.items():
        table.to_csv(dest / name, index=False, lineterminator="\n")
        (report / PUBLISHED[name]).write_bytes((dest / name).read_bytes())
    record = dict(fold=FOLD, customers=n, configuration="Original", predictions=sources,
                  note="Descriptive. One fold; read for the agreement between seeds only.",
                  files={name: sha(dest / name) for name in tables},
                  published={PUBLISHED[name]: sha(report / PUBLISHED[name]) for name in tables})
    (dest / "complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(tables["seeds.csv"].round(3).to_string(index=False), flush=True)
    print(tables["agreement.csv"].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
