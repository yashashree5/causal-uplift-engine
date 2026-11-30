"""Compare locked KANITE rankings with all three archived X5 hosts on identical customers."""

import argparse
import csv
from pathlib import Path

import run as x5

# isort: split
import numpy as np
from chaun_config import BOOTSTRAP_SEED, REACHES, REPS
from chaun_metrics import bootstrap_values, csv_file, draw_counts, holm, uncertainty
from filelock import FileLock
from kanite import CORE, OUT, PRIMARY, REPORT, SEEDS
from numba import config as numba_config
from numba import set_num_threads
from sklift.metrics import qini_auc_score, uplift_auc_score

HOSTS = ("KANITE", "CausalPFN", "PTONet", "CHAUN")


def archived_scores(folder, report, ids, hosts):
    marker = folder / "policies_locked.json"
    x5.checked(marker, report["lock_sha256"])
    path = folder / "locked_predictions.npz"
    x5.checked(path, x5.read(marker)["predictions_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(ids, archive["row_id"])
        return {
            (host, c): archive[c if host == "CHAUN" else f"{host.lower()}_{c}"]
            for host in hosts
            for c in CORE
        }


def check_historical_values(means):
    for path, host_field, metric in [
        (x5.REPORT / "decision-table.csv", "host", "challenger_value"),
        (x5.REPORT / "chaun/decision-table.csv", None, "value"),
    ]:
        checked = set()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                c, reach = row["config"], float(row["reach"])
                if c not in CORE or reach not in REACHES:
                    continue
                host = (
                    {"ptonet": "PTONet", "causalpfn": "CausalPFN"}[row[host_field]] if host_field else "CHAUN"
                )
                np.testing.assert_allclose(
                    means[host, c][REACHES.index(reach)], float(row[metric]), atol=1e-8
                )
                checked.add((host, c, reach))
        expected_hosts = 2 if host_field else 1
        if len(checked) != expected_hosts * len(CORE) * len(REACHES):
            raise ValueError(f"Incomplete historical comparison in {path}")


def publish_csv(name, rows):
    pending = REPORT / (name + ".pending")
    csv_file(pending, rows)
    pending.replace(REPORT / name)


def evaluate(root):
    lock = x5.read(OUT / "lock.json")
    design = x5.read(OUT / "design.json")
    x5.checked(OUT / "design.json", lock["identity"]["design"])
    path = OUT / "locked_predictions.npz"
    x5.checked(path, lock["archive"])
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["id"]
        matrices = {("KANITE", c): archive[c] for c in CORE}
    if x5.id_hash(ids) != design["roster"]["test"]:
        raise ValueError("KANITE evaluation roster has changed")
    abcd, chaun = (x5.read(x5.REPORT / p) for p in ("results.json", "chaun/results.json"))
    matrices.update(archived_scores(root / "retailhero_abcd/full", abcd, ids, ("CausalPFN", "PTONet")))
    matrices.update(archived_scores(root / "retailhero_chaun", chaun, ids, ("CHAUN",)))

    labels = root / "retailhero_removal/test_labels.npz"
    x5.checked(labels, design["labels_sha256"])
    with np.load(labels, allow_pickle=False) as archive:
        np.testing.assert_array_equal(ids, archive["client_id"])
        t, y = (archive[k].astype(np.int32) for k in ("t", "y"))
    limits = np.array([round(r * len(ids)) for r in REACHES])
    host_seeds = {
        "KANITE": SEEDS,
        "PTONet": SEEDS,
        "CHAUN": chaun["seeds"],
        "CausalPFN": x5.DESIGN["host_seeds"]["causalpfn"],
    }
    rankings, groups, metrics, details = [], {}, {}, []
    for key, matrix in matrices.items():
        host, c = key
        seeds = host_seeds[host]
        if matrix.shape != (len(seeds), len(ids)):
            raise ValueError(f"Unexpected seed or customer count for {key}")
        start = len(rankings)
        area = []
        for seed, score in zip(seeds, matrix, strict=True):
            order = x5.rank_policy(score, ids)
            rankings.append(order.astype(np.int32))
            qini, auuc = qini_auc_score(y, score, t), uplift_auc_score(y, score, t)
            area.append((qini, auuc))
            if host == "KANITE":
                folder = OUT / "models" / f"{c}_{seed}"
                x5.checked(folder / "complete.json", lock["identity"]["fits"][folder.name])
                fit = x5.read(folder / "complete.json")
                for reach, limit in zip(REACHES, limits, strict=True):
                    rows = order[:limit]
                    sms = t[rows] == 1
                    details.append(
                        dict(
                            config=c,
                            seed=seed,
                            reach=reach,
                            selected=limit,
                            sms_count=sms.sum(),
                            control_count=(~sms).sum(),
                            sms_buyers=y[rows][sms].sum(),
                            control_buyers=y[rows][~sms].sum(),
                            value=1000 * (y[rows][sms].mean() - y[rows][~sms].mean()),
                            qini=qini,
                            auuc=auuc,
                            validation_30=fit["validation"],
                            best_epoch=fit["epoch"],
                            epochs=len(fit["trace"]),
                            seconds=fit["seconds"],
                        )
                    )
        groups[key] = slice(start, len(rankings))
        metrics[key] = np.mean(area, axis=0)
    rankings = np.stack(rankings)
    set_num_threads(min(12, numba_config.NUMBA_NUM_THREADS))
    observed = bootstrap_values(np.ones((1, len(ids)), dtype=np.uint8), rankings, t, y, limits)[0]
    means = {key: observed[index].mean(0) for key, index in groups.items()}
    check_historical_values(means)
    np.testing.assert_allclose(observed[: len(CORE) * len(SEEDS)].ravel(), [r["value"] for r in details])
    print(
        f"Verified all archived point estimates. Bootstrapping {len(rankings)} paired rankings.", flush=True
    )
    counts = draw_counts(t, BOOTSTRAP_SEED)
    resampled = bootstrap_values(counts, rankings, t, y, limits)
    if not np.isfinite(resampled).all():
        raise ValueError("Nonfinite bootstrap estimates")
    draws = {key: resampled[:, group, :].mean(1) for key, group in groups.items()}
    with np.load(root / "retailhero_abcd/full/bootstrap_results.npz") as anchor:
        np.testing.assert_allclose(draws["CausalPFN", "Original"], anchor["causalpfn_Original"], atol=1e-10)

    def compare(left, right, j):
        return uncertainty(means[left][j] - means[right][j], draws[left][:, j] - draws[right][:, j])

    selected = lock["identity"]["validation_order"][0]
    j = REACHES.index(PRIMARY)
    primary = []
    comparisons = [(("KANITE", a), ("KANITE", b)) for a, b in x5.DESIGN["primary_contrasts_per_host"]]
    for ref in [("CausalPFN", "Original"), ("PTONet", abcd["selection"]), ("CHAUN", chaun["selected"])]:
        comparisons.append((("KANITE", selected), ref))
    for a, b in comparisons:
        primary.append(
            dict(
                model=a[0],
                config=a[1],
                reference=b[0],
                reference_config=b[1],
                reach=PRIMARY,
                **compare(a, b, j),
            )
        )
    for row, adjusted in zip(primary, holm([r["p_centered"] for r in primary]), strict=True):
        row["p_holm_6"] = adjusted
    grid, paired = [], []
    for c in CORE:
        k = ("KANITE", c)
        for j, reach in enumerate(REACHES):
            row = dict(config=c, reach=reach)
            for host in HOSTS:
                key = (host, c)
                row[host] = means[key][j]
                row[f"{host}_qini"], row[f"{host}_auuc"] = metrics[key]
                if host != "KANITE":
                    paired.append(dict(config=c, reach=reach, reference=host, **compare(k, key, j)))
            row["KANITE_seed_sd"] = observed[groups[k], j].std(ddof=1)
            row["KANITE_validation_30"] = lock["identity"]["validation"][c]
            for stat, value in compare(k, ("KANITE", "Original"), j).items():
                row[f"KANITE_vs_Original_{stat}"] = value
            grid.append(row)
    REPORT.mkdir(parents=True, exist_ok=True)
    files = {"grid.csv": grid, "paired-by-config.csv": paired, "primary.csv": primary, "seeds.csv": details}
    for name, rows in files.items():
        publish_csv(name, rows)
    x5.write(
        REPORT / "results.json",
        dict(
            design=design,
            selected=selected,
            fit_count=len(CORE) * len(SEEDS),
            split=abcd["counts"],
            policies_lock_sha256=x5.sha(OUT / "lock.json"),
            evaluator_sha256=x5.sha(Path(__file__)),
            historical_locks={"CausalPFN_PTONet": abcd["lock_sha256"], "CHAUN": chaun["lock_sha256"]},
            bootstrap=dict(seed=BOOTSTRAP_SEED, replicates=REPS),
            primary=primary,
            tables_sha256={name: x5.sha(REPORT / name) for name in files},
        ),
    )
    print(f"Published {len(grid)} four-model rows and {len(paired)} paired contrasts to {REPORT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=x5.ROOT / "outputs")
    args = parser.parse_args()
    with FileLock(OUT / "study.lock", timeout=0):
        evaluate(args.inputs.resolve())
