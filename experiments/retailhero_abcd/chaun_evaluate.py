"""Evaluate only the prediction archive locked by the five-seed CHAUN runner."""

import csv

import chaun_metrics as original
import numpy as np
import run as x5
from chaun import BASE, CONFIGS, CPU_SEEDS, OUT, REACHES, REPORT
from numba import config as numba_config
from numba import set_num_threads
from sklift.metrics import qini_auc_score, uplift_auc_score

REFERENCE = "causalpfn_Original"


def evaluate(records):
    marker = OUT / "policies_locked.json"
    locked = x5.read(marker)
    x5.checked(OUT / "design.json", locked["identity"]["design"])
    x5.checked(OUT / "locked_predictions.npz", locked["predictions_sha256"])
    with np.load(OUT / "locked_predictions.npz", allow_pickle=False) as archive:
        ids = archive["row_id"]
        scores = {c: archive[c] for c in [*CONFIGS, REFERENCE]}
    if x5.id_hash(ids) != locked["identity"]["ids"]:
        raise ValueError("Locked evaluation roster changed")
    labels = x5.PREPARED.with_name("test_labels.npz")
    digest = x5.read(labels.with_name("data_manifest.json"))["output_sha256"][labels.name]
    x5.checked(labels, digest)
    with np.load(labels, allow_pickle=False) as archive:
        np.testing.assert_array_equal(ids, archive["client_id"])
        t, y = (archive[k].astype(np.int32) for k in ("t", "y"))
    set_num_threads(min(8, numba_config.NUMBA_NUM_THREADS))
    limits = np.array([round(r * len(ids)) for r in REACHES])
    rankings, details, groups = [], [], {}
    for name, matrix in scores.items():
        seeds = CPU_SEEDS[:1] if name == REFERENCE else CPU_SEEDS
        if matrix.shape != (len(seeds), len(ids)):
            raise ValueError(f"Incomplete predictions for {name}")
        first = len(rankings)
        for seed, score in zip(seeds, matrix, strict=True):
            order = x5.rank_policy(score, ids)
            rankings.append(order.astype(np.int32))
            qini = qini_auc_score(y, score, t)
            auuc = uplift_auc_score(y, score, t)
            for reach, limit in zip(REACHES, limits, strict=True):
                rows = order[:limit]
                sms = t[rows] == 1
                treated, control = sms.sum(), (~sms).sum()
                purchases_sms, purchases_control = y[rows][sms].sum(), y[rows][~sms].sum()
                value = 1000 * (purchases_sms / treated - purchases_control / control)
                details.append(
                    dict(
                        policy=name,
                        seed=seed,
                        reach=reach,
                        selected=limit,
                        sms_count=treated,
                        control_count=control,
                        sms_buyers=purchases_sms,
                        control_buyers=purchases_control,
                        value=value,
                        qini=qini,
                        auuc=auuc,
                    )
                )
        groups[name] = slice(first, len(rankings))
    rankings = np.stack(rankings)
    observed = original.bootstrap_values(np.ones((1, len(ids)), dtype=np.uint8), rankings, t, y, limits)[0]
    np.testing.assert_allclose(observed.ravel(), [r["value"] for r in details], atol=1e-12, rtol=0)
    print("Computing 5,000 paired customer bootstrap samples", flush=True)
    counts = original.draw_counts(t, original.BOOTSTRAP_SEED)
    resampled = original.bootstrap_values(counts, rankings, t, y, limits)
    means = {c: observed[g].mean(0) for c, g in groups.items()}
    bootstrap = {c: resampled[:, g, :].mean(1) for c, g in groups.items()}
    # Identical baseline draws verify treatment strata, ranking, and pairing with ABCD.
    with np.load(BASE / "bootstrap_results.npz", allow_pickle=False) as archived:
        old = archived[REFERENCE]
        np.testing.assert_allclose(bootstrap[REFERENCE][:, : old.shape[1]], old, atol=1e-12, rtol=0)

    def contrast(left, right, j):
        return original.uncertainty(
            means[left][j] - means[right][j], bootstrap[left][:, j] - bootstrap[right][:, j]
        )

    selected = locked["identity"]["validation_order"][0]
    primary = []
    for left, right in [*x5.DESIGN["primary_contrasts_per_host"], (selected, REFERENCE)]:
        primary.append(dict(challenger=left, reference=right, reach=0.10, **contrast(left, right, 0)))
    for row, adjusted in zip(primary, original.holm([r["p_centered"] for r in primary]), strict=True):
        row["p_holm_4"] = adjusted
    grid = []
    for c in CONFIGS:
        seed_rows = [r for r in details if r["policy"] == c and r["reach"] == 0.10]
        for j, reach in enumerate(REACHES):
            grid.append(
                dict(
                    config=c,
                    reach=reach,
                    value=means[c][j],
                    seed_sd=observed[groups[c], j].std(ddof=1),
                    qini=np.mean([r["qini"] for r in seed_rows]),
                    auuc=np.mean([r["auuc"] for r in seed_rows]),
                    validation_mean_at_10=np.mean([r["validation_value"] for r in records[c]]),
                    fit_seconds=sum(r["runtime_seconds"] for r in records[c]),
                    **contrast(c, "Original", j),
                )
            )
    if len(grid) != 72 or len(details) != 364 or not np.isfinite(resampled).all():
        raise ValueError("Incomplete evaluation grid")
    REPORT.mkdir(parents=True, exist_ok=True)
    for filename, rows in [
        ("seed-policies.csv", details),
        ("decision-table.csv", grid),
        ("comparisons.csv", primary),
    ]:
        temp = REPORT / (filename + ".pending")
        original.csv_file(temp, rows)
        temp.replace(REPORT / filename)
    x5.save(OUT / "bootstrap_results.npz", **bootstrap)
    write_report(selected, grid, primary)
    x5.write(
        REPORT / "results.json",
        dict(
            selected=selected,
            seeds=list(CPU_SEEDS),
            reaches=list(REACHES),
            primary=primary,
            fits=90,
            lock_sha256=x5.sha(marker),
            labels_sha256=digest,
            evaluation_customers=len(ids),
            bootstrap_replicates=original.REPS,
            bootstrap_seed=original.BOOTSTRAP_SEED,
            bootstrap_sha256=x5.sha(OUT / "bootstrap_results.npz"),
            files={
                p: x5.sha(REPORT / p)
                for p in ("REPORT.md", "decision-table.csv", "comparisons.csv", "seed-policies.csv")
            },
        ),
    )
    print(f"Evaluated 90 CHAUN fits. Report: {REPORT / 'REPORT.md'}", flush=True)


def write_report(selected, grid, primary):
    by_config = {c: [r for r in grid if r["config"] == c] for c in CONFIGS}
    baseline = next(r for r in primary if r["reference"] == REFERENCE)
    value = by_config[selected][0]["value"]
    with (x5.REPORT / "decision-table.csv").open(newline="", encoding="utf-8") as f:
        archived = list(csv.DictReader(f))
    ptonet = x5.read(BASE / "policies_locked.json")["ptonet_selected"]
    pto_value = next(
        float(r["challenger_value"])
        for r in archived
        if r["host"] == "ptonet" and r["config"] == ptonet and float(r["reach"]) == 0.10
    )
    lines = [
        "# X5 RetailHero CHAUN results at 10% SMS reach",
        "",
        f"Validation selected **{selected}**. Its five-seed mean was **{value:.2f} incremental buyers per "
        f"1,000 SMS** among the top 4,001 of 40,008 evaluation customers. Its paired difference from "
        "original "
        f"CausalPFN was **{baseline['gain']:+.2f}** (95% interval {baseline['low_95']:+.2f} to "
        f"{baseline['high_95']:+.2f}, Holm-adjusted p = {baseline['p_holm_4']:.4f}).",
        "",
        "## Four planned comparisons at 10% reach",
        "",
        "| CHAUN configuration | Reference | Gain per 1,000 SMS | Paired 95% interval | Holm p |",
        "|---|---|---:|---:|---:|",
    ]
    for r in primary:
        ref = "Original CausalPFN" if r["reference"] == REFERENCE else "CHAUN " + r["reference"]
        lines.append(
            f"| {r['challenger']} | {ref} | {r['gain']:+.2f} | "
            f"[{r['low_95']:+.2f}, {r['high_95']:+.2f}] | {r['p_holm_4']:.4f} |"
        )
    lines += [
        "",
        "## Configuration scores",
        "",
        "Each reach uses the same customer ranking within a fit. Values are incremental buyers per "
        "1,000 SMS, averaged over seeds. The SD measures variation between the five fitted policies.",
        "",
        "| Configuration | Validation at 10% | 10% | 20% | 30% | 50% | SD at 10% | Qini | AUUC | Fit min¹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c, rows in by_config.items():
        r = rows[0]
        values = " | ".join(f"{v['value']:.2f}" for v in rows)
        lines.append(
            f"| {c} | {r['validation_mean_at_10']:.2f} | {values} | {r['seed_sd']:.2f} | "
            f"{r['qini']:.5f} | {r['auuc']:.5f} | {r['fit_seconds'] / 60:.1f} |"
        )
    lines += [
        "",
        "¹ Summed elapsed fit times across the five seeds for each configuration, "
        "including checkpoint replay. Concurrent fits overlap in wall time.",
        "",
        "## Comparison with the original ABCD report",
        "",
        "| Policy | Training seeds | Checkpoint or policy selection | Evaluation at 10% |",
        "|---|---:|---|---:|",
        f"| CHAUN {selected} | 5 | Validation at 10% | {value:.2f} |",
        f"| Archived PTONet {ptonet} | 3 | Validation at 30% | {pto_value:.2f} |",
        f"| Archived original CausalPFN | 1 | Fixed seed 82718 | {value - baseline['gain']:.2f} |",
        "",
        "## Methods",
        "",
        "All 90 fits used the original X5 split (140,027 training, 20,004 validation, 40,008 evaluation) "
        "and frozen ABCD inputs. A is the purchase-history encoder, B the TabPFN uplift estimate, "
        "C the Qwen3 8B uplift estimate, and D the four fixed formulas. The two controls use random "
        "formulas or shuffled D features. The local CHAUN implementation uses nominal IPS. The five "
        "seeds were " + ", ".join(map(str, CPU_SEEDS)) + ".",
        "",
        "Checkpoints maximized validation value at 10% with ties going to the earliest epoch. Configuration "
        "selection used mean validation value across seeds and excluded the two controls. Predictions were "
        "locked before scoring. The 20% and 30% reaches are secondary, and 50% is exploratory. "
        "All results use a previously examined evaluation cohort.",
        "",
        "Intervals use 5,000 common treatment-stratified customer bootstrap samples, conditional on the "
        "fitted policies. The four primary contrasts use two-sided centered bootstrap p-values with the "
        "plus-one correction and Holm adjustment. Seed variability is reported separately.",
        "",
        "[Full grid and paired gains](decision-table.csv) · "
        "[Seed scores and arm counts](seed-policies.csv) · "
        "[Primary comparisons](comparisons.csv) · [Original ABCD report](../REPORT.md)",
        "",
        "## Reproducing the run",
        "",
        "Run the command below from the causal-uplift-engine project with the archived X5 inputs. "
        "The runner verifies completed fits on resume and saves new checkpoints under "
        "`outputs/retailhero_chaun/models`. Append `--pilot` for Original at seed 82718.",
        "",
        "```powershell",
        "../hillstrom-causalpfn/.venv-paper/Scripts/python.exe -B -u experiments/retailhero_abcd/chaun.py",
        "```",
        "",
    ]
    temp = REPORT / "REPORT.md.pending"
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(REPORT / "REPORT.md")
