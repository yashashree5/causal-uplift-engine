"""Evaluate only the prediction archive locked by the five-seed CHAUN runner."""

import chaun_metrics as original
import numpy as np
import run as x5
from chaun import BASE, OUT, REPORT
from chaun_config import ARCHIVED_SEED, BOOTSTRAP_SEED, CONFIGS, PRIMARY_REACH, REACHES, REPS, SEEDS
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
        seeds = (ARCHIVED_SEED,) if name == REFERENCE else SEEDS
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
    print(f"Computing {REPS:,} paired customer bootstrap samples", flush=True)
    counts = original.draw_counts(t, BOOTSTRAP_SEED)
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
        primary.append(
            dict(
                challenger=left,
                reference=right,
                reach=PRIMARY_REACH,
                **contrast(left, right, REACHES.index(PRIMARY_REACH)),
            )
        )
    for row, adjusted in zip(primary, original.holm([r["p_centered"] for r in primary]), strict=True):
        row["p_holm_4"] = adjusted
    grid = []
    for c in CONFIGS:
        seed_rows = [r for r in details if r["policy"] == c and r["reach"] == PRIMARY_REACH]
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
    if (
        len(grid) != len(CONFIGS) * len(REACHES)
        or len(details) != len(rankings) * len(REACHES)
        or not np.isfinite(resampled).all()
    ):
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
    x5.write(
        REPORT / "results.json",
        dict(
            selected=selected,
            seeds=list(SEEDS),
            reaches=list(REACHES),
            primary=primary,
            fits=len(CONFIGS) * len(SEEDS),
            lock_sha256=x5.sha(marker),
            labels_sha256=digest,
            evaluation_customers=len(ids),
            bootstrap_replicates=REPS,
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_sha256=x5.sha(OUT / "bootstrap_results.npz"),
            files={
                p: x5.sha(REPORT / p) for p in ("decision-table.csv", "comparisons.csv", "seed-policies.csv")
            },
        ),
    )
    print(f"Saved evaluation tables for {len(CONFIGS) * len(SEEDS)} CHAUN fits to {REPORT}", flush=True)
