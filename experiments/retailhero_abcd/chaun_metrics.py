"""Shared customer bootstrap and paired comparisons from the archived X5 evaluation."""

import csv

import numpy as np
from chaun_config import REPS
from numba import njit, prange


def csv_file(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for r in records for key in r)))
        writer.writeheader()
        writer.writerows(records)


@njit(parallel=True)
def bootstrap_values(counts, rankings, treatment, outcome, limits):
    result = np.empty((len(counts), len(rankings), len(limits)), dtype=np.float64)
    for replicate in prange(len(counts)):
        weights = counts[replicate]
        for policy in range(len(rankings)):
            total = sms = buy_sms = buy_no_sms = position = 0
            unused = 0
            customer = 0
            for j, limit in enumerate(limits):
                while total < limit:
                    if unused == 0:
                        customer = rankings[policy, position]
                        unused = weights[customer]
                        position += 1
                    step = min(limit - total, unused)
                    total += step
                    unused -= step
                    if treatment[customer]:
                        sms += step
                        buy_sms += step * outcome[customer]
                    else:
                        buy_no_sms += step * outcome[customer]
                result[replicate, policy, j] = 1000 * (buy_sms / sms - buy_no_sms / (total - sms))
    return result


def draw_counts(t, seed, reps=REPS):
    """Customer resamples within each arm. Draws come in sequence, so fewer draws are a prefix of more."""
    rng = np.random.default_rng(seed)
    arms = [np.flatnonzero(t == arm) for arm in (0, 1)]
    counts = np.zeros((reps, len(t)), dtype=np.uint8)
    for replicate in range(reps):
        for ids in arms:
            weights = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
            assert weights.max() < 256
            counts[replicate, ids] = weights
    return counts


def uncertainty(delta, bootstrap):
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    p = (1 + np.count_nonzero(np.abs(bootstrap - delta) >= abs(delta))) / (len(bootstrap) + 1)
    return dict(gain=float(delta), low_95=float(low), high_95=float(high), p_centered=float(p))


def holm(p_values):
    p = np.asarray(p_values)
    order = p.argsort(kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()
