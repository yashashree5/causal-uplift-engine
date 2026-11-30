"""Qini AUC, AUUC and uplift@k, ported from scikit-uplift 0.5.1 (sklift/metrics/metrics.py, MIT).

Ported instead of imported so CI does not need scikit-learn. The logic follows the reference
step for step, including how tied scores are grouped, so the numbers match the library.
tests/test_eval_harness.py checks every function against scikit-uplift when it is installed.
"""

from __future__ import annotations

import numpy as np


def as_binary_arrays(y, uplift, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return float64 copies of target, uplift and treatment after checking shapes and labels."""
    y, uplift, t = (np.asarray(a, dtype=np.float64).reshape(-1) for a in (y, uplift, t))
    if not len(y) == len(uplift) == len(t):
        raise ValueError(f"Inconsistent lengths: target {len(y)}, uplift {len(uplift)}, treatment {len(t)}")
    for name, values in (("target", y), ("treatment", t)):
        if not np.isin(values, (0.0, 1.0)).all():
            raise ValueError(f"{name} must contain only 0 and 1")
    return y, uplift, t


def _trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    """Area under a piecewise-linear curve, as sklearn.metrics.auc computes it."""
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def _cumulative_counts(y, uplift, t):
    """Counts at each distinct score, clients ranked by uplift (highest first, ties grouped)."""
    order = np.argsort(uplift, kind="mergesort")[::-1]
    y, uplift, t = y[order], uplift[order], t[order]
    thresholds = np.r_[np.flatnonzero(np.diff(uplift)), uplift.size - 1]
    n_all = thresholds + 1
    n_treated = np.cumsum(t, dtype=np.float64)[thresholds]
    n_control = n_all - n_treated
    buyers_treated = np.cumsum(y * t, dtype=np.float64)[thresholds]
    buyers_control = np.cumsum(y * (1 - t), dtype=np.float64)[thresholds]
    return n_all, n_treated, n_control, buyers_treated, buyers_control


def _from_origin(x: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.size == 0 or values[0] != 0 or x[0] != 0:
        return np.r_[0, x], np.r_[0.0, values]
    return x, values


def qini_curve(y, uplift, t) -> tuple[np.ndarray, np.ndarray]:
    """Points (clients targeted, incremental buyers) of the Qini curve."""
    n_all, n_treated, n_control, buyers_treated, buyers_control = _cumulative_counts(y, uplift, t)
    ratio = np.divide(n_treated, n_control, out=np.zeros_like(n_treated), where=n_control != 0)
    return _from_origin(n_all, buyers_treated - buyers_control * ratio)


def uplift_curve(y, uplift, t) -> tuple[np.ndarray, np.ndarray]:
    """Points (clients targeted, uplift x clients targeted) of the uplift curve."""
    n_all, n_treated, n_control, buyers_treated, buyers_control = _cumulative_counts(y, uplift, t)
    rate_treated = np.divide(buyers_treated, n_treated, out=np.zeros_like(n_treated), where=n_treated != 0)
    rate_control = np.divide(buyers_control, n_control, out=np.zeros_like(n_control), where=n_control != 0)
    return _from_origin(n_all, (rate_treated - rate_control) * n_all)


def _normalized_area(actual, perfect) -> float:
    """Area between the curve and the random-targeting diagonal, divided by the perfect curve's."""
    (x_actual, y_actual), (x_perfect, y_perfect) = actual, perfect
    baseline = _trapezoid(np.array([0.0, x_perfect[-1]]), np.array([0.0, y_perfect[-1]]))
    return (_trapezoid(x_actual, y_actual) - baseline) / (_trapezoid(x_perfect, y_perfect) - baseline)


def qini_auc_score(y, uplift, t) -> float:
    """sklift.metrics.qini_auc_score with its default negative_effect=True."""
    y, uplift, t = as_binary_arrays(y, uplift, t)
    perfect = qini_curve(y, y * t - y * (1 - t), t)
    return _normalized_area(qini_curve(y, uplift, t), perfect)


def uplift_auc_score(y, uplift, t) -> float:
    """sklift.metrics.uplift_auc_score (AUUC)."""
    y, uplift, t = as_binary_arrays(y, uplift, t)
    control_buyers = np.sum((y == 1) & (t == 0))
    treated_non_buyers = np.sum((y == 0) & (t == 1))
    summand = y if control_buyers > treated_non_buyers else t
    perfect = uplift_curve(y, 2 * (y == t) + summand, t)
    return _normalized_area(uplift_curve(y, uplift, t), perfect)


def uplift_at_k(y, uplift, t, k: float) -> float:
    """sklift.metrics.uplift_at_k with strategy="overall" and k a share in (0, 1).

    Purchase rate of treated minus control clients among the top int(n * k) clients by uplift.
    Unlike sklift, which returns NaN, this raises if that group lacks one of the two arms.
    """
    y, uplift, t = as_binary_arrays(y, uplift, t)
    if not 0 < k < 1:
        raise ValueError(f"k must be a share in (0, 1), got {k}")
    top = np.argsort(uplift, kind="mergesort")[::-1][: int(len(y) * k)]
    y_top, t_top = y[top], t[top]
    if t_top.all() or not t_top.any():
        raise ValueError(f"The top {k:.0%} of clients contains only one treatment arm")
    return float(y_top[t_top == 1].mean() - y_top[t_top == 0].mean())
