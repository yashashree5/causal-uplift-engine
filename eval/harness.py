"""Shared evaluation harness: the only code in the project that turns predictions into metrics.

Every model (M0 now, M1-M4 next semester) writes one predictions table with a row per labelled
client and the columns in PREDICTION_COLUMNS. `uplift` is the model's estimated effect of the SMS
on purchase probability; clients with higher uplift are sent the SMS first. Each client's row comes
from the fold in which that client was held out, so the table pools all five test folds.

Metrics (all on the pooled table):
  qini                        CausalPFN's get_qini_curve(normalize=True) score, as in the paper
  qini_auc, auuc              scikit-uplift's qini_auc_score and uplift_auc_score
  ate                         treated minus control purchase rate (what random targeting achieves)
  uplift_at_<p>               treated minus control purchase rate among the top p% by uplift
  buyers_per_1000_sms_at_<p>  incremental buyers per 1,000 SMS when the top p% get the SMS
  gain_over_random_at_<p>     the same, minus what 1,000 randomly targeted SMS would gain

Command line:
  python -m eval.harness predictions.parquet                  metrics with bootstrap intervals
  python -m eval.harness model_a.parquet model_b.parquet      paired comparison, A minus B
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval.metrics import as_binary_arrays, qini_auc_score, uplift_at_k, uplift_auc_score
from eval.qini import get_qini_curve

PREDICTION_COLUMNS = ("client_id", "fold", "treatment_flg", "target", "uplift")
DEFAULT_REACHES = (0.1, 0.2, 0.3)
DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 82718
DEFAULT_CONFIDENCE = 0.95

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "x5" / "eval.yaml"


def _percent(reach: float) -> int:
    if not 0 < reach < 1:
        raise ValueError(f"Reach must be a share in (0, 1), got {reach}")
    return round(reach * 100)


def validate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Check a predictions table against the contract; return it typed and sorted by client_id."""
    missing = [c for c in PREDICTION_COLUMNS if c not in predictions.columns]
    if missing:
        raise ValueError(f"Predictions table is missing columns: {missing}")
    frame = predictions.loc[:, list(PREDICTION_COLUMNS)].copy()
    nulls = frame.columns[frame.isna().any()].tolist()
    if nulls:
        raise ValueError(f"Predictions table has null values in: {nulls}")
    frame["client_id"] = frame["client_id"].astype(str)
    duplicates = int(frame["client_id"].duplicated().sum())
    if duplicates:
        raise ValueError(f"{duplicates} client_id values appear more than once; write one row per client")
    for column in ("treatment_flg", "target"):
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 and 1")
    uplift = pd.to_numeric(frame["uplift"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(uplift).all():
        raise ValueError("uplift must be finite numbers")
    if frame["treatment_flg"].nunique() < 2:
        raise ValueError("Predictions table needs both treated and control clients")
    frame = frame.astype({"fold": "int64", "treatment_flg": "int64", "target": "int64"})
    frame["uplift"] = uplift
    return frame.sort_values("client_id", kind="mergesort").reset_index(drop=True)


def _arrays(frame: pd.DataFrame, column: str = "uplift"):
    return as_binary_arrays(frame["target"], frame[column], frame["treatment_flg"])


def _score(y: np.ndarray, uplift: np.ndarray, t: np.ndarray, reaches: Sequence[float]) -> dict[str, float]:
    treated = t == 1
    ate = float(y[treated].mean() - y[~treated].mean())
    scores = {
        "qini": float(get_qini_curve(t, y, uplift, normalize=True)[1]),
        "qini_auc": qini_auc_score(y, uplift, t),
        "auuc": uplift_auc_score(y, uplift, t),
        "ate": ate,
    }
    for reach in reaches:
        p = _percent(reach)
        lift = uplift_at_k(y, uplift, t, reach)
        scores[f"uplift_at_{p}"] = lift
        scores[f"buyers_per_1000_sms_at_{p}"] = 1000 * lift
        scores[f"gain_over_random_at_{p}"] = 1000 * (lift - ate)
    return scores


def evaluate(predictions: pd.DataFrame, reaches: Sequence[float] = DEFAULT_REACHES) -> dict[str, float]:
    """Point estimates of every metric on the pooled predictions table."""
    frame = validate_predictions(predictions)
    return _score(*_arrays(frame), reaches)


def evaluate_by_fold(predictions: pd.DataFrame, reaches: Sequence[float] = DEFAULT_REACHES) -> pd.DataFrame:
    """One row of metrics per test fold, to show how much the score moves between folds."""
    frame = validate_predictions(predictions)
    rows = [
        {"fold": fold, "n_clients": len(part), **_score(*_arrays(part), reaches)}
        for fold, part in frame.groupby("fold", sort=True)
    ]
    return pd.DataFrame(rows)


def _resampler(t: np.ndarray, seed: int):
    """Draw clients with replacement within each treatment arm, so arm sizes stay fixed."""
    rng = np.random.default_rng(seed)
    arms = [np.flatnonzero(t == arm) for arm in (0, 1)]

    def draw() -> np.ndarray:
        return np.concatenate([rng.choice(arm, size=arm.size, replace=True) for arm in arms])

    return draw


def _interval(draws: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1 - confidence) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return float(low), float(high)


def bootstrap_intervals(
    predictions: pd.DataFrame,
    reaches: Sequence[float] = DEFAULT_REACHES,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> pd.DataFrame:
    """Every metric with a percentile bootstrap interval over clients (stratified by arm)."""
    frame = validate_predictions(predictions)
    y, uplift, t = _arrays(frame)
    estimate = _score(y, uplift, t, reaches)
    draw = _resampler(t, seed)
    samples = []
    for _ in range(n_resamples):
        i = draw()
        samples.append(_score(y[i], uplift[i], t[i], reaches))
    draws = pd.DataFrame(samples)
    rows = []
    for metric, value in estimate.items():
        low, high = _interval(draws[metric].to_numpy(), confidence)
        rows.append({"metric": metric, "estimate": value, "low": low, "high": high})
    return pd.DataFrame(rows)


def paired_bootstrap(
    predictions_a: pd.DataFrame,
    predictions_b: pd.DataFrame,
    reaches: Sequence[float] = DEFAULT_REACHES,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> pd.DataFrame:
    """Difference A minus B for every metric, with a paired bootstrap interval.

    Both tables must cover the same clients with the same treatment, target and fold. Each draw
    resamples clients once and scores both models on that same draw, so the interval reflects
    the difference between the models rather than the noise in each one.
    """
    a, b = validate_predictions(predictions_a), validate_predictions(predictions_b)
    if len(a) != len(b) or not a["client_id"].equals(b["client_id"]):
        raise ValueError("The two predictions tables must cover exactly the same clients")
    for column in ("treatment_flg", "target", "fold"):
        if not a[column].equals(b[column]):
            raise ValueError(f"The two predictions tables disagree on {column} for the same clients")
    y, uplift_a, t = _arrays(a)
    uplift_b = b["uplift"].to_numpy(dtype=np.float64)
    point_a, point_b = _score(y, uplift_a, t, reaches), _score(y, uplift_b, t, reaches)
    draw = _resampler(t, seed)
    samples = []
    for _ in range(n_resamples):
        i = draw()
        score_a, score_b = _score(y[i], uplift_a[i], t[i], reaches), _score(y[i], uplift_b[i], t[i], reaches)
        samples.append({metric: score_a[metric] - score_b[metric] for metric in score_a})
    draws = pd.DataFrame(samples)
    rows = []
    for metric in point_a:
        if metric == "ate":  # identical for both models: it does not depend on the ranking
            continue
        low, high = _interval(draws[metric].to_numpy(), confidence)
        rows.append({"metric": metric, "a": point_a[metric], "b": point_b[metric],
                     "difference": point_a[metric] - point_b[metric], "low": low, "high": high})
    return pd.DataFrame(rows)


def save_run(
    predictions: pd.DataFrame,
    model: str,
    run_id: str,
    config: dict,
    results_root: str | Path = ROOT / "results",
    reaches: Sequence[float] = DEFAULT_REACHES,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> Path:
    """Write predictions, metrics and the run's config to <results_root>/<model>/<run_id>/.

    Keeping the config next to the numbers lets every figure in the report trace back to a run.
    An existing run directory is never overwritten; choose a new run_id instead.
    """
    frame = validate_predictions(predictions)
    run_dir = Path(results_root) / model / run_id
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; use a new run_id")
    metrics = bootstrap_intervals(frame, reaches, n_resamples, seed, confidence)
    by_fold = evaluate_by_fold(frame, reaches)
    run_dir.mkdir(parents=True)
    frame.to_parquet(run_dir / "predictions.parquet", index=False)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    by_fold.to_csv(run_dir / "metrics_by_fold.csv", index=False)
    evaluation = {"reaches": list(reaches), "n_resamples": n_resamples, "seed": seed,
                  "confidence": confidence, "n_clients": len(frame), "n_folds": int(frame["fold"].nunique())}
    record = {"model": model, "run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
              "evaluation": evaluation, "model_config": config}
    (run_dir / "config.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return run_dir


def read_predictions(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={"client_id": str})
    raise ValueError(f"Expected a .parquet or .csv predictions file, got {path}")


def load_settings(path: str | Path = DEFAULT_CONFIG) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    bootstrap = config.get("bootstrap", {})
    return {
        "reaches": tuple(config.get("reaches", DEFAULT_REACHES)),
        "n_resamples": int(bootstrap.get("n_resamples", DEFAULT_RESAMPLES)),
        "seed": int(bootstrap.get("seed", DEFAULT_SEED)),
        "confidence": float(bootstrap.get("confidence", DEFAULT_CONFIDENCE)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("predictions", nargs="+", help="one predictions file, or two to compare (A minus B)")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="evaluation settings (YAML)")
    parser.add_argument("--resamples", type=int, help="override the number of bootstrap resamples")
    args = parser.parse_args(argv)
    if len(args.predictions) > 2:
        parser.error("pass one predictions file, or two to compare")
    settings = load_settings(args.config)
    if args.resamples is not None:
        settings["n_resamples"] = args.resamples
    tables = [read_predictions(p) for p in args.predictions]
    if len(tables) == 1:
        result = bootstrap_intervals(tables[0], **settings)
    else:
        result = paired_bootstrap(tables[0], tables[1], **settings)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(result.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
