# Evaluation harness

Every X5 model (M0 now, M1–M4 next semester) is scored by this package and nothing else. Models only write a predictions table; the harness turns it into metrics, so every row of the results table is computed the same way.

## Predictions table

One row per labelled client, pooled over the five test folds: each client's prediction comes from the model trained without that client's fold.

| Column | Type | Meaning |
|---|---|---|
| `client_id` | string | X5 client |
| `fold` | int | Test fold (0–4) from `gold/labels` |
| `treatment_flg` | 0/1 | SMS sent |
| `target` | 0/1 | Purchased |
| `uplift` | float | Predicted effect of the SMS on purchase; higher means send first |

The harness rejects a table with missing columns, nulls, repeated clients, labels other than 0/1, non-finite uplift, or only one treatment arm.

## Metrics

All metrics are computed on the pooled table, as in the CausalPFN paper.

| Metric | Definition |
|---|---|
| `qini` | CausalPFN's `get_qini_curve(normalize=True)` score, the number in paper Table 7 before dividing by the best method |
| `qini_auc` | scikit-uplift `qini_auc_score` |
| `auuc` | scikit-uplift `uplift_auc_score` |
| `ate` | Treated minus control purchase rate: what random targeting gains |
| `uplift_at_<p>` | Treated minus control purchase rate among the top p% by predicted uplift |
| `buyers_per_1000_sms_at_<p>` | Incremental buyers per 1,000 SMS when the top p% get the SMS (`1000 × uplift_at_<p>`) |
| `gain_over_random_at_<p>` | The same minus 1,000 randomly targeted SMS (`1000 × (uplift_at_<p> − ate)`) |

Reaches default to 10%, 20% and 30% ([configs/x5/eval.yaml](../configs/x5/eval.yaml)). The scikit-uplift metrics are ported to NumPy in [metrics.py](metrics.py) so CI does not need scikit-learn; the tests compare them with scikit-uplift 0.5.1 whenever it is installed, including tied scores.

Intervals come from a percentile bootstrap over clients, resampled within each treatment arm (1,000 resamples, seed 82718, 95%). A paired comparison scores both models on the same resampled clients, so its interval is for the difference between them.

## Usage

```python
from eval.harness import evaluate, bootstrap_intervals, paired_bootstrap, save_run

evaluate(predictions)                          # point estimates
bootstrap_intervals(predictions)               # estimate, low, high per metric
paired_bootstrap(predictions_a, predictions_b) # A minus B with paired intervals
save_run(predictions, "m0_causalpfn", run_id, config)  # results/<model>/<run_id>/
```

`save_run` writes `predictions.parquet`, `metrics.csv`, `metrics_by_fold.csv` and `config.json` (the model's settings plus the evaluation settings), and refuses to overwrite an existing run.

From the command line (reads `.parquet` or `.csv`):

```console
python -m eval.harness results/m0_causalpfn/<run_id>/predictions.parquet
python -m eval.harness model_a.parquet model_b.parquet   # paired comparison, A minus B
```

At 200,000 clients, 1,000 resamples take about 4 minutes for one model and 6 minutes for a paired comparison on a laptop; pass `--resamples 100` for a quick look.
