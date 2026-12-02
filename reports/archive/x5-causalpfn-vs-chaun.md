# X5 RetailHero · CHAUN policy selection

> **Earlier study.** This report predates the latest run. CHAUN's current results against the CausalPFN baseline are on the [report front page](../README.md) and in its [notebook](../../notebooks/retailhero_chaun_vs_causalpfn.ipynb).

**CHAUN** selected **Original** at both 10% and 30% reach across all 16 configurations, five customer folds and ten equally weighted training seeds.

| Reach | Selected policy | Highest-yield addition | Original yield | Yield with addition | Gain | Adjusted 95% lower bound on gain |
|---:|---|---|---:|---:|---:|---:|
| 10% | Original | A | 77.20 | 83.12 | +5.92 | −4.96 |
| 30% | Original | AC | 48.89 | 51.21 | +2.32 | −3.65 |

Yield is the randomized SMS group’s purchase rate minus the control group’s purchase rate among targeted customers, expressed per 1,000 SMS. Gain is paired with the same model’s Original on the same seed and customers. An addition qualifies when its one-sided simultaneous 95% lower bound on gain exceeds zero, accounting for all 15 additions with 5,000 paired customer resamples within treatment arm and fold. The highest mean yield among Original and the qualifying additions determines the policy. Selection and yield estimation use the same out-of-fold predictions. [All configuration scores and bounds](../x5-comparison/corrected-oof-ten-seed-scores.csv) · [Individual seed gains](../x5-comparison/corrected-oof-ten-seed-individual.csv)

## Variation across seeds and customer folds

At 10% reach, A gained +5.92 buyers per 1,000 SMS on average. It beat Original in 6 of ten seeds, with individual gains from −4.08 to +22.86. Across customer folds, the ten-seed mean gain ranged from −10.91 to +14.55.

At 30% reach, AC gained +2.32 buyers per 1,000 SMS on average. It beat Original in 8 of ten seeds, with individual gains from −6.34 to +5.81. Across customer folds, the ten-seed mean gain ranged from −5.95 to +6.85. [Fold and seed scores](../x5-comparison/corrected-oof-ten-seed-fold-scores.csv) · [Ten-seed means and ranges](../x5-comparison/corrected-oof-ten-seed-summary.csv)

## Configurations using the Qwen score

AC adds both basket-history features and the frozen Qwen3 8B uplift score to Original.

| Model | Features added to Original | Reach | Mean gain | Positive seeds | Range across seeds |
|---|---|---:|---:|---:|---:|
| CHAUN | AC | 10% | +3.08 | 7/10 | −11.48 to +17.34 |
| CHAUN | AC | 30% | +2.32 | 8/10 | −6.34 to +5.81 |

## Why the 10% tuning yield is high

CHAUN scored each epoch on the same inner customers and kept the epoch with the highest 10% yield. At 10% reach the estimate used 1,582 targeted customers per fold, roughly 790 per randomized arm. An epoch can win because its observed lift happened to be high in that sample. At 30% reach, 4,746 targeted customers contribute to an estimate that plays no role in early stopping.

The checkpoint audit replayed the first ten epochs of all 50 Original fits. Both columns below are buyers per 1,000 SMS at 10% reach.

| Checkpoint rule | Inner tuning yield | Outer held-out yield |
|---|---:|---:|
| Mean across epochs 1–10 | 74.21 | 78.96 |
| Best inner 10% yield among those ten | 98.46 | 77.81 |
| Published early stopping (20.0 epochs tried on average) | 104.64 | 77.20 |

Choosing the best of the first ten epochs changed mean tuning yield by **+24.24** and held-out yield by **−1.15**. Across all 16 configurations, the mean inner-minus-outer gap was 24.4 at 10% reach and 2.0 at 30%. [Checkpoint replay](../x5-comparison/chaun-original-ten-seed-checkpoint-audit.csv) · [All tuning and holdout yields](../x5-comparison/corrected-oof-ten-seed-reach-diagnostics.csv)

The full-grid fits use the same 131,835 customers and frozen feature banks. CHAUN tuned its checkpoint inside each training fold at 10% reach and used the checkpoint for both policy reaches. [CHAUN notebook](../../notebooks/retailhero_chaun_vs_causalpfn.ipynb) · [Experiment design](../../experiments/retailhero_abcd/README.md#corrected-five-fold-selection-for-ptonet-and-chaun)
