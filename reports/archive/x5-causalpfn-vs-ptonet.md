# X5 RetailHero · PTONet policy selection

> **Earlier study.** This report predates the latest run. PTONet's current results against the CausalPFN baseline are on the [report front page](../README.md) and in its [notebook](../../notebooks/retailhero_ptonet_vs_causalpfn.ipynb).

**PTONet** selected **Original + D** at 10% and **Original** at 30% reach across all 16 configurations, five customer folds and ten equally weighted training seeds.

At 10% reach, PTONet D gained **+7.08** buyers per 1,000 SMS, with an adjusted 95% lower bound of **+0.37**. C had the highest mean gain (+7.78), but its adjusted lower bound of −0.19 fell below the qualification threshold.

| Reach | Selected policy | Highest-yield addition | Original yield | Yield with addition | Gain | Adjusted 95% lower bound on gain |
|---:|---|---|---:|---:|---:|---:|
| 10% | Original + D | C | 73.12 | 80.89 | +7.78 | −0.19 |
| 30% | Original | ABC | 47.48 | 50.43 | +2.95 | −3.22 |

Yield is the randomized SMS group’s purchase rate minus the control group’s purchase rate among targeted customers, expressed per 1,000 SMS. Gain is paired with the same model’s Original on the same seed and customers. An addition qualifies when its one-sided simultaneous 95% lower bound on gain exceeds zero, accounting for all 15 additions with 5,000 paired customer resamples within treatment arm and fold. The highest mean yield among Original and the qualifying additions determines the policy. Selection and yield estimation use the same out-of-fold predictions. [All configuration scores and bounds](../x5-comparison/corrected-oof-ten-seed-scores.csv) · [Individual seed gains](../x5-comparison/corrected-oof-ten-seed-individual.csv)

## Variation across seeds and customer folds

At 10% reach, C gained +7.78 buyers per 1,000 SMS on average. It beat Original in 7 of ten seeds, with individual gains from −4.69 to +17.59. Across customer folds, the ten-seed mean gain ranged from +0.08 to +26.45.

At 30% reach, ABC gained +2.95 buyers per 1,000 SMS on average. It beat Original in 9 of ten seeds, with individual gains from −3.49 to +7.38. Across customer folds, the ten-seed mean gain ranged from −7.44 to +8.71. [Fold and seed scores](../x5-comparison/corrected-oof-ten-seed-fold-scores.csv) · [Ten-seed means and ranges](../x5-comparison/corrected-oof-ten-seed-summary.csv)

## Configurations using the Qwen score

C adds the frozen Qwen3 8B uplift score to Original. ABC also includes basket-history features and the TabPFN uplift score.

| Model | Features added to Original | Reach | Mean gain | Positive seeds | Range across seeds |
|---|---|---:|---:|---:|---:|
| PTONet | C | 10% | +7.78 | 7/10 | −4.69 to +17.59 |
| PTONet | C | 30% | +2.81 | 8/10 | −2.86 to +10.22 |
| PTONet | ABC | 10% | +1.30 | 6/10 | −13.10 to +14.41 |
| PTONet | ABC | 30% | +2.95 | 9/10 | −3.49 to +7.38 |

The full-grid fits use the same 131,835 customers and frozen feature banks. PTONet tuned its checkpoint inside each training fold at 30% reach and used the checkpoint for both policy reaches. [PTONet notebook](../../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) · [Experiment design](../../experiments/retailhero_abcd/README.md#corrected-five-fold-selection-for-ptonet-and-chaun)
