# SMS targeting with PTONet and CHAUN: the earlier ten-seed study

> **Superseded.** This page reports the earlier ten-seed study, which chose each checkpoint by tuning yield at one reach. The latest run replaced that rule, and its held-out test did not confirm the selections below. Current results are on the [report front page](../README.md).

Across ten seeds, PTONet selected **Original + D** at 10% and **Original** at 30% reach. CHAUN selected **Original** at both 10% and 30% reach. Every configuration was evaluated on all ten seeds and all five held-out customer folds. [Executed summary of this study](../../notebooks/archive/retailhero_earlier_studies_summary.ipynb) · [Latest run](../../notebooks/retailhero_model_summary.ipynb)

## Policy selection at 10% and 30% reach

| Model | Reach | Selected policy | Original yield | Selected yield | Highest-yield addition | Gain of that addition | Adjusted lower bound |
|---|---:|---|---:|---:|---|---:|---:|
| PTONet | 10% | Original + D | 73.12 | 80.20 | C | +7.78 | −0.19 |
| PTONet | 30% | Original | 47.48 | 47.48 | ABC | +2.95 | −3.22 |
| CHAUN | 10% | Original | 77.20 | 77.20 | A | +5.92 | −4.96 |
| CHAUN | 30% | Original | 48.89 | 48.89 | AC | +2.32 | −3.65 |

At 10% reach, PTONet D gained **+7.08** buyers per 1,000 SMS, with an adjusted 95% lower bound of **+0.37**. C had the highest mean gain (+7.78), but its adjusted lower bound of −0.19 fell below the qualification threshold.

Yield is the randomized SMS group’s purchase rate minus the control group’s purchase rate among targeted customers, expressed per 1,000 SMS. Gain is paired with the same model’s Original on the same seed and customers. An addition qualifies when its one-sided simultaneous 95% lower bound on gain exceeds zero, accounting for all 15 additions with 5,000 paired customer resamples within treatment arm and fold. The highest mean yield among Original and the qualifying additions determines the policy. Selection and yield estimation use the same out-of-fold predictions. [All configuration scores and bounds](../x5-comparison/corrected-oof-ten-seed-scores.csv) · [Individual seed gains](../x5-comparison/corrected-oof-ten-seed-individual.csv)

![Ten-seed gains and adjusted lower bounds for all 16 configurations by model and reach.](../x5-comparison/figures/corrected-oof-selection.png)

## Gains for the Qwen score alone and with other features

| Model | Features added to Original | Reach | Mean gain | Positive seeds | Range across seeds |
|---|---|---:|---:|---:|---:|
| PTONet | C | 10% | +7.78 | 7/10 | −4.69 to +17.59 |
| PTONet | C | 30% | +2.81 | 8/10 | −2.86 to +10.22 |
| PTONet | ABC | 10% | +1.30 | 6/10 | −13.10 to +14.41 |
| PTONet | ABC | 30% | +2.95 | 9/10 | −3.49 to +7.38 |
| CHAUN | AC | 10% | +3.08 | 7/10 | −11.48 to +17.34 |
| CHAUN | AC | 30% | +2.32 | 8/10 | −6.34 to +5.81 |

Positive seeds count how often a feature combination improved on the same seed’s Original at that reach. [Fold and seed scores](../x5-comparison/corrected-oof-ten-seed-fold-scores.csv) · [Ten-seed means and ranges](../x5-comparison/corrected-oof-ten-seed-summary.csv)

## Study design

Of 140,027 training customers, 8,192 were reserved to train a single Qwen3 8B adapter. The other 131,835 customers formed five outer folds. Each model used ten training seeds for each of 16 configurations in every fold, giving 800 fits per model. PTONet tuned checkpoints at 30% reach and CHAUN at 10% inside each training fold. The same checkpoint supplied rankings at both reaches.

Original uses six pre-SMS fields. **A** adds 16 basket-history features, **B** a cross-fitted TabPFN uplift estimate, **C** the frozen Qwen adapter’s SMS-minus-no-SMS purchase score, and **D** four fixed loyalty formulas. Customers are ranked within their held-out fold. Fold yields are weighted by customer count and each seed contributes one tenth of its configuration’s mean.

A separate adapter-size check scored four Qwen3 8B adapters on the same 8,192 validation customers. The three 2,048-customer adapters selected 57–59% of the same customers as the 8,192-customer adapter at 10% reach and 64–66% at 30%. All six paired 95% intervals for the yield differences included zero. The host models use the 8,192-customer adapter. [Adapter-size results](../x5-comparison/qwen-adapter-size-audit.json) · [Experiment design](../../experiments/retailhero_abcd/README.md)

## Training seed labels

| Notebook label | Run seed |
|---|---:|
| Seed 1 | 82718 |
| Seed 2 | 20261123 |
| Seed 3 | 20261124 |
| Seed 4 | 20261125 |
| Seed 5 | 20261126 |
| Seed 6 | 20261127 |
| Seed 7 | 20261128 |
| Seed 8 | 20261129 |
| Seed 9 | 20261130 |
| Seed 10 | 20261201 |

At 10% reach, PTONet Seed 1’s Original yielded 69.4 buyers per 1,000 SMS compared with 73.5 across the other nine seeds. At 30% its Original yielded 53.4 compared with 46.8. With that stronger baseline, 3 of 15 additions improved Seed 1’s yield at 30% reach. [10% seed gains](../x5-comparison/figures/corrected-oof-seed-gains-10pct.png) · [30% seed gains](../x5-comparison/figures/corrected-oof-seed-gains-30pct.png)

The model reports show the leading addition at each reach and how its gains vary by seed and customer fold. The KANITE and CausalPFN benchmark compares those models on a separate 40,008-customer evaluation cohort. [PTONet results](x5-causalpfn-vs-ptonet.md) · [CHAUN results](x5-causalpfn-vs-chaun.md) · [KANITE and CausalPFN benchmark](x5-causalpfn-vs-kanite.md)
