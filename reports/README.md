# X5 RetailHero · Four-model summary

At **10% SMS reach**, CHAUN CD had the highest evaluation yield among the validation-selected policies, **100.03 incremental buyers per 1,000 SMS**. At **30% reach**, CausalPFN D had the highest point estimate, **56.39**. The paired intervals at 30% include zero for all three challengers. [Four-model notebook](../notebooks/retailhero_four_model_summary.ipynb)

## Choosing a configuration at 10% and 30% reach

For each model, rank all 16 configurations on 20,004 validation customers at each reach separately. Then evaluate the chosen policy at that same reach on the common 40,008-customer evaluation cohort. At 10% the policy contacts 4,001 customers, and at 30% it contacts 12,002. Scores are 1,000 times the difference in purchase rates between the randomized SMS and no-SMS arms among the customers each policy selects. Higher is better.

| Policy (validation rule) | 10% choice | 10% validation | 10% evaluation | 30% choice | 30% validation | 30% evaluation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CausalPFN · fixed baseline | Original | 119.87 | 47.01 | Original | 53.42 | 50.61 |
| CausalPFN · best of 16 | Original | 119.87 | 47.01 | D | 80.68 | 56.39 |
| CausalPFN · best augmented | B | 117.08 | 68.71 | D | 80.68 | 56.39 |
| PTONet | BD | 111.47 | 75.12 | A | 73.57 | 52.56 |
| CHAUN | CD | 126.25 | 100.03 | Original | 65.93 | 54.24 |
| KANITE | ABD | 105.48 | 81.74 | ABD | 72.92 | 55.01 |

**CausalPFN Original won the 10% validation comparison.** Among the 15 augmented variants, B ranked first and scored 68.71 on evaluation. At 30%, D won among all 16 and improved on Original’s evaluation score by 5.79. The large 10% validation-to-evaluation drop for Original is documented in the [customer-split audit](x5-causalpfn-vs-ptonet.md#why-the-causalpfn-baseline-changed-rank). [All 128 validation scores](x5-comparison/validation.csv) · [Selected policies and paired intervals](x5-comparison/selected.csv)

## Pairwise comparisons and notebooks

Each difference below is the challenger’s evaluation score minus the score of the CausalPFN configuration selected at the same reach (Original at 10%, D at 30%). Intervals are paired and pointwise.

| Report | Executed notebook | 10% gain vs selected CausalPFN [95% interval] | 30% gain vs selected CausalPFN [95% interval] |
| --- | ---: | ---: | ---: |
| [CausalPFN vs PTONet](x5-causalpfn-vs-ptonet.md) | [Executed notebook](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) | +28.11 [−0.58, +58.08] | −3.83 [−19.60, +11.62] |
| [CausalPFN vs CHAUN](x5-causalpfn-vs-chaun.md) | [Executed notebook](../notebooks/retailhero_chaun_vs_causalpfn.ipynb) | +53.02 [+24.36, +82.95] | −2.16 [−16.19, +12.55] |
| [CausalPFN vs KANITE](x5-causalpfn-vs-kanite.md) | [Executed notebook](../notebooks/retailhero_kanite_vs_causalpfn.ipynb) | +34.73 [+5.72, +66.65] | −1.38 [−17.43, +14.91] |

## How the ABCD methods use purchase history

Every model receives the same six pre-SMS loyalty summaries in **Original**. Each letter adds a feature block. The 16 configurations cover Original and all 15 combinations, up to 28 columns for ABCD.

| Block | Added columns | What the model receives |
|---|---:|---|
| A · History encoder | 16 | A representation of up to 32 chronological shopping baskets. A decoder learns to predict the next basket’s spend decile on training customers. Its final observed basket embedding becomes the feature vector. |
| B · TabPFN uplift | 1 | A doubly robust uplift estimate. Separate frozen TabPFN-3.5 models estimate purchase probability in each SMS arm, then a gradient boosting regressor learns the cross-fitted treatment-effect target. |
| C · Qwen uplift | 1 | A Qwen3 8B LoRA adapter learns from observed purchases. Given the same customer history, it forecasts purchase with and without SMS. Their difference is the feature. |
| D · Fixed formulas | 4 | Four arithmetic features of redemption, express activity and points. Qwen3 8B proposed the expressions once. The same formulas run for every customer. |

For example, KANITE ABD receives the basket embedding, tabular uplift estimate and four formulas alongside its six original inputs. The hosts share the feature construction. Supervised blocks B and C use out-of-fold scores for training customers. [Feature protocol and exact formulas](../experiments/retailhero_abcd/PROTOCOL.md)

## How the selected policies perform as reach widens

Each row keeps its configuration fixed across all four budgets. This lets readers distinguish a change in the customers contacted from a change in the chosen configuration.

| Selected policy | 10% | 20% | 30% | 50% |
| --- | ---: | ---: | ---: | ---: |
| CausalPFN Original | 47.01 | 45.74 | 50.61 | 37.28 |
| CausalPFN B | 68.71 | 59.03 | 45.25 | 39.23 |
| CausalPFN D | 92.83 | 69.61 | 56.39 | 46.33 |
| PTONet BD | 75.12 | 62.48 | 48.82 | 41.70 |
| PTONet A | 96.48 | 70.84 | 52.56 | 43.12 |
| CHAUN CD | 100.03 | 75.23 | 60.72 | 43.38 |
| CHAUN Original | 83.86 | 67.48 | 54.24 | 43.26 |
| KANITE ABD | 81.74 | 65.26 | 55.01 | 44.49 |

[All 16 configurations for all four models, including Qini and AUUC](retailhero_abcd/kanite/grid.csv)

## Shared direct LLM benchmark

Frozen Qwen3 8B ranks each customer once from their pre-SMS history. It answers one question about the expected purchase effect of an SMS, and its probabilities over nine possible answers determine the ranking. The same ranking serves as a standalone benchmark for all four models. Component C uses a trained adapter and two purchase forecasts and can also be evaluated on its own.

| Standalone policy | 10% | 20% | 30% | 50% |
|---|---:|---:|---:|---:|
| Direct Qwen3 8B | 48.72 | 36.39 | 37.61 | 35.34 |
| Component C alone | 50.52 | 37.86 | 34.14 | 36.74 |
| Random targeting | 33.24 | 33.24 | 33.24 | 33.24 |

Direct Qwen’s estimated gain over random targeting was +15.48 at 10% (paired 95% interval −13.88 to +45.28) and +4.37 at 30% (−10.42 to +19.32). [Direct LLM protocol and results](retailhero_abcd/DIRECT_LLM.md) · [Scores at all budgets](retailhero_abcd/direct-llm-scores.csv)

![Paired differences between direct Qwen and six targeting policies at 10% reach](retailhero_abcd/figures/direct_llm_paired_gains_10pct.png)

## Study design and uncertainty

The original studies trained on 140,027 customers. This follow-up reselects configurations from frozen fits using validation scores only. PTONet and KANITE originally chose checkpoints at 30% reach and CHAUN at 10%. CausalPFN uses one archived seed per configuration, PTONet and KANITE use three, and CHAUN uses five. Scores average the seed-specific policy values. The intervals use 5,000 common treatment-stratified customer bootstrap draws and condition on the fitted policies. The evaluation cohort was previously examined, and 50% reach was added in follow-up. Independent campaign data would be needed to establish whether the observed ranking generalizes.

The original planned comparisons used fixed CausalPFN Original. PTONet A gained +1.95 at 30%, CHAUN CD gained +53.02 at 10%, and KANITE ABD gained +4.40 at 30%. Each pairwise report retains the corresponding adjusted inference. [PTONet contrasts](retailhero_abcd/comparisons.csv) · [CHAUN contrasts](retailhero_abcd/chaun/comparisons.csv) · [KANITE contrasts](retailhero_abcd/kanite/primary.csv) · [Reproduce the two-budget selection and paired intervals](../experiments/retailhero_abcd/reach_selection.py)
