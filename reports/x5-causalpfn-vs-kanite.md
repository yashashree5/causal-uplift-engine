# X5 RetailHero · CausalPFN vs KANITE

## Five-seed comparison

Both models completed 80 fits across the same 16 configurations and five seeds. Validation selected each configuration at the indicated reach. Evaluation yields are incremental buyers per 1,000 SMS on the common 40,008-customer cohort.

| Reach | Augmented CausalPFN | CausalPFN yield | KANITE choice | KANITE yield | Paired gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | B | 69.48 | BC | 76.36 | +6.88 [−23.75, +35.73] |
| 30% | D | 56.05 | AB | 47.33 | −8.73 [−24.49, +6.44] |

Across 80 fits per model, CausalPFN took 5 h 38 m 35 s on GPU and KANITE took 1 m 03 s on GPU. About 63% of CausalPFN’s runtime went to scoring customers against the training context. KANITE timed its GPU fits after preparing the spline inputs once per configuration. Its 10% policy, BC, uses the shared Qwen uplift feature. Its 30% policy, AB, uses the history encoder and TabPFN. Feature construction and the standalone Qwen benchmark are timed separately. [Shared Qwen costs](README.md#shared-qwen-costs) · [Seeds, hardware and timing scope](README.md#fit-coverage-hardware-and-time) · [Five-seed scores and intervals](x5-comparison/five-seed-selected.csv) · [Executed notebook](../notebooks/retailhero_kanite_vs_causalpfn.ipynb)

## Original study results

Validation chose KANITE ABD at both reaches. On evaluation it scored 13.03 above CausalPFN B at 10% and 1.38 below CausalPFN D at 30%. Both paired intervals include zero. [Executed notebook](../notebooks/retailhero_kanite_vs_causalpfn.ipynb) · [Four-model summary](README.md)

## Configuration selection at 10% and 30% reach

At each reach, validation yield selects CausalPFN’s best augmented variant from 15 configurations and KANITE’s policy from all 16. We then score those frozen policies on the same 40,008 evaluation customers. Values are incremental buyers per 1,000 SMS.

| Reach | CausalPFN best augmented | CausalPFN validation → evaluation | KANITE choice | KANITE validation → evaluation | KANITE gain [paired 95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | B | 117.08 → 68.71 | ABD | 105.48 → 81.74 | +13.03 [−19.43, +42.99] |
| 30% | D | 80.68 → 56.39 | ABD | 72.92 → 55.01 | −1.38 [−17.43, +14.91] |

CausalPFN’s highest-ranked augmented variant on validation was B at 10% and D at 30%. This retrospective comparison keeps the original checkpoints and uses pointwise intervals from 5,000 paired customer resamples. [All validation scores](x5-comparison/validation.csv) · [Selection and intervals](x5-comparison/selected.csv)

## What each component contributes at each SMS budget

A adds a purchase-history embedding, B a TabPFN uplift estimate, C a Qwen3 8B uplift estimate and D four fixed formulas. Original uses six pre-SMS fields. Each table entry averages the change in evaluation yield over eight configuration pairs that differ only in the named block. [How the ABCD methods work](README.md#how-the-abcd-methods-use-purchase-history)

| Model | Added component | 10% | 20% | 30% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| CausalPFN | A · History encoder | +13.86 | +3.60 | +0.98 | −1.95 |
| CausalPFN | B · TabPFN uplift | −0.18 | +1.21 | −2.64 | −0.86 |
| CausalPFN | C · Qwen uplift | −6.64 | −7.35 | +0.60 | +3.35 |
| CausalPFN | D · Fixed formulas | +8.08 | +2.68 | −0.18 | −0.51 |
| KANITE | A · History encoder | +0.92 | −1.43 | −3.46 | −0.66 |
| KANITE | B · TabPFN uplift | +7.00 | +6.80 | +3.73 | +1.57 |
| KANITE | C · Qwen uplift | +2.54 | +1.40 | +1.18 | +0.64 |
| KANITE | D · Fixed formulas | +6.69 | +3.94 | +2.83 | +3.63 |

At 30% reach, the TabPFN uplift feature added 3.73 buyers per 1,000 SMS on average for KANITE (paired 95% interval +0.28 to +7.15). At 10%, its estimated gain was +7.00, with a wider interval of −0.12 to +13.12. [Component estimates and paired intervals](x5-comparison/components.csv)

## Estimated extra buyers per 1,000 SMS

The first two panels show evaluation yield for all 16 configurations. The next two show the change from each model’s Original at the same reach. For example, a gain of +10 means ten more incremental buyers per 1,000 SMS sent.

![KANITE and CausalPFN evaluation scores and gains for all configurations and four SMS budgets](x5-comparison/figures/kanite-grid.png)

## Validation and evaluation by SMS reach

Each point is one configuration. Stars mark the best augmented CausalPFN and the highest-ranked challenger on validation. Compare its vertical position with the other points to see how the validation choice performed on evaluation.

![Validation versus evaluation at 10% and 30% reach for CausalPFN and KANITE](x5-comparison/figures/kanite-selection.png)

## Removing one component

The gain is the full ABCD evaluation score minus the score after dropping the named block. A positive value favors keeping that block when the other three are present.

| Model | Component removed | 10% gain [95% interval] | 30% gain [95% interval] |
| --- | ---: | ---: | ---: |
| CausalPFN | A · History encoder | +14.20 [−24.42, +46.72] | −2.25 [−21.30, +15.42] |
| CausalPFN | B · TabPFN uplift | −5.94 [−38.86, +22.22] | +1.66 [−14.73, +16.57] |
| CausalPFN | C · Qwen uplift | −3.33 [−33.78, +24.95] | −1.52 [−16.41, +13.64] |
| CausalPFN | D · Fixed formulas | +13.40 [−18.90, +44.77] | −5.15 [−21.57, +11.01] |
| KANITE | A · History encoder | −0.15 [−20.72, +19.20] | −9.08 [−20.37, +2.23] |
| KANITE | B · TabPFN uplift | +9.17 [−10.05, +26.58] | −0.94 [−9.95, +8.90] |
| KANITE | C · Qwen uplift | +4.42 [−14.77, +20.90] | −6.20 [−15.88, +3.28] |
| KANITE | D · Fixed formulas | +9.31 [−8.65, +26.57] | −2.71 [−12.26, +6.99] |

## Original study comparison

At the primary **30% SMS reach**, validation-selected KANITE ABD scored **55.01 incremental buyers per 1,000 SMS** and original CausalPFN scored **50.61**. The paired difference was **+4.40** (95% interval −12.35 to +20.22, Holm-adjusted p = 1.00 across six comparisons). The interval allows for either model to have the higher targeting yield. [Primary comparisons](retailhero_abcd/kanite/primary.csv)

## What happens with the same customer features?

ABD combines the purchase-history embedding, tabular uplift score and fixed formulas. With ABD on both sides, CausalPFN scored **52.55** and KANITE **55.01**. The gap narrowed to **+2.46** (pointwise 95% interval −12.22 to +18.79). Using all four blocks gave KANITE **48.81**, almost identical to its original **48.67**. Its within-model gain was +0.15 (paired 95% interval −11.48 to +11.24). [Configuration-matched contrasts](retailhero_abcd/kanite/paired-by-config.csv) · [Within-KANITE contrasts](retailhero_abcd/kanite/primary.csv)

| Configuration | CausalPFN at 30% | KANITE at 30% | KANITE minus CausalPFN (pointwise 95% interval) |
|---|---:|---:|---:|
| Original | 50.61 | 48.67 | −1.94 (−17.05 to +12.21) |
| A | 55.41 | 46.62 | −8.79 (−23.16 to +6.50) |
| B | 45.25 | 51.58 | +6.34 (−7.47 to +21.04) |
| C | 60.10 | 47.84 | −12.26 (−27.30 to +2.89) |
| D | 56.39 | 51.34 | −5.06 (−19.46 to +9.91) |
| AB | 54.83 | 44.73 | −10.09 (−25.53 to +5.03) |
| AC | 57.59 | 44.48 | −13.11 (−28.46 to +1.88) |
| AD | 58.06 | 48.81 | −9.25 (−24.01 to +6.01) |
| BC | 51.85 | 56.84 | +4.99 (−10.91 to +20.05) |
| BD | 55.58 | 52.11 | −3.47 (−19.53 to +11.34) |
| CD | 54.12 | 51.18 | −2.94 (−18.54 to +10.37) |
| ABC | 56.17 | 51.53 | −4.65 (−19.22 to +10.76) |
| ABD | 52.55 | 55.01 | +2.46 (−12.22 to +18.79) |
| ACD | 49.37 | 49.75 | +0.38 (−14.91 to +15.21) |
| BCD | 53.27 | 57.89 | +4.62 (−10.90 to +18.85) |
| ABCD | 51.02 | 48.81 | −2.21 (−16.54 to +13.44) |

## Scores across contact budgets

| Policy | 10% | 20% | 30% | 50% |
|---|---:|---:|---:|---:|
| CausalPFN Original | 47.01 | 45.74 | 50.61 | 37.28 |
| CausalPFN ABD | 88.74 | 63.20 | 52.55 | 41.20 |
| KANITE ABD | 81.74 | 65.26 | 55.01 | 44.49 |

## Training and compute

The 48 KANITE fits (16 configurations × three seeds) took 39.55 seconds of summed fit time with the input features and spline bases prepared. This covers optimization, checkpoint replay and scoring. The shared feature-building costs, including the Qwen3 8B adapter, are recorded separately. [Per-fit times](retailhero_abcd/kanite/seeds.csv) · [Shared feature costs](retailhero_abcd/compute.json)

This binary-purchase KANITE-MMD implementation learns shared spline features and estimates purchase probability with and without an SMS. The 16 configurations were each fitted with three seeds. Checkpoints and configuration were selected on 20,004 validation customers at 30% reach before evaluation on the common 40,008-customer cohort. A second training run reproduced all 48 checkpoints and prediction files byte-for-byte. The CausalPFN reference uses one archived seed. The paired intervals condition on the fitted policies, and the cohort was previously examined. [Model implementation and training details](retailhero_abcd/kanite/REPORT.md) · [Per-seed outcomes](retailhero_abcd/kanite/seeds.csv) · [Four-model grid with Qini and AUUC](retailhero_abcd/kanite/grid.csv)
