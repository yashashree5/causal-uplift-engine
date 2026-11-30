# X5 RetailHero · CausalPFN vs CHAUN

## Five-seed comparison

Both models completed 80 fits across the same 16 configurations and five seeds. Validation selected each configuration at the indicated reach. Evaluation yields are incremental buyers per 1,000 SMS on the common 40,008-customer cohort.

| Reach | Augmented CausalPFN | CausalPFN yield | CHAUN choice | CHAUN yield | Paired gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | B | 69.48 | CD | 100.03 | +30.55 [−0.002, +59.89] |
| 30% | D | 56.05 | Original | 54.24 | −1.82 [−16.22, +12.71] |

Across 80 fits per model, CausalPFN took 5 h 38 m 35 s on GPU and CHAUN took 1 h 10 m 41 s on CPU. About 63% of CausalPFN’s runtime went to scoring customers against the training context. CHAUN used prepared tabular inputs on CPU. Its 10% policy, CD, uses the shared Qwen uplift feature. Its 30% policy, Original, uses the six baseline fields. Feature construction and the standalone Qwen benchmark are timed separately. [Shared Qwen costs](README.md#shared-qwen-costs) · [Seeds, hardware and timing scope](README.md#fit-coverage-hardware-and-time) · [Five-seed scores and intervals](x5-comparison/five-seed-selected.csv) · [Executed notebook](../notebooks/retailhero_chaun_vs_causalpfn.ipynb)

## Original study results

At 10% reach CHAUN CD scored 31.31 above CausalPFN B on evaluation. At 30%, validation selected CHAUN Original, which scored 2.16 below CausalPFN D on evaluation. Both paired intervals include zero. [Executed notebook](../notebooks/retailhero_chaun_vs_causalpfn.ipynb) · [Four-model summary](README.md)

## Configuration selection at 10% and 30% reach

At each reach, validation yield selects CausalPFN’s best augmented variant from 15 configurations and CHAUN’s policy from all 16. We then score those frozen policies on the same 40,008 evaluation customers. Values are incremental buyers per 1,000 SMS.

| Reach | CausalPFN best augmented | CausalPFN validation → evaluation | CHAUN choice | CHAUN validation → evaluation | CHAUN gain [paired 95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | B | 117.08 → 68.71 | CD | 126.25 → 100.03 | +31.31 [−0.32, +59.66] |
| 30% | D | 80.68 → 56.39 | Original | 65.93 → 54.24 | −2.16 [−16.19, +12.55] |

CausalPFN’s highest-ranked augmented variant on validation was B at 10% and D at 30%. This retrospective comparison keeps the original checkpoints and uses pointwise intervals from 5,000 paired customer resamples. [All validation scores](x5-comparison/validation.csv) · [Selection and intervals](x5-comparison/selected.csv)

## What each component contributes at each SMS budget

A adds a purchase-history embedding, B a TabPFN uplift estimate, C a Qwen3 8B uplift estimate and D four fixed formulas. Original uses six pre-SMS fields. Each table entry averages the change in evaluation yield over eight configuration pairs that differ only in the named block. [How the ABCD methods work](README.md#how-the-abcd-methods-use-purchase-history)

| Model | Added component | 10% | 20% | 30% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| CausalPFN | A · History encoder | +13.86 | +3.60 | +0.98 | −1.95 |
| CausalPFN | B · TabPFN uplift | −0.18 | +1.21 | −2.64 | −0.86 |
| CausalPFN | C · Qwen uplift | −6.64 | −7.35 | +0.60 | +3.35 |
| CausalPFN | D · Fixed formulas | +8.08 | +2.68 | −0.18 | −0.51 |
| CHAUN | A · History encoder | −10.00 | −5.87 | −2.52 | −0.42 |
| CHAUN | B · TabPFN uplift | −2.08 | −1.33 | +0.01 | +0.49 |
| CHAUN | C · Qwen uplift | +7.63 | +4.13 | +2.87 | +0.79 |
| CHAUN | D · Fixed formulas | −4.56 | −3.15 | −0.69 | −0.07 |

At 10% reach, the Qwen uplift feature added 7.63 buyers per 1,000 SMS on average for CHAUN (paired 95% interval +0.51 to +14.25). The corresponding CausalPFN estimate was −6.64. At 30%, the CHAUN estimate fell to +2.87. [Component estimates and paired intervals](x5-comparison/components.csv)

## Estimated extra buyers per 1,000 SMS

The first two panels show evaluation yield for all 16 configurations. The next two show the change from each model’s Original at the same reach. For example, a gain of +10 means ten more incremental buyers per 1,000 SMS sent.

![CHAUN and CausalPFN evaluation scores and gains for all configurations and four SMS budgets](x5-comparison/figures/chaun-grid.png)

## Validation and evaluation by SMS reach

Each point is one configuration. Stars mark the best augmented CausalPFN and the highest-ranked challenger on validation. Compare its vertical position with the other points to see how the validation choice performed on evaluation.

![Validation versus evaluation at 10% and 30% reach for CausalPFN and CHAUN](x5-comparison/figures/chaun-selection.png)

## Removing one component

The gain is the full ABCD evaluation score minus the score after dropping the named block. A positive value favors keeping that block when the other three are present.

| Model | Component removed | 10% gain [95% interval] | 30% gain [95% interval] |
| --- | ---: | ---: | ---: |
| CausalPFN | A · History encoder | +14.20 [−24.42, +46.72] | −2.25 [−21.30, +15.42] |
| CausalPFN | B · TabPFN uplift | −5.94 [−38.86, +22.22] | +1.66 [−14.73, +16.57] |
| CausalPFN | C · Qwen uplift | −3.33 [−33.78, +24.95] | −1.52 [−16.41, +13.64] |
| CausalPFN | D · Fixed formulas | +13.40 [−18.90, +44.77] | −5.15 [−21.57, +11.01] |
| CHAUN | A · History encoder | −11.94 [−31.90, +6.84] | −2.74 [−13.06, +6.77] |
| CHAUN | B · TabPFN uplift | +3.49 [−11.43, +16.51] | −2.02 [−10.29, +5.79] |
| CHAUN | C · Qwen uplift | +4.56 [−12.05, +20.05] | +0.48 [−8.68, +10.12] |
| CHAUN | D · Fixed formulas | −8.81 [−23.15, +6.07] | −5.34 [−12.72, +1.63] |

## Original study comparison

At the study’s primary **10% SMS reach**, validation-selected CHAUN CD scored **100.03 incremental buyers per 1,000 SMS**, compared with **47.01** for original CausalPFN. The paired gain was **+53.02** (95% interval +24.36 to +82.95, Holm-adjusted p = 0.0016 across four planned comparisons). Both policies targeted 4,001 of the 40,008 evaluation customers. [Planned comparisons](retailhero_abcd/chaun/comparisons.csv)

## How the comparison changes with the inputs

CD adds the Qwen uplift score and four formulas. Giving CausalPFN those same inputs raised its score to **67.71** at 10% reach. CHAUN’s same-input advantage was **+32.31** (pointwise 95% interval +6.03 to +61.65). Across the 16 same-input comparisons, CHAUN had the higher point estimate in eight. None passed the exploratory Holm-adjusted 0.05 threshold. [Paired estimates for all four budgets](retailhero_abcd/chaun/host-comparisons.csv)

| Configuration | CausalPFN at 10% | CHAUN at 10% | CHAUN minus CausalPFN (pointwise 95% interval) |
|---|---:|---:|---:|
| Original | 47.01 | 83.86 | +36.85 (+7.73 to +66.55) |
| A | 111.72 | 80.06 | −31.66 (−60.24 to −4.07) |
| B | 68.71 | 83.51 | +14.80 (−16.88 to +41.42) |
| C | 66.38 | 98.07 | +31.69 (+3.12 to +58.97) |
| D | 92.83 | 82.02 | −10.81 (−39.45 to +19.79) |
| AB | 82.47 | 80.08 | −2.40 (−28.97 to +25.81) |
| AC | 80.80 | 83.67 | +2.87 (−23.97 to +29.90) |
| AD | 83.72 | 80.98 | −2.74 (−31.73 to +23.34) |
| BC | 79.36 | 97.04 | +17.68 (−10.10 to +45.79) |
| BD | 92.16 | 80.42 | −11.75 (−41.97 to +16.16) |
| CD | 67.71 | 100.03 | +32.31 (+6.03 to +61.65) |
| ABC | 72.01 | 85.92 | +13.91 (−15.20 to +44.06) |
| ABD | 88.74 | 72.55 | −16.19 (−44.48 to +13.28) |
| ACD | 91.35 | 73.62 | −17.72 (−47.24 to +10.28) |
| BCD | 71.21 | 89.04 | +17.84 (−12.55 to +43.39) |
| ABCD | 85.41 | 77.11 | −8.30 (−35.97 to +19.85) |

## Scores across contact budgets

| Policy | 10% | 20% | 30% | 50% |
|---|---:|---:|---:|---:|
| CausalPFN Original | 47.01 | 45.74 | 50.61 | 37.28 |
| CausalPFN CD | 67.71 | 49.99 | 54.12 | 47.83 |
| CHAUN CD | 100.03 | 75.23 | 60.72 | 43.38 |

## Training and compute

The 80 core CHAUN fits (16 configurations × five seeds) took 70.68 minutes of summed fit time, including checkpoint replay. The two additional formula controls are outside this total. All four models reuse the prepared feature blocks. [Per-configuration times](retailhero_abcd/chaun/decision-table.csv) · [Shared feature costs](retailhero_abcd/compute.json)

CHAUN used nominal inverse-propensity weighting. Its checkpoints and configuration were chosen at 10% validation reach. The original comparison averaged five CHAUN policy values and used one archived CausalPFN seed. The completed replication pairs all 80 CausalPFN fits with CHAUN across 16 configurations and five seeds. The 95% intervals resample customers with treatment stratification and condition on the fitted rankings. The original comparison had uneven seed coverage. Both studies use a previously examined customer cohort, which limits claims about future campaigns. [Detailed study and replication coverage](retailhero_abcd/chaun/REPORT.md) · [Per-seed counts and scores](retailhero_abcd/chaun/seed-policies.csv)
