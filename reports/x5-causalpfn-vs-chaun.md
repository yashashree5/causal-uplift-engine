# X5 RetailHero · CausalPFN vs CHAUN

At the study’s primary **10% SMS reach**, validation-selected CHAUN CD scored **100.03 incremental buyers per 1,000 SMS**, compared with **47.01** for original CausalPFN. The paired gain was **+53.02** (95% interval +24.36 to +82.95, Holm-adjusted p = 0.0016 across four planned comparisons). Both policies targeted 4,001 of the 40,008 evaluation customers. [Four-model overview](README.md) · [Planned comparisons](retailhero_abcd/chaun/comparisons.csv)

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

A adds a purchase-history embedding, B a TabPFN uplift score, C a Qwen3 8B uplift score, and D four fixed formulas. Original uses six pre-SMS fields.

## Scores across contact budgets

| Policy | 10% | 20% | 30% | 50% |
|---|---:|---:|---:|---:|
| CausalPFN Original | 47.01 | 45.74 | 50.61 | 37.28 |
| CausalPFN CD | 67.71 | 49.99 | 54.12 | 47.83 |
| CHAUN CD | 100.03 | 75.23 | 60.72 | 43.38 |

CHAUN used nominal inverse-propensity weighting. Its checkpoints and configuration were chosen at 10% validation reach. The main comparison averages five CHAUN policy values and uses one archived CausalPFN seed. The separate replication archive contains 43 of 80 requested seed-matched CausalPFN fits. The 95% intervals resample customers with treatment stratification and condition on the fitted rankings. The previously examined cohort and differing seed coverage limit claims about future campaigns. [Detailed study and replication coverage](retailhero_abcd/chaun/REPORT.md) · [Per-seed counts and scores](retailhero_abcd/chaun/seed-policies.csv)
