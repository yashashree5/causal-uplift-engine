# X5 RetailHero · CausalPFN vs KANITE

At the primary **30% SMS reach**, validation-selected KANITE ABD scored **55.01 incremental buyers per 1,000 SMS** and original CausalPFN scored **50.61**. The paired difference was **+4.40** (95% interval −12.35 to +20.22, Holm-adjusted p = 1.00 across six comparisons). The interval allows for either model to have the higher targeting yield. [Four-model overview](README.md) · [Primary comparisons](retailhero_abcd/kanite/primary.csv)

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

A adds a purchase-history embedding, B a TabPFN uplift score, C a Qwen3 8B uplift score, and D four fixed formulas. Original uses six pre-SMS fields. The same-input comparisons above are exploratory and use unadjusted intervals.

## Scores across contact budgets

| Policy | 10% | 20% | 30% | 50% |
|---|---:|---:|---:|---:|
| CausalPFN Original | 47.01 | 45.74 | 50.61 | 37.28 |
| CausalPFN ABD | 88.74 | 63.20 | 52.55 | 41.20 |
| KANITE ABD | 81.74 | 65.26 | 55.01 | 44.49 |

This binary-purchase KANITE-MMD implementation learns shared spline features and estimates purchase probability with and without an SMS. The 16 configurations were each fitted with three seeds. Checkpoints and configuration were selected on 20,004 validation customers at 30% reach before evaluation on the common 40,008-customer cohort. A second training run reproduced all 48 checkpoints and prediction files byte-for-byte. The CausalPFN reference uses one archived seed. The paired intervals condition on the fitted policies, and the cohort was previously examined. [Model implementation and training details](retailhero_abcd/kanite/REPORT.md) · [Per-seed outcomes](retailhero_abcd/kanite/seeds.csv) · [Four-model grid with Qini and AUUC](retailhero_abcd/kanite/grid.csv)
