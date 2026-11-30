# X5 RetailHero · Four-model summary

Who should receive a campaign SMS? CausalPFN, PTONet, CHAUN and KANITE each ranked the same 40,008 customers by the estimated effect of an SMS on purchasing. At **10% reach**, validation-selected CHAUN identified a group with **53.02 more incremental buyers per 1,000 messages** than original CausalPFN (paired 95% interval +24.36 to +82.95). At **30% reach**, PTONet’s and KANITE’s selected policies both scored above original CausalPFN, but both intervals included zero. [CHAUN comparison](x5-causalpfn-vs-chaun.md) · [PTONet comparison](x5-causalpfn-vs-ptonet.md) · [KANITE comparison](x5-causalpfn-vs-kanite.md)

## Scores at the same SMS budget

Scores are incremental buyers per 1,000 SMS. Within the customers each policy would contact, the score is 1,000 times the difference in purchase rates between randomized SMS and no-SMS groups. Read down a column to compare policies at the same reach. Each row uses one configuration across all budgets.

| Model and configuration | Selection rule | 10% | 20% | 30% | 50% |
|---|---|---:|---:|---:|---:|
| CausalPFN Original | Fixed reference | 47.01 | 45.74 | 50.61 | 37.28 |
| PTONet A | Selected at 30% | 96.48 | 70.84 | 52.56 | 43.12 |
| CHAUN CD | Selected at 10% | 100.03 | 75.23 | 60.72 | 43.38 |
| KANITE ABD | Selected at 30% | 81.74 | 65.26 | 55.01 | 44.49 |

A adds a purchase-history embedding, B a TabPFN uplift score, C a Qwen3 8B uplift score, and D four fixed formulas. Original uses six pre-SMS fields. Each model was evaluated on all 16 combinations. The table shows the configurations chosen before evaluation. For comparisons in which every model receives exactly the same inputs, see the [complete four-model grid](retailhero_abcd/kanite/grid.csv).

## Three comparisons with CausalPFN

| Report | Comparison at the study’s primary reach | Difference in incremental buyers per 1,000 SMS (paired 95% interval) |
|---|---|---:|
| [CausalPFN vs PTONet](x5-causalpfn-vs-ptonet.md) | PTONet A vs original CausalPFN at 30% | +1.95 (−14.18 to +16.90) |
| [CausalPFN vs CHAUN](x5-causalpfn-vs-chaun.md) | CHAUN CD vs original CausalPFN at 10% | +53.02 (+24.36 to +82.95) |
| [CausalPFN vs KANITE](x5-causalpfn-vs-kanite.md) | KANITE ABD vs original CausalPFN at 30% | +4.40 (−12.35 to +20.22) |

All studies used 140,027 training customers and 20,004 validation customers. The comparison uses one archived CausalPFN seed, three seeds each for PTONet and KANITE, and five for CHAUN. Scores average policy values across seeds. The paired intervals use 5,000 treatment-stratified customer bootstrap samples and condition on the fitted policies. The evaluation cohort had been examined previously, so these results are exploratory. The 50% reach was added after the original study. [PTONet contrasts](retailhero_abcd/comparisons.csv) · [CHAUN contrasts](retailhero_abcd/chaun/comparisons.csv) · [KANITE contrasts](retailhero_abcd/kanite/primary.csv)
