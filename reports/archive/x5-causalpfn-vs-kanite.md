# X5 RetailHero · KANITE and CausalPFN

> **Earlier study.** This report predates the latest run. KANITE's current results against the CausalPFN baseline are on the [report front page](../README.md) and in its [notebook](../../notebooks/retailhero_kanite_vs_causalpfn.ipynb).

**KANITE had the higher evaluation yield at 10% reach and CausalPFN at 30%.** The paired 95% intervals include zero at both reaches. Yields are incremental buyers per 1,000 SMS.

| SMS reach | KANITE policy | KANITE yield | Augmented CausalPFN policy | CausalPFN yield | KANITE minus augmented CausalPFN [95% interval] |
|---:|---|---:|---|---:|---:|
| 10% | BC | 76.36 | B | 69.48 | +6.88 [−23.75, +35.73] |
| 30% | AB | 47.33 | D | 56.05 | −8.73 [−24.49, +6.44] |

The models used the same 140,027-customer training pool, 16 configurations and five training seeds. At each reach, 20,004 validation customers determined the choice by mean yield across seeds. KANITE chose among all 16 configurations. CausalPFN chose among the 15 additions to the six Original fields. CausalPFN Original yielded 46.58 and 50.38 on evaluation at 10% and 30% reach, respectively. [Selected policies](../x5-comparison/five-seed-selected.csv)

Each selected policy was scored on the same 40,008 evaluation customers. The intervals use 5,000 paired customer resamples stratified by SMS assignment and condition on the five fitted policies per model. A adds purchase-history embeddings, B the TabPFN uplift score, C the Qwen3 8B uplift score and D four loyalty formulas. [Matched five-seed notebook](../../notebooks/archive/retailhero_kanite_five_seed_benchmark.ipynb) · [KANITE in the latest run](../../notebooks/retailhero_kanite_vs_causalpfn.ipynb) · [Per-configuration scores](../x5-comparison/five-seed-ranges.csv)

CausalPFN keeps its pretrained weights fixed while its seed varies the context selection. At 10% reach, its targeted customers overlapped by 99.8% across seed pairs, averaged over the 16 configurations. KANITE retrains its weights for each seed and had 50.2% overlap. The nearly identical CausalPFN targeting sets explain its small observed variation in yield across seeds. [Seed-level yields](../x5-comparison/five-seed-scores.csv)
