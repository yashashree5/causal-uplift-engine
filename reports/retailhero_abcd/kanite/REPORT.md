# X5 RetailHero · KANITE experiment details

[Four-model overview](../../README.md) · [CausalPFN vs KANITE](../../archive/x5-causalpfn-vs-kanite.md)

Validation selected **ABD**. At 30% reach it produced **55.01 incremental buyers per 1,000 SMS** on the 40,008-customer evaluation cohort. Its paired gain over fixed original CausalPFN was +4.40 (95% interval −12.35 to +20.22), over validation-selected PTONet A was +2.45 (−7.04 to +12.50), and against validation-selected CHAUN CD was −5.71 (−17.28 to +5.64). All six primary comparisons had Holm-adjusted p = 1.00. These are exploratory results on the previously evaluated cohort. [Six primary comparisons](primary.csv)

## All sixteen configurations at 30% SMS reach

Each entry measures incremental buyers per 1,000 messages at the same contact budget. Original uses six features. A adds a 16-dimensional pre-SMS basket-history embedding, B a tabular uplift score, C a Qwen3 8B uplift score and D four fixed formulas. Full ABCD uses 28 features. [Feature definitions](../../../experiments/retailhero_abcd/README.md)

| Configuration | KANITE | CausalPFN | PTONet | CHAUN |
|---|---:|---:|---:|---:|
| Original | 48.67 | 50.61 | 46.96 | 54.24 |
| A | 46.62 | 55.41 | 52.56 | 54.04 |
| B | 51.58 | 45.25 | 48.52 | 51.50 |
| C | 47.84 | 60.10 | 55.82 | 56.88 |
| D | 51.34 | 56.39 | 47.91 | 52.83 |
| AB | 44.73 | 54.83 | 55.36 | 53.40 |
| AC | 44.48 | 57.59 | 47.17 | 47.94 |
| AD | 48.81 | 58.06 | 53.54 | 46.82 |
| BC | 56.84 | 51.85 | 50.24 | 54.97 |
| BD | 52.11 | 55.58 | 48.82 | 51.71 |
| CD | 51.18 | 54.12 | 48.52 | 60.72 |
| ABC | 51.53 | 56.17 | 55.82 | 57.47 |
| ABD | 55.01 | 52.55 | 52.38 | 51.65 |
| ACD | 49.75 | 49.37 | 53.04 | 54.15 |
| BCD | 57.89 | 53.27 | 58.65 | 54.86 |
| ABCD | 48.81 | 51.02 | 55.16 | 52.13 |

Within KANITE, adding all four blocks changed the estimate by **+0.15** relative to Original (paired 95% interval −11.48 to +11.24). A alone scored 46.62 versus 48.67 for Original. BCD had the highest observed KANITE evaluation score, 57.89. Selecting ABD on validation prevents that retrospective ranking from determining the comparison.

At 10% reach KANITE ABD scored 81.74, at 20% it scored 65.26, and at 50% it scored 44.49. The same locked ranking was used at each reach. Qini and AUUC summarize the whole ranking. [Four-model grid at all reaches](grid.csv) · [Paired comparisons with identical feature blocks](paired-by-config.csv) · [Per-seed scores and buyer counts](seeds.csv)

## Training and evaluation

This is a binary-outcome implementation of the paper's KANITE-MMD variant. It uses shared cubic B-spline layers of widths 16 and 8, two independent spline output heads with sigmoid probabilities, factual mean squared error, and a squared maximum mean discrepancy penalty weighted by 0.1. A degree-two polynomial kernel measures differences in first and second representation moments between the randomized arms. Spline grids are fixed, with nine centers per feature. Training uses dense spline weights without a separate sparsification stage. These are X5 implementation choices. [KANITE paper](https://arxiv.org/abs/2503.13912) · [Model code](../../../experiments/retailhero_abcd/kanite_model.py)

KANITE and PTONet both used Seeds 2–4 in the original study. Each KANITE fit used all 140,027 training customers, Adam at 0.003, batches of 8,192 and up to 32 epochs with patience seven. The checkpoint and then the configuration were selected by incremental buyers per 1,000 SMS at 30% reach on 20,004 validation customers. Both training and validation use their original partitions. Evaluation uses the same archived customer IDs, treatment assignment, outcomes and A/B/C/D inputs as the three comparison models. Two complete training runs reproduced all 48 checkpoints and all validation and evaluation scores byte-for-byte. [Seed labels](../../README.md#training-seed-labels)

Scores average each seed's policy value. CausalPFN has one seed, PTONet and KANITE three, and CHAUN five. PTONet A was selected at 30% validation reach, CHAUN CD at 10%. The 50% budget is exploratory. Intervals come from 5,000 shared customer bootstrap samples stratified by treatment, reranking within each resample at each budget. They condition on the fitted policies. Between-seed variability is reported separately. The three within-KANITE comparisons and three selected-policy comparisons at 30% share a Holm correction. The 192 configuration-matched comparisons are descriptive and have unadjusted intervals.

The evaluator reproduced all 192 historical model/configuration/reach point estimates from their original locked predictions and checked all 5,000 original CausalPFN bootstrap draws against the archived results. Customer-level scores and model checkpoints are kept in the private experiment outputs. [Run commands](../../../experiments/retailhero_abcd/README.md) · [Run settings and hashes](results.json)
