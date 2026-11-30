# X5 RetailHero · CausalPFN vs PTONet

At 30% SMS reach, validation-selected PTONet with purchase history scored **52.56** incremental buyers per 1,000 messages and original CausalPFN scored **50.61**. The paired difference was **+1.95** (95% interval −14.18 to +16.90, Holm-adjusted p = 1.00). The evidence at this budget leaves the size and direction of the advantage uncertain. [Four-model overview](README.md) · [Paired comparisons](retailhero_abcd/comparisons.csv)

Both hosts used 140,027 training customers, 20,004 validation customers, and 40,008 evaluation customers. The reused evaluation cohort is exploratory. The primary value is incremental buyers per 1,000 SMS at 30% reach. The prespecified secondary reaches are 10% and 20%. The 50% reach was requested after review of the original results and is exploratory.

None of the seven registered comparisons supported a gain at 30% reach.

The run used **8.991 GPU-hours of the 12-hour budget**, including probes and retries. The measured forecast with headroom was 9.74 GPU-hours. Validation selected **PTONet with the history encoder**. Evaluation outcomes were opened after prediction and selection hashes were locked.

## What each component contributes at each SMS budget

At 10% reach, adding the history encoder to PTONet gained **16.7 buyers per 1,000 SMS** on average (paired 95% interval **+4.0 to +28.7**). Its average gain was +2.4 at 30% reach. Each entry below compares eight pairs of configurations that differ only in the named component. Gains are measured in incremental buyers per 1,000 SMS above the matched configuration without that component.

| Model | Added component | 10% reach | 20% reach | 30% reach | 50% reach |
|---|---|---:|---:|---:|---:|
| CausalPFN | History encoder | +13.9 | +3.6 | +1.0 | -1.9 |
| CausalPFN | TabPFN uplift | -0.2 | +1.2 | -2.6 | -0.9 |
| CausalPFN | LLM uplift | -6.6 | -7.4 | +0.6 | +3.3 |
| CausalPFN | Fixed formulas | +8.1 | +2.7 | -0.2 | -0.5 |
| PTONet | History encoder | +16.7 | +9.7 | +2.4 | +0.6 |
| PTONet | TabPFN uplift | -5.7 | -0.1 | +2.4 | +2.0 |
| PTONet | LLM uplift | +1.2 | +1.4 | +2.3 | -0.5 |
| PTONet | Fixed formulas | +0.6 | +4.5 | +0.7 | +0.2 |

[Paired intervals for all 32 component estimates](retailhero_abcd/factorial-effects.csv)

## Estimated extra buyers per 1,000 SMS

Each cell estimates how many additional customers bought because they received an SMS, per 1,000 messages sent to that model’s top-ranked customers. For example, 111.7 means about 112 extra buyers per 1,000 SMS. The standalone direct LLM has the same score in both panels. The next heatmap shows how much each score improves on its model’s baseline.

![Estimated extra buyers by configuration and SMS reach](retailhero_abcd/figures/configuration_scores.png)

## Which configurations gain as reach changes?

Each heatmap compares every configuration with its own model’s baseline at the same reach. The bottom row shows the standalone direct LLM (frozen Qwen3 8B) relative to each panel’s baseline. The two panels share a zero-centered color scale. Outlines mark the highest observed core configuration for each model and budget.

![Configuration gains for both models at four SMS budgets](retailhero_abcd/figures/budget_gains.png)

For each configuration, subtract its baseline gain at the narrower reach from its baseline gain at the wider reach. Compute that change within each of the same 5,000 customer bootstrap draws. A negative number means the wider budget reduced the advantage, in additional buyers per 1,000 SMS.

| Model and configuration | SMS reach | Gain at narrower reach | Gain at wider reach | Change [paired 95% interval] |
|---|---|---:|---:|---:|
| CausalPFN · History encoder | 10% → 30% | +64.71 | +4.80 | -59.91 [-95.73, -29.06] |
| PTONet · TabPFN uplift + LLM uplift + Fixed formulas | 30% → 50% | +11.69 | +3.87 | -7.81 [-16.84, +1.52] |

The history encoder’s advantage for CausalPFN fell as reach widened from 10% to 30%. For PTONet with both uplift scores and fixed formulas, the 30% to 50% estimate also fell, but the interval includes zero. These follow-up intervals are pointwise across configurations and budget pairs. All comparisons reuse the evaluation cohort. The 50% reach was added after the original evaluation.

[All six budget pairs for each model and configuration](retailhero_abcd/budget-changes.csv) · [Reproduce from the archived bootstrap draws](../experiments/retailhero_abcd/budget_analysis.py)

### Validation and evaluation by SMS reach

Each scatter plot uses the same reach on both axes. The dashed line shows direct Qwen’s evaluation score in incremental buyers per 1,000 SMS.

| Reach | Direct Qwen | Scatter plot | Validation scores |
|---|---:|---|---|
| 10% | 48.72 | [10% plot](retailhero_abcd/figures/scatter_10pct.png) | [Scores](retailhero_abcd/validation-10pct.csv) |
| 20% | 36.39 | [20% plot](retailhero_abcd/figures/scatter_20pct.png) | [Scores](retailhero_abcd/validation-20pct.csv) |
| 30% | 37.61 | [30% plot](retailhero_abcd/figures/scatter_30pct.png) | [Scores](retailhero_abcd/validation-30pct.csv) |

## Why the CausalPFN baseline changed rank

At 10% reach, the baseline ranked first among 16 CausalPFN configurations on validation and last on evaluation. The targeted customers account for the gap.

| Top 10% | SMS buyers / customers | No-SMS buyers / customers | Incremental buyers per 1,000 SMS |
|---|---:|---:|---:|
| Validation | 578 / 1,004 (57.6%) | 454 / 996 (45.6%) | 119.9 |
| Evaluation | 1,051 / 1,972 (53.3%) | 986 / 2,029 (48.6%) | 47.0 |

The full-cohort SMS effects were nearly identical (33.3 and 33.2 per 1,000). The targeted score cutoffs were also close (0.0972 and 0.0968), each with a unique boundary score. The audit verified disjoint training, validation and evaluation customers, matched predictions to outcomes by customer ID, and reproduced every 10% CausalPFN point on both axes. The six baseline features had absolute standardized mean differences of at most 0.021 between the complete splits.

To assess split sensitivity, we held predictions fixed and repartitioned the pooled validation and evaluation customers 5,000 times, preserving each split’s SMS-by-purchase counts. In 28 splits (0.56%), this baseline had an absolute gap at least as large as 72.9. In 319 splits (6.38%), at least one of the 16 CausalPFN configurations did. The latter comparison accounts for noticing an extreme configuration within this grid. Both frequencies are exploratory and assume customer exchangeability within strata. They do not determine whether a model would generalize to another campaign.

Treat its 10% validation rank as descriptive. The original model selection used 30% reach. Changing the model to improve this already-inspected evaluation score would require independent validation to establish a gain. [Audit code](../experiments/retailhero_abcd/audit_baseline_split.py) · [Bootstrap intervals](retailhero_abcd/baseline-split-audit.json)

## Seven model comparisons at 10% reach

Each policy targets 4,001 evaluation customers. Gains are incremental buyers per 1,000 SMS, with pointwise paired 95% intervals. The cross-model comparison uses the PTONet configuration selected at the original 30% validation budget.

| Challenger | Reference | Gain | Paired 95% interval |
|---|---|---|---|
| CausalPFN · All four components | CausalPFN · Baseline | +38.40 | [+1.51, +73.62] |
| CausalPFN · Fixed formulas | CausalPFN · Baseline | +45.83 | [+13.13, +76.67] |
| CausalPFN · All four components | CausalPFN · History encoder + TabPFN uplift + LLM uplift | +13.40 | [-18.90, +44.77] |
| PTONet · All four components | PTONet · Baseline | +11.93 | [-7.24, +30.39] |
| PTONet · Fixed formulas | PTONet · Baseline | +11.02 | [-6.40, +28.60] |
| PTONet · All four components | PTONet · History encoder + TabPFN uplift + LLM uplift | -15.50 | [-34.52, +1.57] |
| PTONet · History encoder | CausalPFN · Baseline | +49.47 | [+18.73, +79.16] |

## Removing one component at 10% reach

| Model | Removed component | Full score | Reduced score | Gain from adding component | Paired 95% interval |
|---|---|---|---|---|---|
| CausalPFN | History encoder | 85.41 | 71.21 | +14.20 | [-24.42, +46.72] |
| CausalPFN | TabPFN uplift | 85.41 | 91.35 | -5.94 | [-38.86, +22.22] |
| CausalPFN | LLM uplift | 85.41 | 88.74 | -3.33 | [-33.78, +24.95] |
| CausalPFN | Fixed formulas | 85.41 | 72.01 | +13.40 | [-18.90, +44.77] |
| PTONet | History encoder | 81.92 | 64.99 | +16.92 | [-3.15, +35.95] |
| PTONet | TabPFN uplift | 81.92 | 89.80 | -7.89 | [-25.24, +8.68] |
| PTONet | LLM uplift | 81.92 | 85.89 | -3.97 | [-20.04, +9.61] |
| PTONet | Fixed formulas | 81.92 | 97.41 | -15.50 | [-34.52, +1.57] |

## Average effect of adding each component at 10% reach

Each estimate averages eight matched configuration pairs.

| Model | Component | Mean gain | Paired 95% interval |
|---|---|---|---|
| CausalPFN | History encoder | +13.86 | [-6.71, +33.72] |
| CausalPFN | TabPFN uplift | -0.18 | [-11.18, +10.94] |
| CausalPFN | LLM uplift | -6.64 | [-19.32, +6.13] |
| CausalPFN | Fixed formulas | +8.08 | [-4.01, +20.32] |
| PTONet | History encoder | +16.66 | [+4.02, +28.68] |
| PTONet | TabPFN uplift | -5.68 | [-11.75, +0.77] |
| PTONet | LLM uplift | +1.17 | [-4.34, +6.84] |
| PTONet | Fixed formulas | +0.59 | [-5.26, +6.66] |

## Full configuration grid at 10% reach

| Model | Configuration | Score | Gain over baseline | Paired 95% interval | Seed SD | Host GPU-hours |
|---|---|---|---|---|---|---|
| CausalPFN | Baseline | 47.01 | +0.00 | [+0.00, +0.00] | — | 0.0540 |
| CausalPFN | History encoder | 111.72 | +64.71 | [+30.18, +102.21] | — | 0.0864 |
| CausalPFN | TabPFN uplift | 68.71 | +21.71 | [-7.43, +55.11] | — | 0.0504 |
| CausalPFN | LLM uplift | 66.38 | +19.37 | [-12.73, +53.11] | — | 0.0551 |
| CausalPFN | Fixed formulas | 92.83 | +45.83 | [+13.13, +76.67] | — | 0.0512 |
| CausalPFN | History encoder + TabPFN uplift | 82.47 | +35.47 | [-0.81, +71.00] | — | 0.0838 |
| CausalPFN | History encoder + LLM uplift | 80.80 | +33.80 | [-0.90, +69.34] | — | 0.0870 |
| CausalPFN | History encoder + Fixed formulas | 83.72 | +36.71 | [+2.63, +73.56] | — | 0.0854 |
| CausalPFN | TabPFN uplift + LLM uplift | 79.36 | +32.35 | [-0.47, +64.96] | — | 0.0529 |
| CausalPFN | TabPFN uplift + Fixed formulas | 92.16 | +45.15 | [+13.47, +78.73] | — | 0.0520 |
| CausalPFN | LLM uplift + Fixed formulas | 67.71 | +20.71 | [-14.03, +52.01] | — | 0.0543 |
| CausalPFN | History encoder + TabPFN uplift + LLM uplift | 72.01 | +25.00 | [-11.35, +60.31] | — | 0.0858 |
| CausalPFN | History encoder + TabPFN uplift + Fixed formulas | 88.74 | +41.73 | [+6.42, +77.83] | — | 0.0864 |
| CausalPFN | History encoder + LLM uplift + Fixed formulas | 91.35 | +44.34 | [+9.74, +82.80] | — | 0.0884 |
| CausalPFN | TabPFN uplift + LLM uplift + Fixed formulas | 71.21 | +24.20 | [-6.71, +60.89] | — | 0.0551 |
| CausalPFN | All four components | 85.41 | +38.40 | [+1.51, +73.62] | — | 0.0888 |
| PTONet | Baseline | 69.99 | +0.00 | [+0.00, +0.00] | 11.17 | 0.0000 |
| PTONet | History encoder | 96.48 | +26.49 | [+6.70, +44.01] | 11.25 | 0.0000 |
| PTONet | TabPFN uplift | 56.03 | -13.96 | [-30.95, +4.42] | 13.10 | 0.0000 |
| PTONet | LLM uplift | 77.50 | +7.51 | [-8.69, +24.31] | 18.13 | 0.0000 |
| PTONet | Fixed formulas | 81.01 | +11.02 | [-6.40, +28.60] | 5.52 | 0.0000 |
| PTONet | History encoder + TabPFN uplift | 82.47 | +12.48 | [-8.68, +32.61] | 10.23 | 0.0000 |
| PTONet | History encoder + LLM uplift | 84.33 | +14.34 | [-5.06, +34.68] | 10.02 | 0.0000 |
| PTONet | History encoder + Fixed formulas | 86.44 | +16.44 | [-1.07, +33.10] | 16.12 | 0.0000 |
| PTONet | TabPFN uplift + LLM uplift | 71.55 | +1.56 | [-13.85, +17.03] | 12.47 | 0.0000 |
| PTONet | TabPFN uplift + Fixed formulas | 75.12 | +5.13 | [-10.11, +21.77] | 13.28 | 0.0000 |
| PTONet | LLM uplift + Fixed formulas | 75.27 | +5.28 | [-11.91, +23.15] | 12.54 | 0.0000 |
| PTONet | History encoder + TabPFN uplift + LLM uplift | 97.41 | +27.42 | [+9.44, +47.02] | 6.93 | 0.0000 |
| PTONet | History encoder + TabPFN uplift + Fixed formulas | 85.89 | +15.90 | [-2.35, +36.26] | 5.84 | 0.0000 |
| PTONet | History encoder + LLM uplift + Fixed formulas | 89.80 | +19.81 | [-2.15, +42.46] | 12.99 | 0.0000 |
| PTONet | TabPFN uplift + LLM uplift + Fixed formulas | 64.99 | -5.00 | [-22.32, +11.76] | 16.18 | 0.0000 |
| PTONet | All four components | 81.92 | +11.93 | [-7.24, +30.39] | 10.79 | 0.0000 |

PTONet values average three separately ranked seed policies. CausalPFN used one seed.

## Compute and incremental scoring cost

| Stage | Shared build GPU-hours | Seconds per 1,000 customers | Device | Scope |
|---|---:|---:|---|---|
| Fixed formulas | 0.0000 | 0.004 | CPU | formulas including six-significant-digit input rounding |
| History encoder | 0.0104 | 0.006 | GPU | embedding forward pass with prepared basket tensors |
| TabPFN uplift | 0.0189 | 0.003 | CPU | DR regressor with prepared six-field inputs |
| LLM uplift | 7.5119 | 132.295 | GPU | two-scenario forward passes with tokenized prompts |
| CausalPFN baseline | — | 2.812 | GPU | original host prediction per seed |
| PTONet baseline | — | 0.002 | CPU | original host prediction per seed |

The TabPFN uplift component used one frozen TabPFN-3.5 estimator per outcome arm with a deterministic 2,048-customer context and empirical SMS probabilities within the fitting folds. The public competition documentation describes the treatment flag. [X5 data documentation](https://ods.ai/competitions/x5-retailhero-uplift-modeling/data)

The LLM uplift component used the archived Qwen3 8B NF4 checkpoint, 2,048 factual prompts per LoRA adapter, and inference batches of eight. All prompts fit the 512-token cap with the archived 18 summaries and up to eight baskets.

## Five-seed follow-up at 10% reach

Each panel compares all 15 feature combinations with the baseline for the same model and seed. Counts include the baseline runs. A five-run mean appears once all five gains are available. The registered comparisons above use the original runs.

![Gains for the five shared seeds](retailhero_abcd/figures/matched_seed_gains_10pct.png)

## Standalone policies at 10% reach

TabPFN uplift scored 96.63 incremental buyers per 1,000 SMS, standalone LLM uplift scored 50.52, direct Qwen scored 48.72, and random targeting scored 33.24. Direct Qwen’s gain over random targeting was +15.48 with a pointwise paired 95% interval of [−13.88, +45.28].

![Direct Qwen against six comparison policies at 10% reach](retailhero_abcd/figures/direct_llm_paired_gains_10pct.png)

## Artifacts

- [Follow-up comparing direct Qwen with the the baseline and all four components models](retailhero_abcd/DIRECT_LLM.md)
- [Validation milestone](retailhero_abcd/VALIDATION.md)
- [Decision table by configuration and reach](retailhero_abcd/decision-table.csv)
- [Registered and exploratory paired contrasts](retailhero_abcd/comparisons.csv)
- [Marginal factorial effects](retailhero_abcd/factorial-effects.csv)
- [Per-seed policies and arm counts](retailhero_abcd/seed-policies.csv)
- [Measured compute](retailhero_abcd/compute.json)
- [Roster choice and projections](retailhero_abcd/budget.json)
- [Evaluation and lock hashes](retailhero_abcd/results.json)

## Appendix: registered decisions at 30% reach

| Challenger | Reference | Challenger value | Reference value | Gain | Paired 95% interval | Holm p | Decision |
|---|---|---:|---:|---:|---|---:|---|
| CausalPFN · All four components | CausalPFN · Baseline | 51.02 | 50.61 | +0.41 | [-19.08, +18.07] | 1.0000 | Estimated gain of 0.41, with no adjusted statistical support. |
| CausalPFN · Fixed formulas | CausalPFN · Baseline | 56.39 | 50.61 | +5.79 | [-10.89, +21.05] | 1.0000 | Estimated gain of 5.79, with no adjusted statistical support. |
| CausalPFN · All four components | CausalPFN · History encoder + TabPFN uplift + LLM uplift | 51.02 | 56.17 | -5.15 | [-21.57, +11.01] | 1.0000 | Estimated decline of 5.15, with no adjusted statistical support. |
| PTONet · All four components | PTONet · Baseline | 55.16 | 46.96 | +8.19 | [-2.06, +18.62] | 0.8594 | Estimated gain of 8.19, with no adjusted statistical support. |
| PTONet · Fixed formulas | PTONet · Baseline | 47.91 | 46.96 | +0.95 | [-8.12, +9.71] | 1.0000 | Estimated gain of 0.95, with no adjusted statistical support. |
| PTONet · All four components | PTONet · History encoder + TabPFN uplift + LLM uplift | 55.16 | 55.82 | -0.66 | [-10.85, +9.76] | 1.0000 | Estimated decline of 0.66, with no adjusted statistical support. |
| PTONet · History encoder | CausalPFN · Baseline | 52.56 | 50.61 | +1.95 | [-14.18, +16.90] | 1.0000 | Estimated gain of 1.95, with no adjusted statistical support. |


## Appendix: post hoc comparison at 50% reach

Each policy ranks the same evaluation customers and selects 20,004 for SMS. Scores are incremental buyers per 1,000 SMS sent. The archived rankings and validation selection were fixed before this budget was requested.

| Model | Configuration | Score | Gain vs baseline | Paired 95% interval for gain |
|---|---|---:|---:|---|
| PTONet | Baseline | 45.47 | +0.00 | Reference |
| PTONet | All four components | 45.97 | +0.50 | [-6.92, +7.60] |
| PTONet | TabPFN uplift + LLM uplift + Fixed formulas (highest observed) | 49.34 | +3.87 | [-1.80, +9.50] |
| CausalPFN | Baseline | 37.28 | +0.00 | Reference |
| CausalPFN | All four components | 44.96 | +7.68 | [-4.09, +20.48] |
| CausalPFN | LLM uplift (highest observed) | 54.44 | +17.15 | [+5.74, +28.10] |

Highest observed refers to the largest evaluation score among the available core configurations. The paired intervals are pointwise and do not account for choosing that maximum. [50% estimates and paired intervals](retailhero_abcd/decision-table.csv)
