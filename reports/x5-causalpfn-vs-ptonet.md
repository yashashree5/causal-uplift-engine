# X5 RetailHero · CausalPFN vs PTONet

## Five-seed comparison

Both models completed 80 fits across the same 16 configurations and five seeds. Validation selected each configuration at the indicated reach. Evaluation yields are incremental buyers per 1,000 SMS on the common 40,008-customer cohort.

| Reach | Augmented CausalPFN | CausalPFN yield | PTONet choice | PTONet yield | Paired gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | B | 69.48 | BD | 75.45 | +5.97 [−24.19, +34.49] |
| 30% | D | 56.05 | AB | 51.44 | −4.61 [−20.02, +9.80] |

Across 80 fits per model, CausalPFN took 5 h 38 m 35 s on GPU and PTONet took 39 m 13 s on CPU. About 63% of CausalPFN’s runtime went to scoring customers against the training context. PTONet used prepared tabular inputs on CPU. Its selected policies, BD at 10% reach and AB at 30%, both run without the Qwen uplift feature. Feature construction and the standalone Qwen benchmark are timed separately. [Shared Qwen costs](README.md#shared-qwen-costs) · [Seeds, hardware and timing scope](README.md#fit-coverage-hardware-and-time) · [Five-seed scores and intervals](x5-comparison/five-seed-selected.csv) · [Executed notebook](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb)

## Original study results

At 10% reach PTONet BD scored 6.41 above CausalPFN B on evaluation. At 30%, PTONet A scored 3.83 below CausalPFN D. Both paired intervals include zero. [Executed notebook](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) · [Four-model summary](README.md)

## Configuration selection at 10% and 30% reach

At each reach, validation yield selects CausalPFN’s best augmented variant from 15 configurations and PTONet’s policy from all 16. We then score those frozen policies on the same 40,008 evaluation customers. Values are incremental buyers per 1,000 SMS.

| Reach | CausalPFN best augmented | CausalPFN validation → evaluation | PTONet choice | PTONet validation → evaluation | PTONet gain [paired 95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | B | 117.08 → 68.71 | BD | 111.47 → 75.12 | +6.41 [−24.68, +35.73] |
| 30% | D | 80.68 → 56.39 | A | 73.57 → 52.56 | −3.83 [−19.60, +11.62] |

CausalPFN’s highest-ranked augmented variant on validation was B at 10% and D at 30%. This retrospective comparison keeps the original checkpoints and uses pointwise intervals from 5,000 paired customer resamples. [All validation scores](x5-comparison/validation.csv) · [Selection and intervals](x5-comparison/selected.csv)

## What each component contributes at each SMS budget

A adds a purchase-history embedding, B a TabPFN uplift estimate, C a Qwen3 8B uplift estimate and D four fixed formulas. Original uses six pre-SMS fields. Each table entry averages the change in evaluation yield over eight configuration pairs that differ only in the named block. [How the ABCD methods work](README.md#how-the-abcd-methods-use-purchase-history)

| Model | Added component | 10% | 20% | 30% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| CausalPFN | A · History encoder | +13.86 | +3.60 | +0.98 | −1.95 |
| CausalPFN | B · TabPFN uplift | −0.18 | +1.21 | −2.64 | −0.86 |
| CausalPFN | C · Qwen uplift | −6.64 | −7.35 | +0.60 | +3.35 |
| CausalPFN | D · Fixed formulas | +8.08 | +2.68 | −0.18 | −0.51 |
| PTONet | A · History encoder | +16.66 | +9.69 | +2.45 | +0.62 |
| PTONet | B · TabPFN uplift | −5.68 | −0.06 | +2.43 | +2.01 |
| PTONet | C · Qwen uplift | +1.17 | +1.44 | +2.30 | −0.52 |
| PTONet | D · Fixed formulas | +0.59 | +4.51 | +0.70 | +0.23 |

At 10% reach, the history encoder added 16.66 buyers per 1,000 SMS on average for PTONet (paired 95% interval +4.02 to +28.68). At 30%, the average gain fell to +2.45. [Component estimates and paired intervals](x5-comparison/components.csv)

## Estimated extra buyers per 1,000 SMS

The first two panels show evaluation yield for all 16 configurations. The next two show the change from each model’s Original at the same reach. For example, a gain of +10 means ten more incremental buyers per 1,000 SMS sent.

![PTONet and CausalPFN evaluation scores and gains for all configurations and four SMS budgets](x5-comparison/figures/ptonet-grid.png)

## Validation and evaluation by SMS reach

Each point is one configuration. Stars mark the best augmented CausalPFN and the highest-ranked challenger on validation. Compare its vertical position with the other points to see how the validation choice performed on evaluation.

![Validation versus evaluation at 10% and 30% reach for CausalPFN and PTONet](x5-comparison/figures/ptonet-selection.png)

## Removing one component

The gain is the full ABCD evaluation score minus the score after dropping the named block. A positive value favors keeping that block when the other three are present.

| Model | Component removed | 10% gain [95% interval] | 30% gain [95% interval] |
| --- | ---: | ---: | ---: |
| CausalPFN | A · History encoder | +14.20 [−24.42, +46.72] | −2.25 [−21.30, +15.42] |
| CausalPFN | B · TabPFN uplift | −5.94 [−38.86, +22.22] | +1.66 [−14.73, +16.57] |
| CausalPFN | C · Qwen uplift | −3.33 [−33.78, +24.95] | −1.52 [−16.41, +13.64] |
| CausalPFN | D · Fixed formulas | +13.40 [−18.90, +44.77] | −5.15 [−21.57, +11.01] |
| PTONet | A · History encoder | +16.92 [−3.15, +35.95] | −3.49 [−14.18, +7.40] |
| PTONet | B · TabPFN uplift | −7.89 [−25.24, +8.68] | +2.12 [−8.15, +12.02] |
| PTONet | C · Qwen uplift | −3.97 [−20.04, +9.61] | +2.78 [−5.81, +11.83] |
| PTONet | D · Fixed formulas | −15.50 [−34.52, +1.57] | −0.66 [−10.85, +9.76] |

## Original study comparison

At 30% SMS reach, validation-selected PTONet with purchase history scored **52.56** incremental buyers per 1,000 messages and original CausalPFN scored **50.61**. The paired difference was **+1.95** (95% interval −14.18 to +16.90, Holm-adjusted p = 1.00). The evidence at this budget leaves the size and direction of the advantage uncertain. [Paired comparisons](retailhero_abcd/comparisons.csv)

Both hosts used 140,027 training customers, 20,004 validation customers, and 40,008 evaluation customers. The reused evaluation cohort is exploratory. The original primary value was incremental buyers per 1,000 SMS at 30% reach. The prespecified secondary reaches were 10% and 20%. The 50% reach was requested after review of the original results and is exploratory.

None of the seven registered comparisons supported a gain at 30% reach.

The run used **8.991 GPU-hours of the 12-hour budget**, including probes and retries. The measured forecast with headroom was 9.74 GPU-hours. Validation selected **PTONet with the history encoder**. Evaluation outcomes were opened after prediction and selection hashes were locked.

## How gains change with reach

For each configuration, subtract its baseline gain at the narrower reach from its baseline gain at the wider reach. Compute that change within each of the same 5,000 customer bootstrap draws. A negative number means the wider budget reduced the advantage, in additional buyers per 1,000 SMS.

| Model and configuration | SMS reach | Gain at narrower reach | Gain at wider reach | Change [paired 95% interval] |
|---|---|---:|---:|---:|
| CausalPFN · History encoder | 10% → 30% | +64.71 | +4.80 | -59.91 [-95.73, -29.06] |
| PTONet · TabPFN uplift + LLM uplift + Fixed formulas | 30% → 50% | +11.69 | +3.87 | -7.81 [-16.84, +1.52] |

The history encoder’s advantage for CausalPFN fell as reach widened from 10% to 30%. For PTONet with both uplift scores and fixed formulas, the 30% to 50% estimate also fell, but the interval includes zero. These follow-up intervals are pointwise across configurations and budget pairs. All comparisons reuse the evaluation cohort. The 50% reach was added after the original evaluation.

[All six budget pairs for each model and configuration](retailhero_abcd/budget-changes.csv) · [Reproduce from the archived bootstrap draws](../experiments/retailhero_abcd/budget_analysis.py)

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

## Five-seed gains at 10% reach

Each panel shows 80 completed fits across 16 configurations and five seeds. Each numbered column subtracts the baseline score for that model and seed. The last column averages the five gains. The registered comparisons above use the original runs. [Per-seed evaluation scores at all four budgets](x5-comparison/five-seed-scores.csv)

![Gains for the five shared seeds](retailhero_abcd/figures/matched_seed_gains_10pct.png)

## Artifacts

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
