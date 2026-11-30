# X5 RetailHero · Four-model summary

## Five-seed results

All **320 fits** completed. Among the validation-selected policies, CHAUN CD had the highest five-seed evaluation yield at **10% SMS reach** (**100.03 incremental buyers per 1,000 SMS**). At **30% reach**, CausalPFN D had the highest point estimate (**56.05**). All six pairwise 95% intervals include zero. [Fit coverage, hardware and time](#fit-coverage-hardware-and-time) · [Four-model notebook](../notebooks/retailhero_four_model_summary.ipynb)

| Policy | 10% choice | 10% validation | 10% evaluation | 30% choice | 30% validation | 30% evaluation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CausalPFN · Baseline | Original | 119.66 | 46.58 | Original | 53.59 | 50.38 |
| CausalPFN · Best augmented | B | 116.10 | 69.48 | D | 81.66 | 56.05 |
| PTONet | BD | 104.62 | 75.45 | AB | 72.33 | 51.44 |
| CHAUN | CD | 126.25 | 100.03 | Original | 65.93 | 54.24 |
| KANITE | BC | 108.59 | 76.36 | AB | 72.92 | 47.33 |

Each configuration was ranked by its mean validation yield across the five seeds at the specified reach. CausalPFN Baseline uses the six original fields. Its augmented policy is selected among the 15 configurations with added features. Each challenger is selected among all 16. Evaluation yields average the five seed-specific policies on the same 40,008 customers. At 10% reach each policy contacts 4,001 customers, and at 30% it contacts 12,002.

| Comparison and detailed report | 10% gain vs augmented CausalPFN [95% interval] | 30% gain vs augmented CausalPFN [95% interval] |
| --- | ---: | ---: |
| [CausalPFN vs PTONet](x5-causalpfn-vs-ptonet.md) | +5.97 [−24.19, +34.49] | −4.61 [−20.02, +9.80] |
| [CausalPFN vs CHAUN](x5-causalpfn-vs-chaun.md) | +30.55 [−0.002, +59.89] | −1.82 [−16.22, +12.71] |
| [CausalPFN vs KANITE](x5-causalpfn-vs-kanite.md) | +6.88 [−23.75, +35.73] | −8.73 [−24.49, +6.44] |

The paired, pointwise intervals use the same 5,000 treatment-stratified customer bootstrap draws across all seeds and models and condition on their fitted rankings. The evaluation cohort had been examined previously. [Five-seed selections and comparisons](x5-comparison/five-seed-selected.csv)

## Fit coverage, hardware and time

All four models completed the same five seeds (`82718`, `20261123`, `20261124`, `20261125`, `20261126`) for each of 16 configurations. The configurations were **Original**, A, B, C, D, AB, AC, AD, BC, BD, CD, ABC, ABD, ACD, BCD, and ABCD. Each fit used 140,027 training customers and 20,004 validation customers. [ABCD feature definitions](#how-the-abcd-methods-use-purchase-history)

| Model | Device | Configurations | Seeds per configuration | Fits | Summed fit time | Median seconds per fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CausalPFN | GPU | 16 | 5 | 80 | 5 h 38 m 35 s | 271.00 |
| PTONet | CPU | 16 | 5 | 80 | 39 m 13 s | 28.32 |
| CHAUN | CPU | 16 | 5 | 80 | 1 h 10 m 41 s | 45.69 |
| KANITE | GPU | 16 | 5 | 80 | 1 m 03 s | 0.72 |
| **Total** |  |  |  | **320** | **7 h 29 m 31 s** |  |

The workstation used an **NVIDIA GeForce RTX 4080 SUPER** (16 GB VRAM) and an **Intel Core i9-14900K**. The recorded software environment was Windows 10 (build 19045), Python 3.10.19, PyTorch 2.3.1+cu121 and CUDA 12.1. CausalPFN used the GPU for its pretrained estimator, and KANITE used it for spline-network training and scoring. PTONet and CHAUN ran on CPU. [Run environment and verified study hashes](x5-comparison/five-seed-environment.json)

Time is the sum of the recorded wall-clock seconds for each completed host fit, including validation and scoring as recorded by its runner. Parallel jobs can overlap. For CausalPFN, the runner recorded **2.067 hours** preparing the in-context fits and **3.571 hours** on inference. CausalPFN scores each validation and evaluation customer against the training context. PTONet and CHAUN score prepared tabular features directly. KANITE prepares its spline inputs once per configuration before starting the five fit timers. CHAUN and KANITE include checkpoint replay. The sum counts each completed fit once, including previously fitted policies reused in the matched study. Shared ABCD feature construction, retries, the two CHAUN formula controls and bootstrap analysis are outside this total. [Per-fit times, validation and evaluation scores](x5-comparison/five-seed-fits.csv) · [Shared feature costs](retailhero_abcd/compute.json) · [Reproduce the five-seed report](../experiments/retailhero_abcd/five_seed_report.py)

### Shared Qwen costs

The 7 h 29 m 31 s above covers the 320 causal-model fits and their scoring. The two Qwen3 8B measurements have separate scopes.

| Qwen3 8B workload | Recorded GPU time | What the run produced |
|---|---:|---|
| Component C | 7.51 GPU-hours | LoRA adapters and a cached uplift score from purchase forecasts under SMS and no SMS. All four models reuse this feature whenever C appears in a configuration. |
| Direct Qwen benchmark | 59.63 GPU-minutes | A standalone ranking from one frozen-model prompt per evaluation customer (40,008 prompts). This timing covers prompt preparation, tokenization and forward passes. |

When reproducing a configuration from scratch, count the builds for its required features once. The selected 10% CHAUN CD and KANITE BC policies both reuse the same C scores. At 30%, all four selected policies use inputs available without C. D evaluates fixed formulas on CPU. [Feature-build ledger](retailhero_abcd/compute.json) · [Direct Qwen timing](retailhero_abcd/direct-llm-run.json)

## Original study results at 10% and 30% reach

The following tables preserve the earlier comparison using one CausalPFN seed, three seeds each for PTONet and KANITE, and five CHAUN seeds.

CausalPFN Baseline uses the six original features. At each reach, select the best augmented CausalPFN from the 15 configurations with added features. PTONet, CHAUN and KANITE each select from all 16 configurations. Selection uses 20,004 validation customers. Evaluation uses a separate cohort of 40,008 customers, with 4,001 contacted at 10% reach and 12,002 at 30%. Scores are 1,000 times the difference in purchase rates between the randomized SMS and no-SMS arms among the customers each policy selects. Higher is better.

| Policy (validation rule) | 10% choice | 10% validation | 10% evaluation | 30% choice | 30% validation | 30% evaluation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CausalPFN · Baseline | Original | 119.87 | 47.01 | Original | 53.42 | 50.61 |
| CausalPFN · Best augmented | B | 117.08 | 68.71 | D | 80.68 | 56.39 |
| PTONet | BD | 111.47 | 75.12 | A | 73.57 | 52.56 |
| CHAUN | CD | 126.25 | 100.03 | Original | 65.93 | 54.24 |
| KANITE | ABD | 105.48 | 81.74 | ABD | 72.92 | 55.01 |

**B was the best augmented CausalPFN at 10% reach, and D at 30%.** On evaluation, B scored 21.71 buyers per 1,000 SMS above Baseline at 10%, and D scored 5.79 above Baseline at 30%. [Baseline customer-split audit](x5-causalpfn-vs-ptonet.md#why-the-causalpfn-baseline-changed-rank) · [All 128 validation scores](x5-comparison/validation.csv) · [Selected policies and paired intervals](x5-comparison/selected.csv)

## Original pairwise comparisons and notebooks

Each difference below is the challenger’s evaluation score minus the best augmented CausalPFN’s evaluation score at the same reach (B at 10%, D at 30%). All six paired, pointwise 95% intervals include zero.

| Report | Executed notebook | 10% gain vs CausalPFN B [95% interval] | 30% gain vs CausalPFN D [95% interval] |
| --- | ---: | ---: | ---: |
| [CausalPFN vs PTONet](x5-causalpfn-vs-ptonet.md) | [Executed notebook](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) | +6.41 [−24.68, +35.73] | −3.83 [−19.60, +11.62] |
| [CausalPFN vs CHAUN](x5-causalpfn-vs-chaun.md) | [Executed notebook](../notebooks/retailhero_chaun_vs_causalpfn.ipynb) | +31.31 [−0.32, +59.66] | −2.16 [−16.19, +12.55] |
| [CausalPFN vs KANITE](x5-causalpfn-vs-kanite.md) | [Executed notebook](../notebooks/retailhero_kanite_vs_causalpfn.ipynb) | +13.03 [−19.43, +42.99] | −1.38 [−17.43, +14.91] |

## How the ABCD methods use purchase history

Every model receives the same six pre-SMS loyalty summaries in **Original**. Each letter adds a feature block. The 16 configurations cover Original and all 15 combinations, up to 28 columns for ABCD.

| Block | Added columns | What the model receives |
|---|---:|---|
| A · History encoder | 16 | A representation of up to 32 chronological shopping baskets. A decoder learns to predict the next basket’s spend decile on training customers. Its final observed basket embedding becomes the feature vector. |
| B · TabPFN uplift | 1 | A doubly robust uplift estimate. Separate frozen TabPFN-3.5 models estimate purchase probability in each SMS arm, then a gradient boosting regressor learns the cross-fitted treatment-effect target. |
| C · Qwen uplift | 1 | A Qwen3 8B LoRA adapter learns from observed purchases. Given the same customer history, it forecasts purchase with and without SMS. Their difference is the feature. |
| D · Fixed formulas | 4 | Four arithmetic features of redemption, express activity and points. Qwen3 8B proposed the expressions once. The same formulas run for every customer. |

For example, KANITE ABD receives the basket embedding, tabular uplift estimate and four formulas alongside its six original inputs. The hosts share the feature construction. Supervised blocks B and C use out-of-fold scores for training customers. [Feature protocol and exact formulas](../experiments/retailhero_abcd/PROTOCOL.md)

## Original policies across four contact budgets

Each row keeps its configuration fixed across all four budgets. This lets readers distinguish a change in the customers contacted from a change in the chosen configuration.

| Selected policy | 10% | 20% | 30% | 50% |
| --- | ---: | ---: | ---: | ---: |
| CausalPFN Baseline | 47.01 | 45.74 | 50.61 | 37.28 |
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

The original planned comparisons used CausalPFN Baseline. PTONet A gained +1.95 at 30%, CHAUN CD gained +53.02 at 10%, and KANITE ABD gained +4.40 at 30%. Each pairwise report retains the corresponding adjusted inference. [PTONet contrasts](retailhero_abcd/comparisons.csv) · [CHAUN contrasts](retailhero_abcd/chaun/comparisons.csv) · [KANITE contrasts](retailhero_abcd/kanite/primary.csv) · [Reproduce the two-budget selection and paired intervals](../experiments/retailhero_abcd/reach_selection.py)
