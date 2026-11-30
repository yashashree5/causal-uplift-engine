# X5 RetailHero CHAUN results at 10% SMS reach

Validation selected **CD**. Its five-seed mean was **100.03 incremental buyers per 1,000 SMS** among the top 4,001 of 40,008 evaluation customers. Its paired difference from original CausalPFN was **+53.02** (95% interval +24.36 to +82.95, Holm-adjusted p = 0.0016).

## Four planned comparisons at 10% reach

| CHAUN configuration | Reference | Gain per 1,000 SMS | Paired 95% interval | Holm p |
|---|---|---:|---:|---:|
| ABCD | CHAUN Original | -6.75 | [-27.57, +13.53] | 1.0000 |
| D | CHAUN Original | -1.83 | [-16.65, +14.40] | 1.0000 |
| ABCD | CHAUN ABC | -8.81 | [-23.15, +6.07] | 0.7121 |
| CD | Original CausalPFN | +53.02 | [+24.36, +82.95] | 0.0016 |

## Configuration scores

Each reach uses the same customer ranking within a fit. Values are incremental buyers per 1,000 SMS, averaged over seeds. The SD measures variation between the five fitted policies.

| Configuration | Validation at 10% | 10% | 20% | 30% | 50% | SD at 10% | Qini | AUUC | Fit min¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 119.19 | 83.86 | 67.48 | 54.24 | 43.26 | 8.72 | 0.01003 | 0.01551 | 5.0 |
| A | 104.92 | 80.06 | 63.28 | 54.04 | 43.10 | 7.37 | 0.00896 | 0.01365 | 4.4 |
| B | 114.25 | 83.51 | 69.04 | 51.50 | 43.99 | 20.40 | 0.00996 | 0.01547 | 5.8 |
| C | 117.72 | 98.07 | 72.12 | 56.88 | 45.17 | 7.40 | 0.01199 | 0.01852 | 6.0 |
| D | 115.28 | 82.02 | 56.72 | 52.83 | 43.74 | 5.10 | 0.00891 | 0.01390 | 5.7 |
| AB | 109.14 | 80.08 | 55.85 | 53.40 | 42.79 | 4.60 | 0.00865 | 0.01318 | 4.3 |
| AC | 109.98 | 83.67 | 57.02 | 47.94 | 41.83 | 13.70 | 0.00734 | 0.01115 | 4.5 |
| AD | 116.86 | 80.98 | 57.48 | 46.82 | 42.29 | 17.98 | 0.00836 | 0.01278 | 4.2 |
| BC | 117.41 | 97.04 | 68.13 | 54.97 | 44.21 | 9.79 | 0.01108 | 0.01697 | 5.2 |
| BD | 122.03 | 80.42 | 60.54 | 51.71 | 43.27 | 11.38 | 0.00931 | 0.01440 | 4.8 |
| CD | 126.25 | 100.03 | 75.23 | 60.72 | 43.38 | 10.50 | 0.01241 | 0.01909 | 4.3 |
| ABC | 117.61 | 85.92 | 65.99 | 57.47 | 44.57 | 11.02 | 0.00984 | 0.01496 | 4.3 |
| ABD | 112.42 | 72.55 | 59.38 | 51.65 | 43.04 | 14.28 | 0.00829 | 0.01260 | 3.0 |
| ACD | 112.71 | 73.62 | 62.29 | 54.15 | 43.88 | 12.67 | 0.01059 | 0.01625 | 2.6 |
| BCD | 117.99 | 89.04 | 60.53 | 54.86 | 43.29 | 13.16 | 0.01040 | 0.01595 | 3.5 |
| ABCD | 114.90 | 77.11 | 61.53 | 52.13 | 45.44 | 15.17 | 0.01076 | 0.01657 | 3.2 |
| D_random | 119.21 | 83.17 | 69.49 | 56.76 | 42.87 | 5.50 | 0.01097 | 0.01693 | 5.7 |
| D_shuffled | 114.68 | 94.86 | 68.04 | 55.83 | 44.32 | 10.88 | 0.01128 | 0.01740 | 3.2 |

¹ Summed elapsed fit times across the five seeds for each configuration, including checkpoint replay. Concurrent fits overlap in wall time.

## Comparison with the original ABCD report

| Policy | Training seeds | Checkpoint or policy selection | Evaluation at 10% |
|---|---:|---|---:|
| CHAUN CD | 5 | Validation at 10% | 100.03 |
| Archived PTONet A | 3 | Validation at 30% | 96.48 |
| Archived original CausalPFN | 1 | Fixed seed 82718 | 47.01 |

## Methods

All 90 fits used the original X5 split (140,027 training, 20,004 validation, 40,008 evaluation) and frozen ABCD inputs. A is the purchase-history encoder, B the TabPFN uplift estimate, C the Qwen3 8B uplift estimate, and D the four fixed formulas. The two controls use random formulas or shuffled D features. The local CHAUN implementation uses nominal IPS. The five seeds were 82718, 20261123, 20261124, 20261125, 20261126.

Checkpoints maximized validation value at 10% with ties going to the earliest epoch. Configuration selection used mean validation value across seeds and excluded the two controls. Predictions were locked before scoring. The 20% and 30% reaches are secondary, and 50% is exploratory. All results use a previously examined evaluation cohort.

Intervals use 5,000 common treatment-stratified customer bootstrap samples, conditional on the fitted policies. The four primary contrasts use two-sided centered bootstrap p-values with the plus-one correction and Holm adjustment. Seed variability is reported separately.

[Full grid and paired gains](decision-table.csv) · [Seed scores and arm counts](seed-policies.csv) · [Primary comparisons](comparisons.csv) · [Original ABCD report](../REPORT.md)

## Reproducing the run

Run the command below from the causal-uplift-engine project with the archived X5 inputs. The runner verifies completed fits on resume and saves new checkpoints under `outputs/retailhero_chaun/models`. Append `--pilot` for Original at seed 82718.

```powershell
../hillstrom-causalpfn/.venv-paper/Scripts/python.exe -B -u experiments/retailhero_abcd/chaun.py
```
