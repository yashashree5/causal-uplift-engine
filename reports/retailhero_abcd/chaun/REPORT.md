# X5 RetailHero CHAUN versus CausalPFN

This report covers the 40,008-customer evaluation of CHAUN and the archived CausalPFN policies. [Evaluation metadata](results.json)

## Same inputs at 10% reach

Values are incremental buyers per 1,000 SMS. CHAUN averages 5 fitted policies. Archived CausalPFN contributes one fitted policy per configuration.

| Configuration | CHAUN | Archived CausalPFN | CHAUN minus archived CausalPFN [95% interval] |
| --- | --- | --- | --- |
| Original | 83.86 | 47.01 | +36.85 [+7.73, +66.55] |
| CD | 100.03 | 67.71 | +32.31 [+6.03, +61.65] |
| ABCD | 77.11 | 85.41 | -8.30 [-35.97, +19.85] |

CHAUN led in 8 of 16 core configurations. 0 met the exploratory Holm-adjusted 0.05 threshold. Intervals are pointwise and pair customers across policies.

## Planned comparison with archived original CausalPFN

Validation selected CHAUN CD. Its gain over archived original CausalPFN was **+53.02** [+24.36, +82.95], Holm-adjusted p = 0.0016. The adjustment covers the 4 planned comparisons.

| CHAUN challenger | Reference | Gain | Paired 95% interval | Holm p |
| --- | --- | --- | --- | --- |
| ABCD | CHAUN Original | -6.75 | [-27.57, +13.53] | 1.0000 |
| D | CHAUN Original | -1.83 | [-16.65, +14.40] | 1.0000 |
| ABCD | CHAUN ABC | -8.81 | [-23.15, +6.07] | 0.7121 |
| CD | Archived original CausalPFN | +53.02 | [+24.36, +82.95] | 0.0016 |

## Seed-matched CausalPFN replication

**80 of 80** seed-matched CausalPFN fits are available. **16 of 16** configurations have all 5 seed pairs. Each pair uses the same seed, inputs and evaluation customers.

## Shared Direct LLM benchmark

Frozen Qwen3 8B supplies one customer ranking shared across hosts. Component C supplies a separate LoRA-trained uplift feature to the host model.

| Policy | 10% reach | 20% reach | 30% reach | 50% reach |
| --- | --- | --- | --- | --- |
| Direct LLM | 48.72 | 36.39 | 37.61 | 35.34 |

## CHAUN configuration scores

| Configuration | Validation at 10% | 10% | 20% | 30% | 50% | Seed SD at 10% | Qini | AUUC | Fit minutes (sum) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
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

## Historical PTONet comparison

Archived PTONet A, selected at 30% validation reach, averaged 96.48 incremental buyers per 1,000 SMS at 10% evaluation reach across 3 seeds.

## Methods

The 90 CHAUN fits used 140,027 training, 20,004 validation and 40,008 evaluation customers. Checkpoints maximized validation incremental buyers per 1,000 SMS at 10% reach. Configuration selection averaged validation policy values across seeds and excluded the formula controls. The published intervals condition on the fitted policies and use 5,000 common treatment-stratified customer resamples. The evaluation cohort was examined previously. Fit times include checkpoint replay. Checkpoint ties favor the earliest epoch. Predictions were locked before scoring. The secondary reaches are 20% and 30%. The 50% reach is exploratory. The planned contrasts use two-sided centered bootstrap p-values with the plus-one correction and Holm adjustment.

A adds purchase history, B the TabPFN uplift estimate, C the Qwen uplift estimate, and D four fixed formulas. The model uses nominal IPS. Training used Seeds 1–5. [Seed labels](../../README.md#training-seed-labels)

[Decision table](decision-table.csv) · [Seed scores](seed-policies.csv) · [Seed-matched differences](explicit-seed-host-comparisons.csv) · [Archived ABCD report](../REPORT.md) · [Experiment and reproduction instructions](../../../experiments/retailhero_abcd/README.md#five-seed-chaun-experiment)
