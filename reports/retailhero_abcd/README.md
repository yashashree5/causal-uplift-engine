# X5 RetailHero experiment archive

The four reports are organized by model. [Four-model summary](../README.md) · [CausalPFN vs PTONet](../x5-causalpfn-vs-ptonet.md) · [CausalPFN vs CHAUN](../x5-causalpfn-vs-chaun.md) · [CausalPFN vs KANITE](../x5-causalpfn-vs-kanite.md)

This archive contains the configuration tables, notebooks, and reproducibility records behind those reports. [CHAUN comparison notebook](../../notebooks/retailhero_chaun_vs_causalpfn.ipynb)

Explore the configuration scores, budget profiles and paired comparisons in the [ABCD results notebook](../../notebooks/retailhero_ptonet_vs_causalpfn.ipynb).

A frozen Qwen3 8B estimates the SMS effect directly from each customer's purchase history. The follow-up evaluates its ranking alongside the baseline and all four components for both PTONet and CausalPFN. [Standalone LLM comparison](DIRECT_LLM.md)

At 30% reach, PTONet with all four components gained an estimated **8.19 incremental buyers per 1,000 SMS** over baseline PTONet. CausalPFN with the same components gained **0.41** over baseline CausalPFN. Both paired 95% intervals include zero. Across all seven prespecified comparisons, none established a gain after the Holm correction. [Registered comparisons and full report](../x5-causalpfn-vs-ptonet.md)

| Model at 30% reach | Baseline score | Full-model score | Full-model gain | Paired 95% interval for gain | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|
| PTONet | 46.96 | 55.16 | +8.19 | [−2.06, +18.62] | 0.8594 |
| CausalPFN | 50.61 | 51.02 | +0.41 | [−19.08, +18.07] | 1.0000 |

## Gains across SMS budgets

![Gain over each model’s baseline at four budgets](figures/budget_gains.png)

[Component contributions and paired changes in gain](../x5-causalpfn-vs-ptonet.md#what-each-component-contributes-at-each-sms-budget) · [All budget-pair estimates](budget-changes.csv)

## Reading the scores

**Reach** is the fraction of evaluation customers a model would target. At 30% reach it ranks all 40,008 customers and selects the top 30%. Within this selected group, we subtract the no-SMS purchase rate from the SMS purchase rate and multiply by 1,000. A score of 55.16 means an estimated 55 additional buyers per 1,000 SMS sent. The score measures the *rate* of additional purchases, so a narrower budget can have a higher score while targeting fewer people. Gains are calculated before rounding the displayed scores. [Decision table](decision-table.csv)

The study used 140,027 training customers and 20,004 validation customers. Evaluation reused a cohort from earlier work, so the findings are exploratory. The primary budget was 30%. The 10% and 20% budgets were prespecified secondary analyses. The 50% budget was added after reviewing the original results, using the same locked rankings. PTONet scores average the policy values from three seeds. Gains use 5,000 paired bootstrap samples stratified by treatment arm. [Evaluation metadata](results.json)

## Configurations

Both models start with the same six pre-SMS customer fields. Each can use any subset of four components, giving 16 configurations including the baseline and the full configuration.

| Component | What it supplies |
|---|---|
| Baseline | The original six pre-SMS loyalty fields. |
| History encoder | A 16-number embedding from an encoder trained on purchase sequences. |
| TabPFN uplift | One uplift score from a doubly robust learner using tabular purchase-probability models. |
| LLM uplift | One uplift score from Qwen3 8B with LoRA, computed from its predictions under SMS and no SMS. |
| Fixed formulas | Four fixed numerical formulas from an earlier Qwen run. Each customer's formula values are calculated directly from the input fields. |

The earlier Qwen run repeated the four worked examples in its prompt. This component therefore tests the usefulness of those fixed features. Independent formula discovery remains an open question.

The gains chart compares the baseline, full configuration and highest-scoring core configuration at each budget. Choosing the highest observed score on the evaluation cohort makes that result optimistic. Its interval is pointwise and does not adjust for selecting the winner. Validation selected PTONet with the history encoder before evaluation. [Absolute scores (table)](decision-table.csv) · [Gains and pointwise intervals](figures/full_model_gains.png)

## Files for review

| File | What to check |
|---|---|
| [Full report](../x5-causalpfn-vs-ptonet.md) | Registered comparisons, component removals, standalone uplift scores, costs and interpretation. |
| [Decision table](decision-table.csv) | Archived scores from the original evaluation. The report presents 16 configurations per model across four budgets. Each row includes the absolute score and the gain versus that model’s baseline. |
| [Paired comparisons](comparisons.csv) | 220 comparisons with estimates, paired uncertainty and comparison family. |
| [Factorial effects](factorial-effects.csv) | 32 average effects, each computed across eight matched configuration pairs. |
| [Per-seed policies](seed-policies.csv) | 296 rows with treatment-arm counts, purchase counts, Qini and AUUC. Includes the two standalone policies. |
| [Evaluation metadata](results.json) | Selection, cohort counts, label and prediction-lock digests, bootstrap settings and all seven registered results. |
| [Measured compute](compute.json) and [budget plan](budget.json) | Measured total of 8.991 GPU-hours and the prospective budget. Shared feature costs are charged once. |
| [Development validation](VALIDATION.md) and [validation metadata](validation.json) | Early fixed-formula results, distinct from the full evaluation. |

These files support review of the aggregate outcomes. Reproducing scores from individual customers requires the separately provisioned X5 cohorts, locked rankings and model artifacts. The configuration builders are available at the pinned review commit. [Configuration source and usage](https://github.com/yashashree5/causal-uplift-engine/tree/37227369dfc7d1bbd68c79eeb46b92e9b81e2fea/experiments/retailhero_abcd)

## How the results were calculated

The original evaluator ranks customers, calculates each seed’s targeting score, and uses the same 5,000 customer resamples for every policy. Its source matches the SHA-256 recorded when the predictions were locked. The 50% extension applies that evaluator to the same rankings and checks that every earlier score and bootstrap draw is preserved. [Historical evaluator](source/evaluate.py.txt) · [50% extension](source/add_top50.py.txt)

The report script summarizes the measured compute. The plotting snapshot preserves the original study charts. The results notebook generates the updated figures. These source snapshots preserve the exact Python used in the study. [Report and compute source](source/publish.py.txt) · [Chart source](source/plot_results.py.txt)
