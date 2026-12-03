# Semester 1 results: CausalPFN baseline, TabPFN as Model 1

**TabPFN inside a doubly robust learner ranked customers better than the CausalPFN baseline. Adding purchase history or a language-model score did not measurably help either model.** This page is the presentation version of our semester 1 SMS-targeting study on X5 RetailHero. It covers the baseline, our first model, the two feature augmentations and one model that did not hold up. Every number comes from the [full semester 1 summary](semester-1-summary.md), which also covers the other models we ran.

| | Qini on all 171,843 customers | Gain over the baseline (95% interval) |
|---|---:|---:|
| **Baseline:** CausalPFN | 2.36 | — |
| **Model 1:** TabPFN | 4.31 | **+1.95** (+0.70 to +3.19) |
| Model that did not hold up: PTONet | 3.42 | +1.06 (−0.42 to +2.41) |
| Reference: X Learner with default random forests | 3.85 | +1.49 (+0.09 to +2.82) |

## The task

A retailer can send a promotional SMS to only part of its customers. The customers worth contacting are the ones the SMS persuades: people who buy because of it and would not have bought otherwise. That change in purchase probability is a customer's **uplift**. An uplift model ranks customers from most to least persuadable, and the campaign contacts the top of the ranking.

In X5 RetailHero the SMS was sent at random, so a ranking can be scored afterwards. **Qini** counts the extra buyers per 1,000 customers that the ranking finds beyond contacting customers at random, averaged over every campaign size from 1% to 100%. **Gain** is a model's Qini minus the baseline's on the same customers. A gain whose 95% interval includes zero cannot be told apart from the baseline.

| Customers | Count | Role |
|---|---:|---|
| Out of fold | 131,835 | Five folds: a model is fitted on four and ranks the fifth |
| Test | 40,008 | Held back. Claims about PTONet and CausalPFN were registered before any test outcome was read |
| All | 171,843 | Out of fold and test together, the headline numbers on this page |

Every model receives the same six loyalty fields recorded before the SMS. [Experiment design](../experiments/retailhero_abcd/README.md)

## Baseline: CausalPFN

CausalPFN is a transformer pretrained on synthetic data to estimate causal effects. It needs no training on X5, and its scores do not change with the random seed, so it is fitted once. Its Qini is 2.36 on all customers and 2.96 on the test customers.

![The baseline's extra buyers at every campaign size on the test customers, against sending the SMS at random.](x5-comparison/figures/semester-1-scoring.png)

The solid line counts the extra buyers when the SMS goes to the top of CausalPFN's ranking, and the dashed line when it goes to the same number of customers picked at random.

## Model 1: TabPFN in a doubly robust learner

TabPFN is a transformer pretrained on synthetic tables. We keep its weights frozen and use it inside a doubly robust learner. Two TabPFN models predict each customer's purchase probability, one with the SMS and one without. Those predictions, together with the observed SMS and purchases, give training targets for a gradient-boosted regressor that produces the final ranking. It is fitted with ten seeds, and each customer's rank is averaged over them.

| | Out of fold | Test (95% interval) | All customers (95% interval) |
|---|---:|---:|---:|
| Qini gain over CausalPFN | +1.48 | +3.51 (+0.81 to +6.11) | **+1.95** (+0.70 to +3.19) |
| Extra buyers per 1,000 SMS at 10% reach | +10.4 | +47.0 | **+18.9** (+4.0 to +33.3) |

- **Ahead in every view.** TabPFN was ahead of the baseline out of fold, on test and pooled. Every one of its ten seeds was ahead on test.
- **The lead is not from averaging seeds.** A single TabPFN seed leads by +3.49 on test, almost the same as the ten together (+3.51).
- **It finds more buyers in a small campaign.** Contacting the top 10% of TabPFN's ranking finds about 19 more buyers per 1,000 SMS than CausalPFN's top 10%.

![Extra buyers at every campaign size on the test customers for each model on the six fields.](x5-comparison/figures/semester-1-scoring-models.png)

## Do the augmentations help?

We built two optional feature blocks and added them to both models:

- **A, purchase history (16 features).** A small transformer encoder pretrained on each customer's sequence of baskets. Its embedding of the last basket before the SMS becomes 16 features.
- **C, LLM score (1 feature).** Qwen3 8B fine-tuned with a LoRA adapter on 8,192 reserved customers. It reads a customer's history with and without the SMS, and the difference in predicted purchase probability is the feature.
- **AC** adds both.

Each row is the change in Qini from the same model on the six fields alone.

| Model with added features | Change, out of fold (95% interval) | Change, test (95% interval) | Gain over CausalPFN, all customers (95% interval) |
|---|---:|---:|---:|
| CausalPFN + A | +0.44 | +1.41 (−1.92 to +4.63) | +0.67 (−0.88 to +2.24) |
| CausalPFN + C | +0.14 | −0.27 (−3.13 to +2.43) | +0.04 (−1.28 to +1.33) |
| CausalPFN + AC | +0.43 | +0.22 (−3.02 to +3.49) | +0.38 (−1.23 to +1.95) |
| TabPFN + A | +0.76 (−0.50 to +2.01) | −0.60 (−2.62 to +1.49) | +2.39 (+0.91 to +3.86) |
| TabPFN + C | −0.29 (−0.82 to +0.22) | −0.06 (−0.99 to +0.83) | +1.71 (+0.35 to +3.00) |
| TabPFN + AC | +0.64 (−0.64 to +1.90) | −0.63 (−2.71 to +1.45) | +2.29 (+0.80 to +3.78) |

- **Neither augmentation measurably helped either model.** Every interval for a change from a model's own six-field version includes zero, out of fold and on test.
- **The two groups of customers disagree.** Purchase history raised TabPFN out of fold (+0.76) and lowered it on test (−0.60).
- **TabPFN stays ahead of the baseline whatever it is given.** All four TabPFN versions have a pooled gain over CausalPFN with an interval above zero, from +1.71 to +2.39. The four are not distinguishable from each other.
- **The registered claims about the LLM score were not confirmed.** Adding C to CausalPFN changed test Qini by −0.27 (−3.13 to +2.43).
- **These are first attempts.** The encoder behind A was trained to predict the next basket's spend, not the response to an SMS, and the adapter behind C saw 8,192 customers once. The result says these two features did not help, not that purchase history or a language model cannot.

![Qini change from CausalPFN's six fields when features are added, out of fold and on test.](x5-comparison/figures/semester-1-causalpfn-features.png)

![Qini change from each model's own six fields when features are added to PTONet and to TabPFN, out of fold and on test.](x5-comparison/figures/semester-1-ptonet-tabpfn-features.png)

In both charts the circle is the change out of fold and the triangle the change on test, each with its 95% interval. A feature helps when both marks and their intervals lie to the right of zero.

![TabPFN's extra buyers at every campaign size on the test customers with the six fields and with A, C and AC added.](x5-comparison/figures/semester-1-scoring-tabpfn.png)

## A model that did not hold up: PTONet

PTONet is a multilayer perceptron with a representation shared between the SMS and no-SMS outcomes, trained from scratch on X5 with ten seeds. Before reading any test outcome, we registered the claim that it would beat CausalPFN on test Qini.

| | Out of fold | Test (95% interval) | All customers (95% interval) |
|---|---:|---:|---:|
| Qini gain over CausalPFN | +1.41 | −0.12 (−2.97 to +2.66) | +1.06 (−0.42 to +2.41) |

- **Its lead did not carry over to the test customers.** PTONet led out of fold, but on test it was level with the baseline, and only three of its ten seeds were ahead.
- **The registered claim was not confirmed**, and neither were its two claims about the LLM score.
- **The augmentations did not rescue it.** PTONet's pooled gains with A, C and AC run from +1.29 to +1.45, and every interval includes zero.

We also trained two more networks from scratch, CHAUN and KANITE, with similar results. They are in the [full report](README.md).

## How much weight this can carry

- **TabPFN was chosen after the test results were known.** It has no registered claim, so its result is descriptive and its intervals are not adjusted for the number of models compared. Confirming it needs a claim registered first and tested on new customers.
- **A simple baseline is close.** X Learner with default random forests also scored above CausalPFN (+1.49, +0.09 to +2.82), and TabPFN is not distinguishable from it: +0.46 (−0.59 to +1.56) on pooled Qini. In the CausalPFN authors' own X5 benchmark a classical learner also ranked first. [Benchmark reproduction](baseline_results/x5.md)
- **The test was small for modest gains.** On 40,008 test customers, a single comparison needed a Qini gain of about 3.4 to 3.6 for 80% power. Pooling all customers halves that, but the pooled view was added after the test results were known.
- **One dataset.** Everything here is about X5 RetailHero.

## Takeaways

1. **TabPFN in a doubly robust learner is our strongest model**, +1.95 Qini over CausalPFN on all customers and ahead in all ten seeds on test.
2. **Purchase history and the LLM score did not measurably help** CausalPFN or TabPFN in this first version.
3. **PTONet's out-of-fold lead did not survive the test set**, which is why we hold models to a held-out test.
4. **Next semester:** register a claim about TabPFN before testing it on fresh customers, train the purchase-history encoder on the SMS response itself, and add a second dataset.

## Where to read more

| Question | Where |
|---|---|
| Every model, with X Learner, DA Learner and the LLM score alone | [Full semester 1 summary](semester-1-summary.md) · [Notebook](../notebooks/retailhero_semester_1_summary.ipynb) |
| CHAUN and KANITE as well | [Full report](README.md) |
| TabPFN, CausalPFN and PTONet in detail | [TabPFN](../notebooks/retailhero_tabpfn_vs_causalpfn.ipynb) · [CausalPFN with added features](../notebooks/retailhero_causalpfn_augmented_vs_causalpfn.ipynb) · [PTONet](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) |
