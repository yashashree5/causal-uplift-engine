# Semester 1 summary: CausalPFN, PTONet and TabPFN with added features, and two classical learners

**Adding purchase history or a language-model score did not measurably improve CausalPFN, PTONet or TabPFN, and TabPFN and X Learner scored above CausalPFN on all customers pooled.** This is the semester 1 summary of our SMS-targeting study on the X5 RetailHero dataset. The baseline is CausalPFN, a pretrained causal transformer, given six loyalty fields per customer. We compared it with three variants of itself that receive extra features, with PTONet and TabPFN on the six fields and with the same extra features, and with X Learner and DA Learner on the six fields.

- **CausalPFN against its variants.** On all 171,843 customers the three variants changed Qini by +0.04 to +0.67, against a baseline Qini of 2.36. Every 95% interval includes zero.
- **CausalPFN against PTONet and TabPFN.** With the six fields, TabPFN gained +1.95 (+0.70 to +3.19) Qini over the baseline and PTONet +1.06 (−0.42 to +2.41). Given the extra features, neither model changed by an amount these customers can show.
- **CausalPFN against X Learner and DA Learner.** X Learner gained +1.49 (+0.09 to +2.82) and DA Learner +1.16 (−0.07 to +2.39). Both are random-forest learners with default settings.
- **The language model on its own.** Ranking customers by the Qwen3 8B score alone, with no other model, changed Qini by −0.21 (−1.94 to +1.51) against the baseline on all customers. The interval includes zero.
- **How firm this is.** With the six fields, the pooled intervals are above zero for TabPFN and X Learner and include zero for PTONet and DA Learner. On the 40,008 test customers, only TabPFN Original had a Qini interval above zero among the six-field comparisons. For an individual comparison, the estimated gain needed for 80% power was 3.4 to 3.6 Qini. The baseline scored 2.96. The pooled comparison was chosen after the test results were known, and TabPFN, X Learner and DA Learner were added after them. These results describe this dataset. They are not confirmed findings.
- **A check with CUPED.** Removing the part of the purchase outcome that pre-SMS data predicts made the pooled Qini intervals 8% to 12% narrower. PTONet's and DA Learner's pooled intervals then lie above zero. The added features still show no measurable change, and none of the eight registered comparisons clears zero on test. The check was added after the results were known.

The full study also covers two more models, CHAUN and KANITE. [Full report](README.md)

## The question

A retailer can send a promotional SMS to only part of its customers. The customers worth contacting are the ones the SMS persuades: people who buy because of it and would not have bought otherwise. That change in purchase probability is a customer's **uplift**. It cannot be observed for one person, because each customer either received the SMS or did not.

An uplift model ranks customers from most to least persuadable, and the campaign contacts the top of the ranking. In X5 RetailHero the SMS was sent at random, so a ranking can be scored afterwards: among the top-ranked customers, compare the purchase rate of those who received the SMS with the rate of those who did not.

CausalPFN is a transformer pretrained on synthetic data to estimate causal effects. It needs no training on the dataset at hand. We asked two things about it:

1. Does it improve when it is given more information about each customer?
2. How does it compare with other uplift models on the same customers?

## Data and design

| Customers | Count | Role |
|---|---:|---|
| Reserved | 8,192 | Train the language-model adapter behind feature C. Never scored. |
| Out of fold | 131,835 | Five folds. A model is fitted on four folds and ranks the fifth, so every customer is ranked by a model that did not see their outcome. |
| Test | 40,008 | Held back for eight claims that were registered before any test outcome was read. |
| All | 171,843 | Out of fold and test together. This pooled view was added after the test results were known. |

- **Every model sees the same columns.** A difference between two models with the same configuration is not a difference in features.
- **Ten seeds for four models, one fit for CausalPFN.** PTONet, TabPFN, X Learner and DA Learner are each fitted with the same ten seeds, and a customer's rank is averaged over the ten fits. CausalPFN is fitted once. The reason is given under "What is compared".
- **Three feature configurations beside Original.** Original is six loyalty fields recorded before the SMS. **A** adds 16 purchase-history features from a small transformer trained on each customer's baskets. **C** adds one feature, an uplift score from the Qwen3 8B language model, fine-tuned with a LoRA adapter on the 8,192 reserved customers. **AC** adds both.

[Experiment design](../experiments/retailhero_abcd/README.md) · [How the features are built](README.md#the-four-feature-configurations)

## What is compared

| Policy | What it is | Fits |
|---|---|---|
| **CausalPFN Original** (baseline) | Transformer pretrained on synthetic causal data, used without training on this dataset. Six loyalty fields. | 1 |
| CausalPFN + A | The baseline with 16 purchase-history features added | 1 |
| CausalPFN + C | The baseline with the Qwen3 8B uplift score added | 1 |
| CausalPFN + AC | The baseline with both added, 23 columns | 1 |
| PTONet | Multilayer perceptron with a shared representation, trained on this dataset. Six loyalty fields. | 10 seeds |
| PTONet + A, + C, + AC | PTONet with the same added features as CausalPFN | 10 seeds each |
| TabPFN | Frozen TabPFN purchase models supply predictions for a doubly robust learner. A gradient-boosted regressor trained on X5 ranks customers using six loyalty fields. | 10 seeds |
| TabPFN + A, + C, + AC | TabPFN with the same added features as CausalPFN | 10 seeds each |
| X Learner | Meta-learner on random forests with default settings. Six loyalty fields. | 10 seeds |
| DA Learner | Meta-learner on random forests with default settings. Six loyalty fields. | 10 seeds |
| Qwen3 8B score C alone | The fine-tuned language model's uplift score, the same number as feature C, used directly as the ranking with no other model | 1 |

X Learner and DA Learner are comparison methods from the CausalPFN paper, run here with its authors' code.

**Why CausalPFN is fitted once and the other models ten times.** CausalPFN is pretrained and is not trained on this dataset, so its weights are the same in every fit. When it is given more customers than its context holds, it keeps the ones most similar to the customers it is scoring, found by a nearest-neighbour search on a first rough estimate of each customer's uplift. Nothing in a fit depends on the study's seed. We checked this: three CausalPFN fits with different seeds gave identical scores, so there is nothing to average. [CausalPFN seed check](x5-comparison/stable-causalpfn-seeds.csv)

The other models do change with the seed. PTONet starts from random weights, X Learner and DA Learner grow random forests, and TabPFN's seed sets how its training customers are split and the model's own random draws. One fit of these is partly luck, so each is fitted with the same ten seeds and a customer's rank is averaged over the ten. The section "How much weight the results can carry" shows that this averaging is not what puts them ahead of the baseline.

## How a ranking is scored

- **Yield at 10% reach.** Contact the top 10% of the ranking. The yield is the purchase rate among those who received the SMS minus the rate among those who did not, per 1,000 SMS. It counts the extra buyers the campaign creates. The baseline's 10% yield is 71.9 on all customers.
- **Yield at 30% reach.** The same for the top 30% of the ranking. Two charts below show it beside the 10% yield as a second campaign size.
- **Qini.** The same idea averaged over every campaign size from 1% to 100%: the extra buyers per 1,000 customers that the ranking finds beyond contacting customers at random. Qini is the main measure. The baseline's Qini is 2.36 on all customers, 2.18 out of fold and 2.96 on test.
- **Gain.** A policy's value minus CausalPFN Original's value on the same customers. Every result below is a gain.
- **95% interval.** From 5,000 bootstrap resamples of the customers and, for Qini, of the training seeds as well. An interval that includes zero means these customers cannot tell the two rankings apart.

![The baseline's extra buyers at every campaign size on the test customers, against sending the SMS at random.](x5-comparison/figures/semester-1-scoring.png)

**How to read the chart.** The solid line counts the extra buyers when the SMS goes to the top of the baseline's ranking, and the dashed line when it goes to the same number of customers picked at random. A better ranking lifts the solid line further above the dashed one.

## Results at a glance

Each row is a policy's gain over CausalPFN Original. A row with + A, + C or + AC is that model given the added features. The headline column is Qini on all customers.

| Policy | Qini gain, out of fold | Qini gain, test (95% interval) | Qini gain, all customers (95% interval) | 10% yield gain, all customers (95% interval) |
|---|---:|---:|---:|---:|
| CausalPFN + A (purchase history) | +0.44 | +1.41 (−1.92 to +4.63) | **+0.67** (−0.88 to +2.24) | −6.2 (−23.2 to +10.4) |
| CausalPFN + C (LLM score) | +0.14 | −0.27 (−3.13 to +2.43) | **+0.04** (−1.28 to +1.33) | +6.1 (−9.4 to +20.2) |
| CausalPFN + AC (both) | +0.43 | +0.22 (−3.02 to +3.49) | **+0.38** (−1.23 to +1.95) | −4.2 (−22.3 to +11.8) |
| PTONet | +1.41 | −0.12 (−2.97 to +2.66) | **+1.06** (−0.42 to +2.41) | +11.5 (−4.4 to +26.3) |
| PTONet + A (purchase history) | +1.05 | +2.27 (−1.10 to +5.41) | **+1.34** (−0.27 to +2.78) | +10.1 (−6.0 to +25.6) |
| PTONet + C (LLM score) | +1.63 | +0.87 (−2.20 to +3.63) | **+1.45** (−0.04 to +2.79) | +13.9 (−2.0 to +28.6) |
| PTONet + AC (both) | +1.03 | +2.16 (−1.27 to +5.25) | **+1.29** (−0.31 to +2.81) | +20.0 (+3.2 to +34.8) |
| TabPFN | +1.48 | +3.51 (+0.81 to +6.11) | **+1.95** (+0.70 to +3.19) | +18.9 (+4.0 to +33.3) |
| TabPFN + A (purchase history) | +2.23 | +2.90 (−0.29 to +5.98) | **+2.39** (+0.91 to +3.86) | +14.4 (−1.3 to +29.9) |
| TabPFN + C (LLM score) | +1.18 | +3.44 (+0.65 to +6.17) | **+1.71** (+0.35 to +3.00) | +15.2 (+0.0 to +29.3) |
| TabPFN + AC (both) | +2.12 | +2.88 (−0.32 to +6.00) | **+2.29** (+0.80 to +3.78) | +16.6 (+0.6 to +32.2) |
| X Learner | +1.45 | +1.61 (−1.31 to +4.40) | **+1.49** (+0.09 to +2.82) | +15.1 (−1.8 to +28.8) |
| DA Learner | +0.80 | +2.35 (−0.34 to +4.93) | **+1.16** (−0.07 to +2.39) | +11.1 (−4.4 to +24.5) |
| Qwen3 8B score C alone | −0.44 | +0.58 (−3.06 to +4.22) | **−0.21** (−1.94 to +1.51) | −9.4 (−28.8 to +7.9) |

The last row is the language model's score used on its own. It is not in the chart below and has its own section.

[Pooled results](x5-comparison/stable-pooled-versus-causalpfn.csv) · [Added models, pooled](x5-comparison/stable-added-pooled-versus-causalpfn.csv) · [Test results](x5-comparison/stable-test-scores.csv)

![Gain of each policy over CausalPFN Original at 10% reach and on Qini, on all 171,843 customers, with each stage's own gain.](x5-comparison/figures/semester-1-pooled-gains.png)

**How to read the chart.** The filled mark is the gain on all customers with its 95% interval. The hollow circle is the out-of-fold gain and the hollow triangle the test gain. A policy is ahead of the baseline when its interval lies to the right of the dashed line.

## CausalPFN against its own variants

Does CausalPFN rank customers better with more information about each one?

| Policy | Qini gain, out of fold | Qini gain, test (95% interval) | Qini gain, all customers (95% interval) | 10% yield gain, all customers (95% interval) |
|---|---:|---:|---:|---:|
| CausalPFN + A (purchase history) | +0.44 | +1.41 (−1.92 to +4.63) | **+0.67** (−0.88 to +2.24) | −6.2 (−23.2 to +10.4) |
| CausalPFN + C (LLM score) | +0.14 | −0.27 (−3.13 to +2.43) | **+0.04** (−1.28 to +1.33) | +6.1 (−9.4 to +20.2) |
| CausalPFN + AC (both) | +0.43 | +0.22 (−3.02 to +3.49) | **+0.38** (−1.23 to +1.95) | −4.2 (−22.3 to +11.8) |

- **No variant is distinguishable from the baseline.** The largest pooled change came from purchase history, +0.67 (−0.88 to +2.24) Qini, and the smallest from the LLM score, +0.04 (−1.28 to +1.33). All three intervals include zero, and so do the intervals out of fold and on test.
- **The top of the ranking did not improve either.** At 10% reach the pooled yield changed by −6.2 buyers per 1,000 SMS for purchase history, +6.1 for the LLM score and −4.2 for both together, and every interval includes zero.
- **CausalPFN keeps the six Original fields.** An addition was adopted only if its out-of-fold gain was above zero after adjusting for the three additions tried. None qualified.
- **The two registered claims about the LLM score were not confirmed.** On the test customers, adding C to Original changed Qini by −0.27 (−3.13 to +2.43), and adding C on top of purchase history changed it by −1.19 (−3.83 to +1.54).
- **Both additions are small experiments.** The purchase-history encoder was trained to predict the size of the next basket, not the response to an SMS, and the LLM adapter saw 8,192 customers once. The result says these two features did not help. It does not say purchase history or a language model cannot.

[CausalPFN variants notebook](../notebooks/retailhero_causalpfn_augmented_vs_causalpfn.ipynb) · [Registered claims](x5-comparison/stable-test-claims.csv)

![Qini change from CausalPFN Original when features are added, out of fold and on test.](x5-comparison/figures/semester-1-causalpfn-features.png)

**How to read the chart.** The circle is the change out of fold and the triangle the change on test, each with its 95% interval. A feature helps when both marks and their intervals lie to the right of zero.

**CausalPFN's four rankings on the test customers.** The chart below draws the scoring picture from the start of this report for CausalPFN with each feature set. It shows the 40,008 test customers only, where CausalPFN's Qini was 2.96 with the six fields, 4.37 with A, 2.70 with C and 3.18 with AC. The largest change on test came with A, +1.41 (−1.92 to +4.63), against +0.44 out of fold. Every interval of a change includes zero in both groups of customers.

![CausalPFN's extra buyers at every campaign size on the test customers with the six Original fields and with A, C and AC added.](x5-comparison/figures/semester-1-scoring-causalpfn.png)

**How to read the chart.** Each panel is one ranking, drawn like the scoring picture at the start of this report. The coloured line is the ranking, the dashed line is the SMS sent at random, and the grey line repeats CausalPFN Original for comparison. The shaded gap between the coloured and dashed lines, averaged over every campaign size, is the Qini in the panel's title. All lines end at the same point, because a 100% campaign contacts every customer whatever the ranking.

## CausalPFN against PTONet and TabPFN

PTONet is a neural network trained on this dataset. The TabPFN policy keeps the pretrained transformer weights frozen. Within each training fold, it predicts purchase probability with and without the SMS. Those predictions, the observed treatment and the purchase outcomes supply doubly robust training targets. A gradient-boosted regressor fitted to those targets on X5 gives each held-out customer their final score. Both were run with the six Original fields and with the same three sets of added features as CausalPFN.

### With the six Original fields

| Policy | Qini gain, out of fold | Qini gain, test (95% interval) | Qini gain, all customers (95% interval) | 10% yield gain, all customers (95% interval) |
|---|---:|---:|---:|---:|
| PTONet | +1.41 | −0.12 (−2.97 to +2.66) | **+1.06** (−0.42 to +2.41) | +11.5 (−4.4 to +26.3) |
| TabPFN | +1.48 | +3.51 (+0.81 to +6.11) | **+1.95** (+0.70 to +3.19) | +18.9 (+4.0 to +33.3) |

- **TabPFN was ahead in every view.** It gained +1.48 Qini out of fold, +3.51 on test and +1.95 (+0.70 to +3.19) on all customers, with both intervals above zero. Each of its ten seeds was ahead of the baseline on test (10 of 10). At 10% reach its pooled yield gain was +18.9 (+4.0 to +33.3) buyers per 1,000 SMS.
- **PTONet's lead did not carry over to the test customers.** Its Qini gain was +1.41 out of fold and −0.12 on test, where three of the ten seeds were ahead. Pooled, it gained +1.06 (−0.42 to +2.41), and the interval includes zero.
- **PTONet's registered claim was not confirmed.** The claim that PTONet beats the CausalPFN baseline on test Qini had a gain of −0.12 (−2.97 to +2.66).
- **TabPFN's result is descriptive.** TabPFN was added after the test results were known and has no registered claim, so its interval is not adjusted for the number of comparisons made.

### With added features

Do purchase history or the LLM score help PTONet or TabPFN? The first two columns compare each model given added features with the same model on the six fields. The last column compares it with the CausalPFN baseline.

| Model with added features | Qini change from its own Original, out of fold (95% interval) | Qini change from its own Original, test (95% interval) | Qini gain over CausalPFN Original, all customers (95% interval) |
|---|---:|---:|---:|
| PTONet + A (purchase history) | −0.36 (−1.82 to +1.05) | +2.39 (−0.18 to +4.74) | +1.34 (−0.27 to +2.78) |
| PTONet + C (LLM score) | +0.21 (−0.82 to +1.36) | +0.99 (−0.80 to +2.64) | +1.45 (−0.04 to +2.79) |
| PTONet + AC (both) | −0.39 (−1.87 to +1.17) | +2.28 (−0.53 to +4.76) | +1.29 (−0.31 to +2.81) |
| TabPFN + A (purchase history) | +0.76 (−0.50 to +2.01) | −0.60 (−2.62 to +1.49) | +2.39 (+0.91 to +3.86) |
| TabPFN + C (LLM score) | −0.29 (−0.82 to +0.22) | −0.06 (−0.99 to +0.83) | +1.71 (+0.35 to +3.00) |
| TabPFN + AC (both) | +0.64 (−0.64 to +1.90) | −0.63 (−2.71 to +1.45) | +2.29 (+0.80 to +3.78) |

- **No added feature helped either model by an amount these customers can show.** Every interval for a change from the model's own Original includes zero, out of fold and on test.
- **The two groups of customers disagree about purchase history.** Adding A to PTONet changed its Qini by −0.36 out of fold and +2.39 on test. Adding A to TabPFN changed it by +0.76 out of fold and −0.60 on test. In four of the six comparisons the change has one sign out of fold and the other on test.
- **Both models keep the six Original fields.** An addition was adopted only if its out-of-fold gain was above zero after adjusting for the three additions tried. None qualified for PTONet or TabPFN.
- **PTONet's two registered claims about the LLM score were not confirmed.** On the test customers, adding C to PTONet Original changed Qini by +0.99 (−0.80 to +2.64), and adding C on top of purchase history changed it by −0.11 (−2.35 to +2.10).
- **TabPFN stays above the baseline with or without the added features.** Its pooled gain over CausalPFN Original was +1.95 with the six fields, +2.39 with A, +1.71 with C and +2.29 with AC, and all four intervals are above zero. PTONet's four pooled gains run from +1.06 to +1.45, and every interval includes zero.
- **Some 10% yield intervals are above zero.** On all customers, the 10% yield gain over the baseline has an interval above zero for PTONet + AC (both), TabPFN, TabPFN + C (LLM score) and TabPFN + AC (both). These intervals are not adjusted for the 13 policies compared, and two of the four start less than 1 buyer per 1,000 SMS above zero.

[PTONet notebook](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) · [TabPFN notebook](../notebooks/retailhero_tabpfn_vs_causalpfn.ipynb) · [Registered claims](x5-comparison/stable-test-claims.csv)

![Qini change from each model's own Original when features are added to PTONet and to TabPFN, out of fold and on test.](x5-comparison/figures/semester-1-ptonet-tabpfn-features.png)

**How to read the chart.** Read it like the CausalPFN chart above: the circle is the change out of fold and the triangle the change on test.

**PTONet's four rankings on the test customers.** The same picture for PTONet. It shows the 40,008 test customers only, where PTONet's Qini was 2.84 with the six fields, 5.23 with A, 3.83 with C and 5.12 with AC. The largest change on test came with A, +2.39 (−0.18 to +4.74), against −0.36 out of fold. Every interval of a change includes zero in both groups of customers.

![PTONet's extra buyers at every campaign size on the test customers with the six Original fields and with A, C and AC added.](x5-comparison/figures/semester-1-scoring-ptonet.png)

**How to read the chart.** Read it like the CausalPFN picture above. A ranking is ahead of the baseline at the campaign sizes where its coloured line lies above the grey one.

**TabPFN's four rankings on the test customers.** The same picture for TabPFN. It shows the 40,008 test customers only, where TabPFN's Qini was 6.47 with the six fields, 5.86 with A, 6.41 with C and 5.84 with AC. The largest change on test came with AC, −0.63 (−2.71 to +1.45), against +0.64 out of fold. Every interval of a change includes zero in both groups of customers.

![TabPFN's extra buyers at every campaign size on the test customers with the six Original fields and with A, C and AC added.](x5-comparison/figures/semester-1-scoring-tabpfn.png)

**How to read the chart.** Read it like the two pictures above: the coloured line is the ranking, the grey line CausalPFN Original and the dashed line the SMS sent at random.

## The language model on its own

Feature C is a score from the Qwen3 8B language model, and the sections above add it to another model's inputs. Here the score ranks the customers by itself: the fine-tuned model's uplift score, the same number as feature C, is used directly as the ranking, and no other model is involved.

| Ranking | Qini gain, out of fold (95% interval) | Qini gain, test (95% interval) | Qini gain, all customers (95% interval) | 10% yield gain, all customers (95% interval) |
|---|---:|---:|---:|---:|
| Qwen3 8B score C alone | −0.44 (−2.41 to +1.54) | +0.58 (−3.06 to +4.22) | **−0.21** (−1.94 to +1.51) | −9.4 (−28.8 to +7.9) |

- **Score C alone was not distinguishable from the baseline.** Its Qini gain was −0.21 (−1.94 to +1.51) on all customers, and its 10% yield gain −9.4 (−28.8 to +7.9) buyers per 1,000 SMS. Both intervals include zero.
- **The two groups of customers disagree.** The score was behind the baseline out of fold (−0.44 Qini) and ahead of it on test (+0.58), where its Qini was 3.54 against the baseline's 2.96. Both intervals include zero.
- **It chooses different customers from the baseline.** In a 10% campaign on the test customers, the score C ranking shared 27% of its customers with the baseline's ranking.
- **This result is descriptive.** The ranking has no registered claim. Only one prompt wording and one adapter were tried.

[Score C alone in every stage](x5-comparison/stable-score-alone.csv) · [How C is built and checked](README.md#how-c-was-checked)

![Qini and 10% yield gain over CausalPFN Original when the Qwen3 8B score alone ranks the customers.](x5-comparison/figures/semester-1-llm-alone.png)

**How to read the chart.** Each mark is the gain over the baseline when the language model's score alone ranks the customers, with its 95% interval. The three rows are the out-of-fold customers, the test customers and all customers together.

## CausalPFN against X Learner and DA Learner

X Learner and DA Learner are standard uplift methods built on random forests. They were fitted with default settings and no tuning.

| Policy | Qini gain, out of fold | Qini gain, test (95% interval) | Qini gain, all customers (95% interval) | 10% yield gain, all customers (95% interval) |
|---|---:|---:|---:|---:|
| X Learner | +1.45 | +1.61 (−1.31 to +4.40) | **+1.49** (+0.09 to +2.82) | +15.1 (−1.8 to +28.8) |
| DA Learner | +0.80 | +2.35 (−0.34 to +4.93) | **+1.16** (−0.07 to +2.39) | +11.1 (−4.4 to +24.5) |

- **X Learner scored above CausalPFN.** Its pooled Qini gain was +1.49 (+0.09 to +2.82), with an interval above zero. On test alone the gain was +1.61 (−1.31 to +4.40), which includes zero.
- **DA Learner was ahead in both stages, without a clear interval.** It gained +0.80 out of fold and +2.35 on test. Pooled, it gained +1.16 (−0.07 to +2.39).
- **PTONet and TabPFN were not distinguishable from the classical learners.** Against X Learner on pooled Qini, TabPFN stood at +0.46 (−0.59 to +1.56) and PTONet at −0.43 (−1.73 to +0.82). Against DA Learner they stood at +0.79 (−0.09 to +1.63) and −0.10 (−1.23 to +0.95). All four intervals include zero. Of all the comparisons in the chart below, only CausalPFN against X Learner has an interval that excludes zero.
- **A classical learner led in both versions of the X5 benchmark.** In our reproduction using the authors' code on all 200,039 customers, DA Learner ranked first. CausalPFN reached 0.735 of its Qini and X Learner reached 0.976. In the authors' published Table 7, S Learner ranked first. That benchmark uses different folds and a normalised Qini, so its numbers cannot be compared with the ones above. [Benchmark reproduction](baseline_results/x5.md)
- **These results are descriptive.** X Learner and DA Learner were added after the test results were known.

[X Learner notebook](../notebooks/retailhero_xlearner_vs_causalpfn.ipynb) · [DA Learner notebook](../notebooks/retailhero_dalearner_vs_causalpfn.ipynb) · [Each model against the classical learners](x5-comparison/stable-versus-classical.csv)

![Each model's Original against X Learner Original and DA Learner Original on all customers.](x5-comparison/figures/semester-1-versus-classical.png)

**How to read the chart.** Each mark is a model's pooled Qini minus the classical learner's, with its 95% interval. A model is behind the classical learner when its interval lies to the left of zero.

## At every campaign size

The yield at one reach depends on where the cut falls, so the next two charts follow each ranking from a 1% campaign to a 100% campaign on the 40,008 test customers.

The first draws the scoring picture from the start of this report for each model on the six Original fields and for the Qwen3 8B score used alone. On the test customers the Qini was 2.96 for CausalPFN, 2.84 for PTONet, 6.47 for TabPFN, 4.58 for X Learner, 5.31 for DA Learner and 3.54 for the Qwen3 8B score alone. This is the smaller of the two groups of customers. The sections above give each model's gain on all customers with its interval.

![Extra buyers at every campaign size on the test customers for each model on the six Original fields and for the Qwen3 8B score used alone.](x5-comparison/figures/semester-1-scoring-models.png)

**How to read the chart.** Read it like the pictures of each model's four rankings above. The label beside each dot is the yield at 10% and at 30% reach.

The second chart subtracts the baseline's curve from each policy's, so the differences are easier to see. A curve above zero across the range means the lead does not depend on one campaign size. [Gain by reach](x5-comparison/stable-test-reach-versus-causalpfn.csv)

![Extra incremental buyers over CausalPFN Original at every campaign size on the 40,008 test customers.](x5-comparison/figures/semester-1-reach.png)

**How to read the chart.** Each curve is a policy's extra incremental buyers over the baseline. Above the dashed line the policy finds more buyers than the baseline at that campaign size. The mean of a curve is the policy's test Qini gain, printed in the legend.

## In each group of customers

The pooled result averages six groups of customers: the five folds and the test cohort. A policy that is ahead in most groups has a lead that does not rest on one of them. [Gain by fold](x5-comparison/stable-oof-fold-versus-causalpfn.csv)

![Gain of each policy over CausalPFN Original in each of the five folds and on the test customers.](x5-comparison/figures/semester-1-customer-groups.png)

**How to read the chart.** Blue cells are groups of customers where the policy was ahead of the baseline and red cells groups where it was behind. The count at the right is the number of groups ahead.

## How much weight the results can carry

- **The test had limited power for modest gains.** With 40,008 customers, we estimated that an individual one-sided 5% test had 80% power for a Qini gain of about 3.4 to 3.6 over CausalPFN Original. Smaller gains could still be detected, with lower probability. Applying the first Holm threshold for the eight registered claims raised the corresponding 80%-power estimate to 4.6 to 4.9 for these comparisons.
- **Pooling halves the uncertainty, but it was not planned.** On all 171,843 customers the estimated gain for 80% power in an individual comparison was about 1.6 to 1.8 Qini. The pooled comparison was added after the test results were known, so it has intervals and no confirmed claims.
- **None of the eight registered claims was confirmed.** They concerned PTONet, CHAUN and CausalPFN. TabPFN, X Learner and DA Learner have no registered claim.
- **The leads are not an effect of averaging ten seeds.** The baseline is one fit and the other models average ten. One seed alone leads the baseline by about as much as the ten together:

| Model | Qini lead of one seed, out of fold | Ten seeds, out of fold | One seed, test | Ten seeds, test |
|---|---:|---:|---:|---:|
| PTONet | +1.21 | +1.41 | −0.22 | −0.12 |
| TabPFN | +1.47 | +1.48 | +3.49 | +3.51 |
| X Learner | +1.42 | +1.45 | +1.61 | +1.61 |
| DA Learner | +0.80 | +0.80 | +2.35 | +2.35 |

Averaging adds less than 0.05 Qini for TabPFN, X Learner and DA Learner. For PTONet it adds +0.20 out of fold.

[Detectable gains](x5-comparison/stable-detectable-gain.csv) · [CausalPFN seed check](x5-comparison/stable-causalpfn-seeds.csv)

![Each single seed of PTONet, TabPFN, X Learner and DA Learner against CausalPFN Original.](x5-comparison/figures/semester-1-seeds.png)

**How to read the chart.** Each dot is one seed's gain over the baseline and the bar is the mean of the ten. The dots of one model spread over a range, which is why its ten fits are averaged.

## A check with CUPED

Every result above is a difference in purchase rates, and whether a customer buys is partly predictable from what was known before the SMS. CUPED removes that predictable part from each customer's outcome before the rankings are scored. The SMS was sent at random, so the predictable part is the same on average for customers who received it and customers who did not. Removing it leaves the expected value of every gain unchanged and takes noise out of it. No model and no ranking changes.

- **The prediction.** A gradient-boosted model predicts purchase from the six loyalty fields and the 16 purchase-history features, ignoring who received the SMS. No customer is predicted by a model that saw their outcome: each fold is predicted from the other four, and the test customers from the out-of-fold customers.
- **It removed about a fifth of the noise.** The prediction explained 19.1% to 20.0% of the purchase variance in the six groups of customers. For the policies of this summary, the pooled Qini intervals became 8% to 12% narrower and the pooled 10% yield intervals 5% to 11% narrower.
- **The estimates also moved, by less than one standard error.** CUPED corrects chance differences in purchase history between the customers who received the SMS and those who did not, so an estimate shifts as well as tightens. The largest shift among these comparisons was 0.7 standard errors.
- **PTONet and DA Learner move above zero on pooled Qini.** PTONet's gain over the baseline goes from +1.06 (−0.42 to +2.41) to +1.57 (+0.26 to +2.79), and DA Learner's from +1.16 (−0.07 to +2.39) to +1.32 (+0.22 to +2.43). PTONet with each set of added features moves above zero as well. TabPFN and X Learner stay above zero. The three CausalPFN variants and the Qwen3 8B score alone still include zero.
- **The added features still do not show.** After CUPED, every interval for a change from a model's own Original still includes zero, for CausalPFN, PTONet and TabPFN, out of fold, on test and pooled.
- **No registered comparison clears zero on test.** After CUPED the 95% interval of each of the eight registered comparisons still includes zero. PTONet against the baseline goes from −0.12 (−3.00 to +2.63) to +0.31 (−2.22 to +2.69). TabPFN, which has no registered claim, goes from +3.51 (+0.78 to +6.10) to +3.61 (+1.18 to +5.99). These test intervals use the resamples of the pooled comparison, so the ones before CUPED differ slightly from the test intervals in the tables above.
- **This check is descriptive.** It was added after every result was known, with one prediction model, and its intervals are not adjusted for the number of comparisons. The registered claims were decided without it and stand as reported. An interval that starts just above zero in an analysis chosen afterwards is weak evidence.

[Gains before and after CUPED](x5-comparison/stable-cuped-versus-causalpfn.csv) · [The purchase prediction in each group](x5-comparison/stable-cuped-covariate.csv) · [Scoring script](../experiments/retailhero_abcd/stable_cuped.py)

![Gain of each policy over CausalPFN Original on all customers, before and after CUPED.](x5-comparison/figures/semester-1-cuped.png)

**How to read the chart.** For each policy, the upper mark is the gain on all customers as reported above and the lower mark is the same gain after CUPED, each with its 95% interval. The lower interval is shorter, and its centre can sit to either side of the upper one.

The next chart takes those two changes apart for the pooled Qini gain. The intervals shrank by a similar amount for every policy, 8% to 12%. The estimates moved by different amounts and in both directions: 10 of the 14 rose and 4 fell, from −0.20 to +0.53. PTONet's four estimates rose the most, by +0.49 to +0.53, which is what carried its intervals above zero.

![How far CUPED moved each policy's pooled Qini gain and how much it shortened the 95% interval.](x5-comparison/figures/semester-1-cuped-change.png)

**How to read the chart.** On the left, a mark to the right of the dashed line means CUPED raised the policy's estimated gain over the baseline, and a mark to the left means it lowered it. On the right, each mark is the change in the width of the policy's 95% interval, and all of them are shorter.

## Limits

- **One dataset and one campaign.** Everything here is about X5 RetailHero. Nothing shows the ranking of models would be the same elsewhere.
- **The models do not learn from the same number of customers.** In each fold every model is given the same 105,468 customers. PTONet trains on 89,647 of them and holds back 15,821 to choose its training epoch. X Learner, DA Learner and TabPFN train on all 105,468, although each of TabPFN's purchase models sees about 35,000. CausalPFN is given all of them and uses the 50,000 nearest for each batch of customers it scores.
- **No tuning.** X Learner and DA Learner ran with default random forests, and no model's settings were searched in this design. Each could do better with tuning.
- **Most comparisons were not planned in advance.** Only the eight registered claims were. Every other interval is unadjusted for the number of comparisons.
- **The added features are small experiments.** One encoder design for A and one adapter for C were tried.

## What we take from semester 1

1. **More features did not help.** Neither purchase history nor a language-model score moved CausalPFN, PTONet or TabPFN by an amount these customers can show.
2. **The Qwen3 8B comparison was inconclusive.** Its fine-tuned score alone changed pooled Qini by −0.21 relative to CausalPFN. The 95% interval (−1.94 to +1.51) leaves room for a substantial gain or loss against the baseline Qini of 2.36.
3. **CausalPFN was not the strongest model on this dataset.** TabPFN and X Learner scored above it on the pooled customers. A classical learner also led in both the authors' published X5 benchmark (S Learner) and our reproduction (DA Learner).
4. **TabPFN inside a doubly robust learner did best.** On the six fields it had the highest pooled Qini gain (+1.95) and the highest pooled 10% yield gain (+18.9) of the four models compared with CausalPFN. Its pooled Qini gain was higher still with purchase history (+2.39), but the two TabPFN versions are not distinguishable from each other. Nor was TabPFN distinguishable from X Learner or DA Learner.
5. **A simple baseline was hard to beat.** X Learner with default random forests scored above CausalPFN and was not distinguishable from PTONet or TabPFN.
6. **A follow-up needs more customers to detect modest gains reliably.** The individual test comparisons had an estimated 80% power for gains of 3.4 to 3.6 Qini. The pooled gains for TabPFN Original (+1.95) and X Learner (+1.49) were smaller.

A follow-up would need three things: a claim about TabPFN or X Learner against CausalPFN that is registered first and tested on customers no decision has used, the same training customers for every model, and a second dataset. It should also register the CUPED adjustment in advance, which here made the intervals about a tenth narrower at no cost in customers.

## Compute time and environment

The work behind this summary took about **13 h 47 min** of wall-clock time: 12 h 19 min on one workstation and 1 h 28 min on a rented GPU for the TabPFN fits. That is every run of the full study except the one that fitted KANITE. The Qwen3 8B score is the largest cost: about 9 hours 20 minutes to train the adapter, score every customer and check the adapter's size.

| Approach | Device | Wall-clock time |
|---|---|---:|
| Purchase-history features (A), for all 171,843 customers | CPU and GPU | 17 min |
| Qwen3 8B score (C): training the adapter on 8,192 customers | GPU | 11 min |
| Qwen3 8B score (C): scoring all 171,843 customers | GPU | 7 h 2 min |
| Qwen3 8B score (C): adapter-size check with three smaller adapters | GPU | 2 h 6 min |
| CausalPFN, Original and its three variants | CPU fit, GPU inference | 1 h 34 min |
| PTONet, four configurations | CPU, 24 fits at a time | 2 h 10 min, shared with CHAUN |
| TabPFN, four configurations | Rented GPU, three fits at a time | 1 h 28 min |
| X Learner and DA Learner | CPU, 30 fits at a time | 1 h 9 min |
| Qwen3 8B score C alone | | None. It reuses score C. |
| Seed checks for CausalPFN and TabPFN | CPU and GPU | 38 min |
| Scoring with 5,000 resamples, out of fold and test | CPU | 6 min |

- **The rows add up to more than the total.** Several steps ran at the same time.
- **PTONet shared its step with CHAUN.** CHAUN is a model of the full study. The same 24 worker processes fitted both, CHAUN first, and PTONet's fits finished within about an hour of the 2 h 10 min.
- **Some steps fitted more than is reported.** The CausalPFN and PTONet steps also fitted twelve configurations that are not reported, and their time covers all of them. X Learner and DA Learner were fitted with all four configurations, and this summary reports Original.
- **Where the times come from.** Wall-clock times come from the timestamps of the saved fits and logs and are accurate to about a minute.
- **Outside the total.** The first TabPFN fits and the model fits of the earlier study are not counted, and neither is the CUPED check, which took 6 minutes on the CPU. The notebooks read the published tables and run on CPU in seconds.

| Environment | |
|---|---|
| Processor | Intel Core i9-14900K, 24 cores and 32 threads |
| Memory | 64 GB |
| Graphics card | NVIDIA GeForce RTX 4080 SUPER, 16 GB, in the workstation. NVIDIA A100 SXM, 80 GB, rented on Runpod for the TabPFN fits. |
| Operating system | Windows 10, build 19045 |
| Python | 3.10.19 |
| Libraries for fits and scoring | PyTorch 2.3.1 with CUDA 12.1, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, numba 0.68.1, EconML 0.15.1 for the classical learners |
| Libraries for Qwen3 8B and TabPFN | A separate environment: PyTorch 2.11.0 with CUDA 12.8, Transformers 5.10.0, PEFT 0.18.1, bitsandbytes 0.49.2, TabPFN with the v3.5 checkpoint. Qwen3 8B is loaded in 4-bit. |
| Environment on the rented A100 | Ubuntu 24.04, Python 3.11.18, PyTorch 2.11.0 with CUDA 12.8, and the workstation's versions of TabPFN, NumPy, SciPy, scikit-learn and pandas. The fit code and the checkpoint are the workstation's, checked by hash. |
| Parallelism | 24 worker processes for the neural fits, one core per classical fit, deterministic PyTorch algorithms, 16 to 24 threads for scoring |

[Compute record of the full study](README.md#compute-time-and-environment)

## Where to read more

| Question | Where |
|---|---|
| Every model of the study, with CHAUN and KANITE | [Full report](README.md) · [Model summary notebook](../notebooks/retailhero_model_summary.ipynb) |
| The tables and charts behind this summary | [Semester 1 notebook](../notebooks/retailhero_semester_1_summary.ipynb) |
| CausalPFN with added features | [Notebook](../notebooks/retailhero_causalpfn_augmented_vs_causalpfn.ipynb) |
| PTONet, TabPFN, X Learner, DA Learner in detail | [PTONet](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) · [TabPFN](../notebooks/retailhero_tabpfn_vs_causalpfn.ipynb) · [X Learner](../notebooks/retailhero_xlearner_vs_causalpfn.ipynb) · [DA Learner](../notebooks/retailhero_dalearner_vs_causalpfn.ipynb) |
| The CausalPFN authors' benchmark on X5 | [Benchmark reproduction](baseline_results/x5.md) |
| How the study was run | [Experiment design](../experiments/retailhero_abcd/README.md) |

`python experiments/retailhero_abcd/comparison_figures.py --semester` copies the charts on this page from the executed semester 1 notebook.
