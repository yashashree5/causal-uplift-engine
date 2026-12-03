# SMS targeting on RetailHero: six models against the CausalPFN baseline

**No preregistered claim was confirmed, and the test was too small to settle them.** The baseline is CausalPFN with the six Original customer fields. None of the eight preregistered claims passed on the 40,008 test customers. On test Qini the six other models' Originals stood at −0.12 (PTONet) to +3.51 (TabPFN) against the baseline. The 95% interval excludes zero only for TabPFN (+0.81 to +6.11). TabPFN has no preregistered claim, so that comparison is descriptive and not adjusted for the number of comparisons. A Qini gain had to be about 3.4 to 3.6, more than the baseline's own Qini of 2.96, to be detected with 80% power. A post hoc check on all 171,843 customers has about half that uncertainty. There, the pooled Qini interval is above zero for TabPFN (+1.95, +0.70 to +3.19) and X Learner (+1.49, +0.09 to +2.82). X Learner and DA Learner are random-forest learners fitted without tuning, which scored above CausalPFN in its authors' own benchmark. Here no model's pooled Qini interval is above X Learner's or DA Learner's, and CausalPFN Original's is below X Learner's. At 10% reach on the pooled customers, TabPFN found **18.9 more buyers per 1,000 SMS**, KANITE found **17.5 more buyers per 1,000 SMS** and CHAUN found **16.8 more buyers per 1,000 SMS** than the baseline, with a 95% interval above zero when only customers are resampled (+3.99 to +33.26 for TabPFN, +1.49 to +31.00 for KANITE, +0.67 to +30.19 for CHAUN). With the training seeds resampled as well, only TabPFN stays above zero. Adding the Qwen3 8B score did not improve any model, and the direct Qwen3 8B prompt was behind the baseline. [Executed model summary](../notebooks/retailhero_model_summary.ipynb)

## The seven models

| Model | What it is | Pretrained transformer or language model | Fits per configuration | Preregistered claims |
|---|---|---|---|---|
| PTONet | Multilayer perceptron with a shared representation | No | 10 seeds | Yes |
| CHAUN | Small network whose two outcome heads exchange information through one attention step, trained from scratch | No | 10 seeds | Yes |
| KANITE | Kolmogorov–Arnold network: layers of learned spline functions | No | 10 seeds | No, descriptive |
| CausalPFN | Transformer pretrained on synthetic causal data, used without training on this dataset | Yes | 1 | Yes |
| TabPFN | Transformer pretrained on synthetic tables, inside a doubly robust learner | Yes | 10 seeds | No, descriptive |
| X Learner | Meta-learner on random forests | No | 10 seeds | No, descriptive |
| DA Learner | Meta-learner on random forests | No | 10 seeds | No, descriptive |

- **The three models the study set out to compare with CausalPFN are not transformers or language models.** PTONet is a multilayer perceptron, KANITE a spline network, and CHAUN a small network with a single attention step between its two heads. The pretrained transformers in this study are the baseline itself, TabPFN, the basket encoder behind A and Qwen3 8B behind C.
- **The baseline is a single fit and six models are ten-seed ensembles.** [Ensemble or single fit](#ensemble-or-single-fit) measures how much of a lead that explains.
- **X Learner and DA Learner are the CausalPFN authors' own baselines.** In the authors' X5 benchmark they scored above CausalPFN, so they are fitted here as a second bar. [Against the classical learners](#against-the-classical-learners)
- **TabPFN is used as an uplift model.** Two TabPFN purchase models, one for customers who received the SMS and one for those who did not, feed a doubly robust learner. Each purchase model sees every training customer of its group, about 35,000 out of fold and about 44,000 on test. [How much TabPFN's sample size matters](#how-much-tabpfns-sample-size-matters)
- **Four models have no preregistered claim.** KANITE, TabPFN, X Learner and DA Learner were fitted in the same design after the test results were known, so all of their results are descriptive.

## The four feature configurations

Every model is fitted four times, once for each combination of two optional feature blocks added to the same six starting fields. A configuration is named by the blocks it adds, so **AC** means Original plus A plus C.

**Original** is the six pre-SMS loyalty fields of each customer: `redeem_day`, `express_mean`, `express_total`, `points_month`, `spent_day` and `spent_after_redeem_day`. It is the starting point of every configuration and, on CausalPFN, the baseline of this report.

| Block | New columns | What it adds | How it is built |
|---|---:|---|---|
| **A** | 16 | Purchase history | A four-layer transformer encoder is pretrained on each customer's chronological baskets to predict the next basket's spend decile. The embedding of the last basket before the SMS becomes 16 features. Pretraining uses no outcomes. |
| **C** | 1 | The LLM's uplift score | Qwen3 8B is fine-tuned with a LoRA adapter on 8,192 reserved customers to predict purchase, then frozen. It reads each customer's history twice, once with the SMS and once without, and C is the difference in predicted purchase probability. [Details](#how-c-is-built) |

- **The grid is every subset of the two blocks.** That gives Original, A, C and AC. AC has 23 columns: 6 + 16 + 1.
- **Each model sees the same inputs.** All seven models receive identical columns for a given configuration, so a difference between models is not a difference in features.
- **The grid separates the blocks.** Each block is present in two configurations and absent in the two that are otherwise identical. Averaging those two matched pairs gives the block's own contribution, and comparing AC with A shows whether C still helps once purchase history is included.
- **Blocks are built without the outcomes they will be scored on.** A is rebuilt inside each of the five folds from that fold's training customers, and again on the full training set for the test customers. C comes from the one adapter trained on customers outside all five folds.
- **A model adopts an addition only if it qualifies.** Out of fold, an addition qualifies when its gain over the model's own Original has a one-sided 95% lower bound above zero after adjustment for the three additions. Otherwise the model keeps Original. No addition qualified out of fold for any model or measure, so every model selects Original.
- **Both blocks are small experiments.** A's encoder is trained to predict the size of the next basket, not the response to an SMS. C's adapter saw 8,192 customers once. A null result for either says that this feature did not help, not that purchase history or a language model cannot.

### How C is built

C is the only block that fine-tunes a language model. The base model is Qwen3 8B, loaded in 4-bit with thinking turned off, and all of its own weights stay frozen.

- **The prompt.** Each customer becomes a short text of 192 to 358 tokens. It gives 18 pre-SMS summary values (the six Original fields plus counts, recency, spend, age and gender) and up to eight of the customer's most recent purchases, each as days before the SMS, amount, quantity and number of products. One sentence then states the scenario, either "The customer receives a promotional SMS." or "The customer receives no promotional SMS.", and the prompt asks whether the customer will buy after the campaign, Yes or No.
- **The readout.** The model's preference for "Yes" over "No" at the answer position is converted to a purchase probability. No text is generated.
- **The LoRA adapter.** LoRA adds small trainable matrices beside the frozen weights. Here it has rank 8 and scaling 16 and no dropout, and it sits on the last four of the model's 36 layers, on all seven weight matrices of each (four in attention, three in the feed-forward part). That is 28 matrices and 2.4 million trainable parameters, about 0.03% of the model.
- **Training.** The adapter makes one pass over 8,192 reserved customers (4,098 without SMS, 4,094 with) in batches of 8, using AdamW with learning rate 0.0001 and gradient clipping at 0.5. Each customer is shown with the scenario they were actually in, and the loss is binary cross-entropy against whether they bought. Training took 11 minutes.
- **Scoring.** With the adapter frozen, every customer is scored under both scenarios. C is the purchase probability with the SMS minus the probability without it. Scoring two prompts for each of 171,843 customers is what takes seven hours.
- **Separation from the scored customers.** The 8,192 training customers are outside the five folds and the test cohort, so no customer's own outcome enters their C value. The same adapter scores the out-of-fold and test customers.
- **Adapter-size check.** Three more adapters were each trained on 2,048 of the same customers and compared on 8,192 other customers. They agreed with the main adapter on 57% to 59% of the top 10% of customers, and their yields were not distinguishable from its yield. The ranking C produces therefore depends noticeably on which customers train the adapter.

[Prompt and adapter code](../experiments/retailhero_abcd/qwen_recipe.py) · [Training and scoring](../experiments/retailhero_abcd/corrected_qwen.py)

### How C was checked

Whether C is "correct" is three separate questions, and the evidence differs for each: was it computed as described, could it have seen the outcomes, and is it any good.

| Question | Answer | Evidence |
|---|---|---|
| Was C computed as described? | Yes | The model checkpoint, the tokenised prompts and the adapter are hash-checked every time they are loaded. Before the test customers were scored, 128 customers who already had scores were scored again and every value matched exactly. |
| Could C have seen the outcomes it is scored on? | No | The adapter was trained on 8,192 customers outside the five folds and the test cohort, and the script that scores the test customers never loads an outcome. |
| Does the model respond to the SMS sentence? | Yes, modestly | C is positive for 56% of the out-of-fold customers. It averages +0.9 percentage points and runs from about −5 to +10 points between the 1st and 99th percentiles. |
| Is a ranking by C alone any good? | About as good as the baseline | On test, ranking customers by C alone scored 3.54 Qini against 2.96 for the baseline, a gain of +0.58 with a 95% interval of −3.06 to +4.22. At 10% reach it found 65.1 buyers per 1,000 SMS against 59.0. [All customers](#what-the-added-features-and-the-llm-contribute) |
| Does C help a model as an added feature? | No | None of the six preregistered C claims was confirmed. Averaged over the two matched pairs of configurations, C changed test Qini by −0.94 to +0.44 across the seven models. |
| Is C stable? | Only moderately | Adapters trained on other samples of 2,048 customers agreed with the main adapter on 57% to 59% of the top 10% of customers. Scores also shift slightly with how customers are batched together. |

**What was checked about the prompt.** The checks are mechanical.

- No prompt was cut off. The longest is 358 tokens against a limit of 512.
- "Yes" and "No" are each a single token, so the readout compares exactly two values.
- The two scenarios differ by one sentence and nothing else.
- No outcome and no real SMS assignment appears in any prompt.

**What was not checked.**

- **Wording.** Only one prompt was ever used, so the report cannot say how much C depends on its phrasing.
- **Purchase prediction.** The adapter is trained to predict purchase, but how well it does so on held-out customers was not measured, because only the difference between the two probabilities was saved.
- **A larger adapter sample.** The adapter saw 8,192 customers once. Training it on more customers, or for more passes, was not tried.

Two further checks would close the first two gaps, each taking about 20 minutes of GPU time on the 8,192 customers of the adapter-size check. The first scores them again, keeps both probabilities and reports how well they predict purchase. The second scores them with two or three rewordings of the prompt and reports how much the top 10% changes.

[Qwen3 8B alone on test](x5-comparison/stable-test-llm-alone-scores.csv) · [Adapter-size check](x5-comparison/qwen-adapter-size-audit.json) · [Test-customer scoring](../experiments/retailhero_abcd/stable_qwen_test.py)

[Configuration protocol](../experiments/retailhero_abcd/PROTOCOL.md)

## Each model's Original against the baseline

No addition qualified out of fold for any model or measure, so every model selects Original. The table compares each model's Original with CausalPFN Original, ordered by pooled Qini gain.

| Model | Test Qini gain | Mean test Qini gain of one seed | Test seeds ahead | Pooled 10% yield gain | Its 95% interval, customers resampled | Its 95% interval, customers and seeds resampled | Pooled Qini gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| TabPFN | +3.51 (+0.81 to +6.11) | +3.49 | 10/10 | **+18.9** | +3.99 to +33.26 | +4.15 to +32.90 | +1.95 (+0.70 to +3.19) |
| X Learner | +1.61 (−1.31 to +4.40) | +1.61 | 10/10 | +15.1 | −1.78 to +28.81 | −2.73 to +27.94 | +1.49 (+0.09 to +2.82) |
| CHAUN | +1.77 (−1.26 to +4.41) | +1.14 | 10/10 | **+16.8** | +0.67 to +30.19 | −1.42 to +30.47 | +1.39 (−0.04 to +2.63) |
| DA Learner | +2.35 (−0.34 to +4.93) | +2.35 | 10/10 | +11.1 | −4.38 to +24.49 | −4.41 to +25.06 | +1.16 (−0.07 to +2.39) |
| PTONet | −0.12 (−2.97 to +2.66) | −0.22 | 3/10 | +11.5 | −4.37 to +26.29 | −4.61 to +28.02 | +1.06 (−0.42 to +2.41) |
| KANITE | +1.30 (−1.61 to +3.98) | +1.02 | 10/10 | **+17.5** | +1.49 to +31.00 | −1.60 to +30.02 | +0.84 (−0.57 to +2.16) |

Qini averages incremental buyers per 1,000 customers above random targeting over reaches 1–100%. Yield is the randomized SMS group's purchase rate minus the control group's among targeted customers, per 1,000 SMS. Intervals are 95% bootstrap percentile intervals from 5,000 resamples. The Qini intervals resample the customers and the ten training seeds together. The 10% yield gain is shown with both kinds of interval because they can disagree: with customers alone, the interval is above zero for CHAUN, KANITE and TabPFN, and with the seeds resampled as well, for TabPFN. On pooled Qini the interval is above zero for TabPFN and X Learner. On the pooled customers the baseline found 71.9 incremental buyers per 1,000 SMS at 10% reach and scored 2.36 Qini.

The pooled comparison was chosen after the results were known, so it is given with intervals and without p-values: a p-value for a comparison picked after seeing the data overstates the evidence. [Pooled comparison](x5-comparison/stable-pooled-versus-causalpfn.csv) · [KANITE pooled comparison](x5-comparison/stable-kanite-pooled-versus-causalpfn.csv) · [Added models' pooled comparison](x5-comparison/stable-added-pooled-versus-causalpfn.csv) · [Test contrasts](x5-comparison/stable-test-scores.csv)

![Pooled gain over CausalPFN Original at 10% reach and on Qini for every policy, with each stage's own gain.](x5-comparison/figures/stable-pooled-policies.png)

## What the test could detect

A comparison that finds no difference is informative only if it could have found one. The table gives, for a model's Original against CausalPFN Original, the standard error of the Qini gain and the smallest true gain a one-sided 5% test would detect with 80% power (2.49 standard errors). The ranges cover the six models.

| Customers | Baseline Qini | Standard error of the gain | Detectable gain | As a share of the baseline | Detectable among eight claims |
|---|---:|---:|---:|---:|---:|
| Test · 40,008 | 2.96 | 1.37 to 1.47 | 3.4 to 3.6 | 115% to 123% | 4.6 to 4.9 |
| Out of fold · 131,835 | 2.18 | 0.72 to 0.82 | 1.8 to 2.0 | 83% to 94% | 2.4 to 2.7 |
| All · 171,843 | 2.36 | 0.63 to 0.72 | 1.6 to 1.8 | 67% to 76% | 2.1 to 2.4 |

- **On test, a model had to roughly double the baseline's Qini to be detected.** The largest gain measured there was 3.51.
- **Pooling all customers roughly halves the detectable gain**, to 1.6 to 1.8, which is still 67% to 76% of the baseline.
- **So the study can rule out large effects only.** It cannot distinguish a model that is level with the baseline from one that is a third better. "Not confirmed" here means "not measurable at this size", not "shown to be equal".

The standard error is the standard deviation of the joint customer-and-seed bootstrap gains, and the last column uses Holm's first step over the eight preregistered claims (3.34 standard errors). The calculation is post hoc and assumes a normal sampling distribution. [Detectable gains](x5-comparison/stable-detectable-gain.csv)

## Against the classical learners

In the CausalPFN authors' own X5 benchmark, CausalPFN was not the strongest method. With the paper's folds and its normalised Qini, our reproduction gave DA Learner 1.00, X Learner 0.98 and CausalPFN 0.73 ([Table 7 comparison](baseline_results/x5.md)). A model that beats CausalPFN may therefore have cleared the lower of two bars. X Learner and DA Learner were fitted in this study's design with the authors' wrappers, ten seeds and no tuning, and each model's Original is compared with theirs.

| Original of | Pooled Qini minus X Learner | Test Qini minus X Learner | Pooled Qini minus DA Learner | Test Qini minus DA Learner |
|---|---:|---:|---:|---:|
| PTONet | −0.43 (−1.73 to +0.82) | −1.73 (−4.22 to +0.77) | −0.10 (−1.23 to +0.95) | −2.47 (−4.68 to −0.29) |
| CHAUN | −0.10 (−1.45 to +1.04) | +0.16 (−2.40 to +2.50) | +0.23 (−0.98 to +1.24) | −0.58 (−2.79 to +1.42) |
| KANITE | −0.65 (−1.95 to +0.59) | −0.32 (−2.88 to +2.20) | −0.32 (−1.49 to +0.77) | −1.05 (−3.40 to +1.13) |
| CausalPFN | −1.49 (−2.82 to −0.09) | −1.61 (−4.40 to +1.29) | −1.16 (−2.39 to +0.07) | −2.35 (−4.95 to +0.32) |
| TabPFN | +0.46 (−0.59 to +1.56) | +1.89 (−0.33 to +4.07) | +0.79 (−0.09 to +1.63) | +1.16 (−0.54 to +2.87) |
| X Learner | reference | reference | +0.32 (−0.52 to +1.16) | −0.74 (−2.42 to +0.94) |
| DA Learner | −0.32 (−1.16 to +0.52) | +0.74 (−0.94 to +2.42) | reference | reference |

- **No model's pooled Qini interval is above X Learner's or DA Learner's, and CausalPFN Original's is below X Learner's.** The intervals are 95% and are not adjusted for the number of comparisons.
- **Against X Learner**, one of the six other models was ahead on pooled Qini (TabPFN). No interval is above zero, and it is below zero for CausalPFN.
- **Against DA Learner**, three of the six other models were ahead on pooled Qini (CHAUN, TabPFN and X Learner). Every interval includes zero.
- **Against the usual baseline**, X Learner Original's pooled Qini gain was +1.49 (+0.09 to +2.82) and DA Learner Original's +1.16 (−0.07 to +2.39).
- **The benchmark and this study differ in more than the folds.** The benchmark uses the paper's own features and outcome, scores a normalised Qini on each test fold and has no seed ensemble, so the two orderings need not agree.

![Each model's Original against X Learner Original and DA Learner Original on all customers.](x5-comparison/figures/stable-versus-classical.png)

[Against the classical learners](x5-comparison/stable-versus-classical.csv) · [X Learner notebook](../notebooks/retailhero_xlearner_vs_causalpfn.ipynb) · [DA Learner notebook](../notebooks/retailhero_dalearner_vs_causalpfn.ipynb)

## Ensemble or single fit

Six models are ten-seed ensembles and the CausalPFN baseline is a single fit, so part of an ensemble's lead could come from averaging alone. The table splits each Qini lead over CausalPFN Original into the mean lead of one seed's ranking and the ensemble's lead.

| Model | Out of fold, one seed | Out of fold, ensemble | Share from averaging | Seeds ahead alone | Test, one seed | Test, ensemble | Seeds ahead alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| PTONet | +1.21 | +1.41 | 14% | 10/10 | −0.22 | −0.12 | 3/10 |
| CHAUN | +0.95 | +1.27 | 26% | 9/10 | +1.14 | +1.77 | 10/10 |
| KANITE | +0.57 | +0.70 | 19% | 8/10 | +1.02 | +1.30 | 10/10 |
| TabPFN | +1.47 | +1.48 | 0% | 10/10 | +3.49 | +3.51 | 10/10 |
| X Learner | +1.42 | +1.45 | 2% | 10/10 | +1.61 | +1.61 | 10/10 |
| DA Learner | +0.80 | +0.80 | 0% | 10/10 | +2.35 | +2.35 | 10/10 |

- **Most of each lead is there with a single seed.** Averaging supplied 0% to 26% of the out-of-fold Qini lead of the models that led both ways.
- **CausalPFN's seed changes nothing.** Original was fitted with three study seeds in every fold and on test. All three fits ranked every customer identically, so there is no seed variance to average away and the single fit is the baseline an ensemble would give.
- **One TabPFN seed does as well as ten.** One seed alone leads the baseline by +1.47 Qini out of fold and +3.49 on test on average, against +1.48 and +3.51 for the ensemble.

[CausalPFN seed check](x5-comparison/stable-causalpfn-seeds.csv) · [Agreement between CausalPFN fits](x5-comparison/stable-causalpfn-seed-agreement.csv) · [Seed scores](x5-comparison/stable-oof-seed-scores.csv)

## How much TabPFN's sample size matters

TabPFN's purchase models can be given a sample of the training customers or all of them. The table scores the same doubly robust recipe both ways as a ranking against CausalPFN Original: one fit whose purchase models each saw 2,048 customers, and the reported model, which averages ten seeds and whose purchase models see every training customer of their group. The two differ in more than sample size, so the table does not isolate its effect.

| Customers | Qini gain, 2,048 customers | Qini gain, every training customer | 10% yield gain, 2,048 customers | 10% yield gain, every training customer |
|---|---:|---:|---:|---:|
| Out of fold · 131,835 | +1.68 | +1.48 | +14.8 | +10.4 |
| Test · 40,008 | +2.45 | +3.51 | +24.9 | +47.0 |
| All · 171,843 | +1.86 | +1.95 | +17.2 | +18.9 |

- **The two pooled gains are close, but the comparison is not matched.** The pooled Qini gain was +1.86 (+0.55 to +3.11) with 2,048 customers and +1.95 (+0.70 to +3.19) with every training customer. The full-sample model was lower out of fold and higher on test. Used as a ranking, the 2,048-customer estimate was already ahead of the baseline. Besides the sample, three things differ: the 2,048-customer estimate is one fit and the model averages ten, the estimate has a seed of its own, and it was trained without the tuning customers, which the model trains on. Each is compared with the baseline, and the difference between the two has no interval. These numbers therefore do not show how much the sample size matters.
- **The only fits with matching seeds cover one fold.** In the first fold, three seeds were fitted with 8,192 customers and with every training customer, with the same code and training customers. Qini was higher with every training customer for all three seeds, 2.57 on average against 2.24. That check was run to see how much the seed changes the ranking. It covers one fold of five and has no interval, so it suggests a larger sample helps and does not establish it. Fits with 2,048 customers and matching seeds in every fold and on test were not run. [Seed check](x5-comparison/stable-tabpfn-seed-check.csv)
- **Purchase history and the Qwen3 8B score on top of TabPFN.** Averaged over the two matched pairs, A changed TabPFN's Qini by +0.85 out of fold and −0.59 on test, and C by −0.20 and −0.04.

[Stored scores used alone](x5-comparison/stable-score-alone.csv) · [TabPFN notebook](../notebooks/retailhero_tabpfn_vs_causalpfn.ipynb)

## How much weight the pooled result can carry

The pooled comparison describes where the models stand at 10% reach. It does not confirm a lead.

- **It was chosen after the results were known.** The preregistered test is the one in the next section, and it did not confirm any claim.
- **The two stages differ at 10% reach.** CHAUN Original gained +9.0 out of fold and +42.6 on test; KANITE Original gained +7.8 out of fold and +49.6 on test; TabPFN Original gained +10.4 out of fold and +47.0 on test. The baseline's own 10% yield was 75.8 out of fold and 59.0 on test, which enlarges every 10% gain measured on test.
- **The customers are not fresh.** The out-of-fold customers were used to select each model's policy, and an earlier study had already evaluated these configurations on the test customers.
- **It depends on which bootstrap is used.** With customers resampled alone, 9 of the 27 policies have a pooled 10% interval above zero, all of them PTONet, CHAUN, KANITE, TabPFN and DA Learner policies. With the training seeds resampled as well, 6 do (PTONet AC, CHAUN AC, TabPFN Original, TabPFN C, TabPFN AC and DA Learner C). The second interval also carries the variation between training seeds, so it is the more cautious reading.
- **Nothing is adjusted for multiplicity.** 27 policies on two measures were compared with the baseline.
- **CHAUN's checkpoint loss was computed in chunks.** A refit with the loss on all tuning customers changes two of the 240 reported fits. It moves CHAUN Original's pooled 10% gain from +16.8 to +16.5 and leaves its test results unchanged. [The check](#a-check-on-chauns-checkpoint-loss)
- **Four models have no preregistered claim.** KANITE, TabPFN, X Learner and DA Learner were fitted in the same design after the test results were known, so all of their results are descriptive. 106 of KANITE's 240 fits were still improving slowly at the 50-epoch limit.

## Preregistered claims on the test customers

Eight Qini claims were written down, and every test prediction was locked, before any test outcome was read. None was confirmed. The claims cover PTONet, CHAUN and CausalPFN. KANITE, TabPFN, X Learner and DA Learner have none.

| Claim | Model | Test Qini gain | Holm p |
|---|---|---:|---:|
| Qwen3 8B score added to Original | PTONet | +0.99 | 0.76 |
| Qwen3 8B score added to Original | CHAUN | −0.88 | 1 |
| Qwen3 8B score added to Original | CausalPFN | −0.27 | 1 |
| Qwen3 8B score added to purchase history | PTONet | −0.11 | 1 |
| Qwen3 8B score added to purchase history | CHAUN | −1.00 | 1 |
| Qwen3 8B score added to purchase history | CausalPFN | −1.19 | 1 |
| Selected policy against CausalPFN Original | PTONet | −0.12 | 1 |
| Selected policy against CausalPFN Original | CHAUN | +1.77 | 0.70 |

On test Qini, three of the four PTONet configurations, all four CHAUN configurations, all four KANITE configurations, two of the three CausalPFN additions, all four TabPFN configurations, all four X Learner configurations and all four DA Learner configurations scored above the baseline, and the 95% interval excludes zero for TabPFN Original and TabPFN C. [Preregistration](x5-comparison/stable-preregistration.json) · [Test claims](x5-comparison/stable-test-claims.csv)

![Test Qini gain of every configuration of each model over CausalPFN Original.](x5-comparison/figures/stable-test-overview.png)

## What the added features and the LLM contribute

- **No addition qualified out of fold** for any model on any measure, after adjustment for the three additions. The rule uses the joint customer-and-seed bootstrap.
- **Purchase history (A) raised Qini in both stages for three of the seven models**: KANITE, CausalPFN and DA Learner. Averaged over the two matched pairs, A changed test Qini by +1.84 for PTONet, +0.95 for CausalPFN, +0.80 for KANITE, +0.10 for DA Learner, −0.35 for X Learner, −0.36 for CHAUN and −0.59 for TabPFN, and out-of-fold Qini by +0.85 for TabPFN, +0.54 for DA Learner, +0.36 for CausalPFN, +0.20 for KANITE, −0.14 for X Learner, −0.33 for CHAUN and −0.48 for PTONet. No A contrast was preregistered, and none qualified out of fold.
- **The Qwen3 8B score (C) raised Qini in both stages for two of the seven models**: PTONet and KANITE. It changed test Qini by +0.44 for PTONet, +0.33 for KANITE, +0.01 for X Learner, +0.00 for DA Learner, −0.04 for TabPFN, −0.73 for CausalPFN and −0.94 for CHAUN, and out-of-fold Qini by +0.21 for CHAUN, +0.14 for KANITE, +0.10 for PTONet, +0.06 for CausalPFN, −0.11 for DA Learner, −0.18 for X Learner and −0.20 for TabPFN. None of the six preregistered C claims was confirmed.
- **Each model's best addition on test was smaller on all customers.** Each model's best addition on test: PTONet A (+2.27 on test, +1.34 pooled), CHAUN A (+1.48 on test, +0.88 pooled), KANITE AC (+2.43 on test, +1.36 pooled), CausalPFN A (+1.41 on test, +0.67 pooled), TabPFN C (+3.44 on test, +1.71 pooled), X Learner C (+1.31 on test, +1.00 pooled) and DA Learner AC (+2.44 on test, +1.51 pooled).
- **The Qwen3 8B score used alone as a ranking** gained −0.21 Qini (−1.94 to +1.51) and −9.4 buyers per 1,000 SMS at 10% reach (−28.8 to +7.9) over the baseline on all customers.
- **The direct Qwen3 8B prompt was behind the baseline** on test: −0.79 Qini, −10.3 buyers per 1,000 SMS at 10% reach and −14.1 at 30%. It shared 14% of its top-10% targets with the baseline.
- **Neither block is a fair test of its idea.** A's encoder was trained to predict the next basket's spend, and C's adapter saw 8,192 customers once. A larger adapter sample and an encoder trained on the response to earlier campaigns were not tried.

![Extra incremental buyers over CausalPFN Original at every campaign size, for each configuration.](x5-comparison/figures/stable-test-reach.png)

## Study design

Of 140,027 training customers, 8,192 were reserved to train a single Qwen3 8B adapter, which was then held fixed. The other 131,835 formed five folds for out-of-fold selection. The claims were tested on 40,008 separate customers.

Each model has the four configurations described above.

The out-of-fold selection adjusts for the three additions reported here. The preregistered selection covered fifteen additions, because the runs also fitted two feature blocks that are not reported, and it chose Original for every model as well. [What we tried](#what-we-tried)

PTONet, CHAUN and KANITE train for up to 50 epochs on ten seeds and keep the epoch with the lowest loss on the tuning customers. X Learner and DA Learner fit random forests with the same ten seeds. Each ten-seed policy averages a customer's rank over the seeds. TabPFN has no training epochs and is fitted with the same ten seeds, which set its inner folds and its boosted regressor. CausalPFN has no training epochs and is fitted once. Customers are ranked within their fold or within the test cohort. The pooled comparison computes each measure inside the five folds and the test cohort and averages the six groups by customer count.

The same ten training seeds serve every ten-seed model: 82718 and 20261123 to 20261201. The single fits use 82718. [Experiment design](../experiments/retailhero_abcd/README.md) · [Fit records](x5-comparison/stable-fits.csv) · [KANITE fit records](x5-comparison/stable-kanite-fits.csv) · [Added models' fit records](x5-comparison/stable-added-fits.csv)

## What we tried

The sections above report the final design. This section is the record of how the study reached it: what was tried, what each attempt showed and where it stands now.

| What we tried | What it showed | Where it stands |
|---|---|---|
| **An earlier ten-seed study** that chose each checkpoint by its tuning yield at one reach. | A checkpoint could win on noise, and its selections were not confirmed by this study. | Replaced by the design on this page: checkpoints chosen by loss, additions selected out of fold and claims locked before the test outcomes were read. Its feature run is reused and counted in the compute time. Its model fits are not. |
| **Sixteen configurations from four feature blocks.** Besides A and C, the preregistered runs fitted block B, a TabPFN uplift estimate whose purchase models each saw 2,048 customers, and block D, four arithmetic formulas. | No configuration with B or D qualified out of fold for any model. Adjusted for all fifteen additions, the selection chose Original for every model, as it does when adjusted for three. Fewer additions give slightly higher bounds, and none crosses zero. | Not reported. No preregistered claim involved B or D, and D's formulas would have to be generated again before they could be interpreted. The fits remain in the run folders. |
| **Four more models in the same design.** KANITE after the test results were known. X Learner and DA Learner after a reviewer noted that CausalPFN was not the strongest method in its authors' own X5 benchmark. TabPFN as described in the next row. | Against the baseline, the pooled Qini interval is above zero for TabPFN and X Learner. No model's pooled Qini interval is above X Learner's or DA Learner's, and CausalPFN Original's is below X Learner's. | Reported above as descriptive results, without preregistered claims. |
| **TabPFN as a model, not a feature.** A reviewer asked whether 2,048 customers were too few for block B to show anything, so the same recipe was fitted as a model whose purchase models see every training customer. | The pooled Qini gain was +1.86 with 2,048 customers and +1.95 with every training customer. The two fits also differ in seed, seed count and training customers, so the effect of the sample size is not isolated. In the one fold with matching seeds, Qini was higher with every training customer for all three seeds, 2.57 on average against 2.24. | TabPFN is reported as a model. The 2,048-customer estimate appears only in [How much TabPFN's sample size matters](#how-much-tabpfns-sample-size-matters). |
| **One TabPFN fit per configuration on the workstation**, in 2 h 1 min. The test fits took a sample of 35,170 of about 44,000 customers, because the whole sample ran out of the card's 16 GB. | Test Qini gain +3.72 (+1.00 to +6.34) and pooled Qini gain +2.03 (+0.77 to +3.27). The pooled 10% yield gain was +14.4, with an interval including zero (−0.24 to +28.84). | Replaced by ten seeds and every training customer on a rented A100 with 80 GB, in 1 h 28 min: +3.51 (+0.81 to +6.11) on test, +1.95 (+0.70 to +3.19) pooled, and a pooled 10% yield gain of +18.9 with an interval above zero (+3.99 to +33.26). The single fits are neither reported nor counted in the compute time. |
| **A three-seed check of TabPFN** in the first fold, before the ten-seed fits. | The three rankings had rank correlations of 0.991 to 0.994 and Qini of 2.53 to 2.63. | Superseded by the ten-seed fits, where one seed's mean lead and the ensemble's differ by 0.02 Qini on test. [TabPFN seed check](x5-comparison/stable-tabpfn-seed-check.csv) |
| **Two more seeds of CausalPFN Original**, to see whether the single-fit baseline is at a disadvantage against ten-seed ensembles. | All three fits ranked every customer identically. | The baseline stays a single fit. [Ensemble or single fit](#ensemble-or-single-fit) |
| **Holm-adjusted p-values for the pooled comparison.** | The pooled comparison was chosen after the results were known, and a p-value for such a comparison overstates the evidence. | Removed. The pooled comparison is given with intervals only. |
| **A refit of CHAUN with the checkpoint loss on all tuning customers**, after the chunked loss was found to differ from it. | Seven of 960 fits keep a different epoch, two of them among the 240 reported. No test result and no conclusion changes. | A sensitivity check beside the preregistered fits, which stay as reported. Details below. |

Not tried: TabPFN fits with 2,048 customers and the model's seeds in every fold and on test, which would isolate the effect of its sample size; a larger training sample for the Qwen3 8B adapter; other wordings of its prompt; and a purchase-history encoder trained on the response to earlier campaigns. [How C was checked](#how-c-was-checked)

Pages of the earlier study: [Earlier ten-seed study](archive/x5-earlier-ten-seed-study.md) · [PTONet](archive/x5-causalpfn-vs-ptonet.md) · [CHAUN](archive/x5-causalpfn-vs-chaun.md) · [KANITE five-seed benchmark](archive/x5-causalpfn-vs-kanite.md) · [Archived summary notebook](../notebooks/archive/retailhero_earlier_studies_summary.ipynb) · [Archived PTONet notebook](../notebooks/archive/retailhero_ptonet_earlier_studies.ipynb) · [Archived CHAUN notebook](../notebooks/archive/retailhero_chaun_earlier_studies.ipynb)

### A check on CHAUN's checkpoint loss

CHAUN keeps the epoch with the lowest loss on the tuning customers. The study computed that loss in chunks of 4,096 customers and averaged the chunks. CHAUN's loss includes a balance penalty that squares a mean over customers, so the average of the chunk penalties is not the penalty on all tuning customers. PTONet's loss is a plain per-customer mean and KANITE's was computed on all tuning customers at once, so only CHAUN is affected.

All 960 CHAUN fits of the preregistered run were trained again from the same seeds, with the loss computed on all tuning customers at once. Each refit first reproduced its published fit exactly: the same loss at every epoch, the same epoch and the same predictions. The checkpoint is therefore the only thing that can differ.

- **Seven of 960 fits keep a different epoch.** Two of them are among the 240 fits reported here: two seeds of Original in fold 1.
- **No reported test-stage fit changed**, so every CHAUN result on the 40,008 test customers stands as published.
- **Only Original moves, and only slightly.** Across the four configurations the largest change is 0.09 Qini and 0.5 buyers per 1,000 SMS at 10% reach.
- **No conclusion changes.** No addition qualifies out of fold with the corrected checkpoints. The lower end of the pooled Qini interval for Original moves from −0.04 to +0.00.

| CHAUN Original against the baseline | Published | With the loss on all tuning customers |
|---|---:|---:|
| Out-of-fold Qini gain | +1.27 | +1.36 |
| Out-of-fold 10% yield gain | +9.00 | +8.53 |
| Pooled 10% yield gain, customers resampled | +16.83 (+0.67 to +30.19) | +16.47 (+0.28 to +30.07) |
| Pooled 10% yield gain, customers and seeds resampled | +16.83 (−1.42 to +30.47) | +16.47 (−1.42 to +30.67) |
| Pooled Qini gain, customers and seeds resampled | +1.39 (−0.04 to +2.63) | +1.46 (+0.00 to +2.67) |
| Test Qini gain | +1.77 (−1.26 to +4.41) | unchanged |

The tables, charts and notebooks keep the preregistered run, whose CHAUN predictions were locked before any test outcome was read. The corrected fits are a sensitivity check beside it. The trainer now computes CHAUN's loss on all tuning customers by default, so any new CHAUN fit uses the corrected rule. Its `--published-rule` option keeps the chunked loss for reproducing the published fits. The refit took 1 h 12 min on the CPU with 24 worker processes and is not part of the compute total below.

[Published and corrected gains](x5-comparison/stable-chaun-whole-tune-comparison.csv) · [Each fit's epoch under both rules](x5-comparison/stable-chaun-whole-tune-fits.csv) · [Trainer](../experiments/retailhero_abcd/stable_hosts.py) · [Refit](../experiments/retailhero_abcd/stable_chaun_tune_loss.py) · [Scoring](../experiments/retailhero_abcd/stable_chaun_tune_loss_scores.py)

## Compute time and environment

The results on this page took about **15 h 35 min** of wall-clock time: 14 h 7 min on one workstation, in five runs, and 1 h 28 min on a rented GPU for the TabPFN fits. The Qwen3 8B score is the largest cost: about 9 hours 20 minutes across the first two runs.

| Run | What it did | Wall-clock time |
|---|---|---:|
| Feature run, 30 November | Built A and C for the 131,835 out-of-fold customers | 7 h 47 min |
| Preregistered run, 1 December | Test features, the PTONet, CHAUN and CausalPFN fits and both scoring steps | 2 h 45 min |
| KANITE run, 1 December | The KANITE fits | 1 h 48 min |
| Classical run, 2 December | The X Learner and DA Learner fits | 1 h 9 min |
| Seed-check run, 2 December | The TabPFN seed check and the CausalPFN seed check | 38 min |
| TabPFN run, 2 December, rented GPU | The TabPFN fits with ten seeds | 1 h 28 min |

| Step | Fits reported here | Device | Wall-clock time |
|---|---:|---|---:|
| **Feature run** | | | **7 h 47 min** |
| A for the five folds, with the 2,048-customer TabPFN estimate | | CPU and GPU | 9 min |
| C: training the Qwen3 8B adapter on 8,192 customers | | GPU | 11 min |
| C: scoring 131,835 out-of-fold customers | | GPU | 5 h 18 min |
| C: adapter-size check with three smaller adapters | | GPU | 2 h 6 min |
| **Preregistered run** | **504** | | **2 h 45 min** |
| Test features: A 8 min, the 2,048-customer TabPFN estimate 6 min, C 1 h 44 min of scoring 40,008 customers | | CPU and GPU | 1 h 52 min |
| PTONet and CHAUN, out of fold | 400 | CPU | 1 h 42 min |
| CausalPFN, out of fold | 20 | CPU fit, GPU inference | 1 h 26 min |
| PTONet and CHAUN, test stage | 80 | CPU | 28 min |
| CausalPFN, test stage | 4 | CPU fit, GPU inference | 8 min |
| Out-of-fold scoring with 5,000 resamples | | CPU | 4 min |
| Test scoring with 5,000 resamples | | CPU | 2 min |
| **KANITE run**, out of fold and test stage | **240** | CPU | **1 h 48 min** |
| **Classical run**: X Learner and DA Learner, out of fold and test stage | **480** | CPU, 30 fits at a time | **1 h 9 min** |
| **Seed-check run** | | | **38 min** |
| TabPFN seed check: three seeds at two sample sizes in the first fold | | GPU | 19 min |
| CausalPFN seed check: 12 more fits of Original | | CPU fit, GPU inference | 19 min |
| **TabPFN run**: ten seeds, out of fold and test stage, every training customer in each purchase model's sample | **240** | Rented GPU, three fits at a time | **1 h 28 min** |

Steps inside a run overlapped, so the rows of the preregistered run add up to more than its total. The preregistered and KANITE fitting steps also fitted twelve configurations that are not reported, so each ran four times the fits listed and its time covers all of them. The neural models ran 24 fits at a time, which is why the out-of-fold fits finish in under two hours. The times come from the timestamps of the saved fits and logs and are accurate to about a minute. The descriptive scoring, which covers the views by campaign size, the pooled comparison and the four models without preregistered claims, took a few minutes per script, and the selection bounds for the four configurations took 19 minutes. The notebooks and this page read the published tables and run on CPU in seconds. Three pieces of work are outside the total: the CHAUN refit, the first TabPFN fits and the earlier study's model fits. [What we tried](#what-we-tried)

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

[Fit records](x5-comparison/stable-fits.csv) · [KANITE fit records](x5-comparison/stable-kanite-fits.csv) · [Added models' fit records](x5-comparison/stable-added-fits.csv)

## Where to read more

| Question | Notebook |
|---|---|
| The presentation version: CausalPFN baseline, TabPFN as Model 1, the two augmentations and PTONet | [Semester 1 presentation](semester-1-presentation.md) |
| The short version for the class: CausalPFN against its variants, PTONet, TabPFN, X Learner and DA Learner | [Semester 1 summary](semester-1-summary.md) · [Notebook](../notebooks/retailhero_semester_1_summary.ipynb) |
| All seven models side by side | [Model summary](../notebooks/retailhero_model_summary.ipynb) |
| PTONet in detail | [PTONet](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) |
| CHAUN in detail | [CHAUN](../notebooks/retailhero_chaun_vs_causalpfn.ipynb) |
| KANITE in detail | [KANITE](../notebooks/retailhero_kanite_vs_causalpfn.ipynb) |
| CausalPFN with added features | [CausalPFN additions](../notebooks/retailhero_causalpfn_augmented_vs_causalpfn.ipynb) |
| TabPFN as an uplift model | [TabPFN](../notebooks/retailhero_tabpfn_vs_causalpfn.ipynb) |
| X Learner in detail | [X Learner](../notebooks/retailhero_xlearner_vs_causalpfn.ipynb) |
| DA Learner in detail | [DA Learner](../notebooks/retailhero_dalearner_vs_causalpfn.ipynb) |
| CausalPFN's published X5 benchmark | [Table 7 comparison](baseline_results/x5.md) |

Each scoring script reproduces published contrasts from the same resamples before it scores anything new. `python experiments/retailhero_abcd/comparison_figures.py --stable` copies the four charts on this page from the executed model summary.
