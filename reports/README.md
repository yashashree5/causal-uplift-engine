# SMS targeting on RetailHero: four models against the CausalPFN baseline

No model is confirmed to beat CausalPFN with the six Original customer fields. None of the eight preregistered claims passed on the 40,008 test customers. On all 171,843 customers pooled, a post hoc check, CHAUN and KANITE each found about **17 more buyers per 1,000 SMS** than the baseline when a campaign contacts 10% of customers. The 95% interval for that gain is above zero when only customers are resampled (+0.7 to +30.2 for CHAUN, +1.5 to +31.0 for KANITE). It includes zero when the ten training seeds are resampled alongside the customers (−1.4 to +30.5 and −1.6 to +30.0). Adding the Qwen3 8B score did not improve any model, and the direct Qwen3 8B prompt was behind the baseline. [Executed model summary](../notebooks/retailhero_model_summary.ipynb)

## The eight feature configurations

Every model is fitted eight times, once for each combination of three optional feature blocks added to the same six starting fields. A configuration is named by the blocks it adds, so **AC** means Original plus A plus C, and **ABC** means all three.

**Original** is the six pre-SMS loyalty fields of each customer: `redeem_day`, `express_mean`, `express_total`, `points_month`, `spent_day` and `spent_after_redeem_day`. It is the starting point of every configuration and, on CausalPFN, the baseline of this report.

| Block | New columns | What it adds | How it is built |
|---|---:|---|---|
| **A** | 16 | Purchase history | A basket encoder is pretrained on each customer's chronological baskets to predict the next basket's spend decile. The embedding of the last basket before the SMS becomes 16 features. Pretraining uses no outcomes. |
| **B** | 1 | A tabular uplift estimate | Two TabPFN models estimate the purchase probability with and without an SMS, and a boosted regressor is fitted to the resulting doubly robust targets. Training customers receive cross-fitted values from three inner folds. |
| **C** | 1 | The LLM's uplift score | Qwen3 8B is fine-tuned with a LoRA adapter on 8,192 reserved customers to predict purchase, then frozen. It reads each customer's history twice, once with the SMS and once without, and C is the difference in predicted purchase probability. [Details](#how-c-is-built) |

- **The grid is every subset of the three blocks.** That gives Original, three single blocks, three pairs and ABC, eight in all. ABC has 24 columns: 6 + 16 + 1 + 1.
- **Each model sees the same inputs.** PTONet, CHAUN, KANITE and CausalPFN receive identical columns for a given configuration, so a difference between models is not a difference in features.
- **The grid separates the blocks.** Each block is present in four configurations and absent in the four that are otherwise identical. Averaging those four matched pairs gives the block's own contribution, and comparing AC with A shows whether C still helps once purchase history is included.
- **Blocks are built without the outcomes they will be scored on.** A and B are rebuilt inside each of the five folds from that fold's training customers, and again on the full training set for the test customers. C comes from the one adapter trained on customers outside all five folds.
- **A model adopts an addition only if it qualifies.** Out of fold, an addition qualifies when its gain over the model's own Original has a one-sided 95% lower bound above zero after adjustment for the seven additions. Otherwise the model keeps Original. No addition qualified for any model.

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
| Is a ranking by C alone any good? | About as good as the baseline | On test, ranking customers by C alone scored 3.54 Qini against 2.96 for the baseline, a gain of +0.58 with a 95% interval of −3.06 to +4.22. At 10% reach it found 65.1 buyers per 1,000 SMS against 59.0. |
| Does C help a model as an added feature? | No | None of the six preregistered C claims was confirmed. Averaged over the four matched pairs of configurations, C changed test Qini by −0.48 to +0.07 across the four models. |
| Is C stable? | Only moderately | Adapters trained on other samples of 2,048 customers agreed with the main adapter on 57% to 59% of the top 10% of customers. Scores also shift slightly with how customers are batched together. |

**What was checked about the prompt.** The checks are mechanical.

- No prompt was cut off. The longest is 358 tokens against a limit of 512.
- "Yes" and "No" are each a single token, so the readout compares exactly two values.
- The two scenarios differ by one sentence and nothing else.
- No outcome and no real SMS assignment appears in any prompt.

**What was not checked.**

- **Wording.** Only one prompt was ever used, so the report cannot say how much C depends on its phrasing.
- **Purchase prediction.** The adapter is trained to predict purchase, but how well it does so on held-out customers was not measured, because only the difference between the two probabilities was saved.

Two further checks would close these gaps, each taking about 20 minutes of GPU time on the 8,192 customers of the adapter-size check. The first scores them again, keeps both probabilities and reports how well they predict purchase. The second scores them with two or three rewordings of the prompt and reports how much the top 10% changes.

[Qwen3 8B alone on test](x5-comparison/stable-test-llm-alone-scores.csv) · [Adapter-size check](x5-comparison/qwen-adapter-size-audit.json) · [Test-customer scoring](../experiments/retailhero_abcd/stable_qwen_test.py)

[Configuration protocol](../experiments/retailhero_abcd/PROTOCOL.md)

## Each model's selected policy against the baseline

Every model selected Original out of fold, because no feature addition qualified. The table compares each model's Original with CausalPFN Original.

| Model | Test Qini gain | Test seeds ahead | Pooled 10% yield gain | Its 95% interval, customers resampled | Its 95% interval, customers and seeds resampled | Pooled Qini gain | Adjusted p (10% yield, Qini) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CHAUN | +1.77 (−1.26 to +4.41) | 10/10 | **+16.8** | +0.67 to +30.19 | −1.42 to +30.47 | +1.39 (−0.04 to +2.63) | 0.017, 0.017 |
| KANITE | +1.30 (−1.61 to +3.98) | 10/10 | **+17.5** | +1.49 to +31.00 | −1.60 to +30.02 | +0.84 (−0.57 to +2.16) | 0.011, 0.10 |
| PTONet | −0.12 (−2.97 to +2.66) | 3/10 | +11.5 | −4.37 to +26.29 | −4.61 to +28.02 | +1.06 (−0.42 to +2.41) | 0.14, 0.14 |

Qini averages incremental buyers per 1,000 customers above random targeting over reaches 1–100%. Yield is the randomized SMS group's purchase rate minus the control group's among targeted customers, per 1,000 SMS. Intervals are 95% bootstrap percentile intervals from 5,000 resamples. The Qini intervals resample the customers and the ten training seeds together. The 10% yield gain is shown with both kinds of interval because they disagree: with customers alone, the CHAUN and KANITE intervals are above zero, and with the seeds resampled as well, all three include zero. On the pooled customers the baseline found 71.9 incremental buyers per 1,000 SMS at 10% reach and scored 2.36 Qini. The p-values are one-sided and Holm-adjusted for testing the two measures together, and each is the larger of the two bootstraps' p-values. They come from a shifted bootstrap test, which reads the upper tail of the resampled gains, while a percentile interval's lower end reads the lower tail. At 10% reach the lower tail is the longer one, so a p-value can be below 0.05 while the joint interval includes zero. [Pooled comparison](x5-comparison/stable-pooled-versus-causalpfn.csv) · [KANITE pooled comparison](x5-comparison/stable-kanite-pooled-versus-causalpfn.csv) · [Test contrasts](x5-comparison/stable-test-scores.csv)

![Pooled gain over CausalPFN Original at 10% reach and on Qini for the summary's policies, with each stage's own gain.](x5-comparison/figures/stable-pooled-policies.png)

## How much weight the pooled result can carry

The pooled comparison supports a lead for the neural models at 10% reach. It does not confirm one.

- **It was chosen after the results were known.** The preregistered test is the one in the next section, and it did not confirm any claim.
- **The two stages disagree at 10% reach.** CHAUN Original gained +9.0 out of fold and +42.6 on test, and KANITE Original +7.8 and +49.6. The baseline's own 10% yield was 75.8 out of fold and 59.0 on test, which enlarges every 10% gain measured on test. On Qini the stages agree.
- **The customers are not fresh.** The out-of-fold customers were used to select each model's policy, and an earlier study had already evaluated these configurations on the test customers.
- **It depends on which bootstrap is used.** With customers resampled alone, six of the 31 policies have a pooled 10% interval above zero, all of them PTONet, CHAUN or KANITE policies. With the training seeds resampled as well, 2 do (PTONet AC and CHAUN AC), and the intervals of CHAUN Original and KANITE Original include zero. The second interval also carries the variation between training seeds, so it is the more cautious reading.
- **CHAUN's checkpoint loss was computed in chunks.** A refit with the loss on all tuning customers changes three of the 480 reported fits. It moves CHAUN Original's pooled 10% gain from +16.8 to +16.5 and leaves its test results unchanged. [The check](#a-check-on-chauns-checkpoint-loss)
- **KANITE joined afterwards.** It was fitted in the same design after the test results were known, so all of its results are descriptive. 199 of its 480 fits were still improving slowly at the 50-epoch limit.

## Preregistered claims on the test customers

Eight Qini claims were written down, and every test prediction was locked, before any test outcome was read. None was confirmed.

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

On test Qini, 6 of 8 PTONet configurations, 7 of 8 CHAUN configurations, all 8 KANITE configurations and 5 of 7 CausalPFN additions scored above the baseline, and every 95% interval includes zero. [Preregistration](x5-comparison/stable-preregistration.json) · [Test claims](x5-comparison/stable-test-claims.csv)

![Test Qini gain of every configuration of each model over CausalPFN Original.](x5-comparison/figures/stable-test-overview.png)

## What the added features and the LLM contribute

- **No addition qualified out of fold** for any model on any measure, after adjustment for the seven additions. The rule uses the joint customer-and-seed bootstrap.
- **The additions that led on test were mostly not the ones that led out of fold.** On test the leaders were KANITE AC (+2.43 Qini), PTONet AB (+2.37), CausalPFN AB (+1.74) and CHAUN A (+1.48). On all customers pooled they fell to +1.36, +1.47, +0.76 and +0.88. The additions that led out of fold were PTONet C, CHAUN B, KANITE ABC and CausalPFN AB, which gained +0.87, +1.38, +1.50 and +1.74 on test. Only for CausalPFN did the same addition lead in both stages.
- **The Qwen3 8B score added nothing reliable.** On test Qini it moved PTONet from −0.12 to +0.87 against the baseline, left KANITE at +1.33 against +1.30, moved CHAUN from +1.77 to +0.90 and put CausalPFN 0.27 below the baseline.
- **The direct Qwen3 8B prompt was behind the baseline** on test: −0.79 Qini, −10.3 buyers per 1,000 SMS at 10% reach and −14.1 at 30%. It shared 14% of its top-10% targets with the baseline.

![Extra incremental buyers over CausalPFN Original at every campaign size, for five groups of policies.](x5-comparison/figures/stable-test-reach.png)

## Study design

Of 140,027 training customers, 8,192 were reserved to train a single Qwen3 8B adapter, which was then held fixed. The other 131,835 formed five folds for out-of-fold selection. The claims were tested on 40,008 separate customers.

Each model has the eight configurations described at the top of this page.

**A fourth feature block is not reported.** The runs also fitted every configuration with a block of four arithmetic formulas. Its formulas have to be generated again before they can be interpreted, so this report and the notebooks leave it out, and the published tables hold the eight configurations above. No preregistered claim involved it. The out-of-fold bounds here adjust for the seven reported additions. The preregistered selection adjusted for all fifteen fitted additions and also chose Original for every model. Adjusting for fewer additions gives slightly higher bounds, and one of them crosses zero: on the customer-only bootstrap, which the selection rule does not use, KANITE ABC at 30% reach has a lower bound of +0.02 instead of −1.21. On the joint bootstrap its bound is −0.67.

PTONet, CHAUN and KANITE train for up to 50 epochs on ten seeds and keep the epoch with the lowest loss on the tuning customers. Each policy averages a customer's rank over the ten seeds. CausalPFN has no training epochs and is fitted once. Customers are ranked within their fold or within the test cohort. The pooled comparison computes each measure inside the five folds and the test cohort and averages the six groups by customer count.

The same ten training seeds serve every model: 82718 and 20261123 to 20261201. [Experiment design](../experiments/retailhero_abcd/README.md) · [Fit records](x5-comparison/stable-fits.csv) · [KANITE fit records](x5-comparison/stable-kanite-fits.csv)

## A check on CHAUN's checkpoint loss

CHAUN keeps the epoch with the lowest loss on the tuning customers. The study computed that loss in chunks of 4,096 customers and averaged the chunks. CHAUN's loss includes a balance penalty that squares a mean over customers, so the average of the chunk penalties is not the penalty on all tuning customers. PTONet's loss is a plain per-customer mean and KANITE's was computed on all tuning customers at once, so only CHAUN is affected.

All 960 CHAUN fits were trained again from the same seeds, with the loss computed on all tuning customers at once. Each refit first reproduced its published fit exactly: the same loss at every epoch, the same epoch and the same predictions. The checkpoint is therefore the only thing that can differ.

- **Seven of 960 fits keep a different epoch.** Three of them are among the 480 fits reported here: two seeds of Original in fold 1 and one seed of BC in fold 2.
- **No reported test-stage fit changed**, so every CHAUN result on the 40,008 test customers stands as published.
- **Only Original and BC move, and only slightly.** Across the eight configurations the largest change is 0.09 Qini and 1.2 buyers per 1,000 SMS at 10% reach.
- **No conclusion changes.** No addition qualifies out of fold with the corrected checkpoints. The same policies have intervals above zero, with one borderline exception: the lower end of the pooled Qini interval for Original moves from −0.04 to +0.00.

| CHAUN Original against the baseline | Published | With the loss on all tuning customers |
|---|---:|---:|
| Out-of-fold Qini gain | +1.27 | +1.36 |
| Out-of-fold 10% yield gain | +9.00 | +8.53 |
| Pooled 10% yield gain, customers resampled | +16.83 (+0.67 to +30.19) | +16.47 (+0.28 to +30.07) |
| Pooled 10% yield gain, customers and seeds resampled | +16.83 (−1.42 to +30.47) | +16.47 (−1.42 to +30.67) |
| Pooled Qini gain, customers and seeds resampled | +1.39 (−0.04 to +2.63) | +1.46 (+0.00 to +2.67) |
| Test Qini gain | +1.77 (−1.26 to +4.41) | unchanged |

The tables, charts and notebooks keep the preregistered run, whose CHAUN predictions were locked before any test outcome was read. The corrected fits are a sensitivity check beside it. The trainer now computes CHAUN's loss on all tuning customers by default, so any new CHAUN fit uses the corrected rule. Its `--published-rule` option keeps the chunked loss for reproducing the published fits. The refit took 1 h 12 min on the CPU with 24 worker processes and is not part of the totals below.

[Published and corrected gains](x5-comparison/stable-chaun-whole-tune-comparison.csv) · [Each fit's epoch under both rules](x5-comparison/stable-chaun-whole-tune-fits.csv) · [Trainer](../experiments/retailhero_abcd/stable_hosts.py) · [Refit](../experiments/retailhero_abcd/stable_chaun_tune_loss.py) · [Scoring](../experiments/retailhero_abcd/stable_chaun_tune_loss_scores.py)

## Compute time and environment

The results on this page took about **12 hours 20 minutes** of wall-clock time on one workstation, in three runs. The Qwen3 8B score is the largest cost: about 9 hours 20 minutes across the first two runs.

| Run | What it did | Wall-clock time |
|---|---|---:|
| Feature run, 30 November | Built A, B and C for the 131,835 out-of-fold customers | 7 h 47 min |
| Preregistered run, 1 December | Test features, the PTONet, CHAUN and CausalPFN fits and both scoring steps | 2 h 45 min |
| KANITE run, 1 December | The KANITE fits | 1 h 48 min |

| Step | Fits reported here | Device | Wall-clock time |
|---|---:|---|---:|
| **Feature run** | | | **7 h 47 min** |
| A and B for the five folds | | CPU and GPU | 9 min |
| C: training the Qwen3 8B adapter on 8,192 customers | | GPU | 11 min |
| C: scoring 131,835 out-of-fold customers | | GPU | 5 h 18 min |
| C: adapter-size check with three smaller adapters | | GPU | 2 h 6 min |
| **Preregistered run** | **1,008** | | **2 h 45 min** |
| Test features: A 8 min, B 6 min, C 1 h 44 min of scoring 40,008 customers | | CPU and GPU | 1 h 52 min |
| PTONet and CHAUN, out of fold | 800 | CPU | 1 h 42 min |
| CausalPFN, out of fold | 40 | CPU fit, GPU inference | 1 h 26 min |
| PTONet and CHAUN, test stage | 160 | CPU | 28 min |
| CausalPFN, test stage | 8 | CPU fit, GPU inference | 8 min |
| Out-of-fold scoring with 5,000 resamples | | CPU | 4 min |
| Test scoring with 5,000 resamples | | CPU | 2 min |
| **KANITE run**, out of fold and test stage | **480** | CPU | **1 h 48 min** |

Steps inside a run overlapped, so the rows of the preregistered run add up to more than its total. Each fitting step also fitted the configurations of the fourth block that is not reported, so it ran twice the fits listed and its time covers both halves. The neural models ran 24 fits at a time, which is why the out-of-fold fits finish in under two hours. The times come from the timestamps of the saved fits and logs and are accurate to about a minute. The feature run belongs to the earlier study, whose out-of-fold feature blocks the latest run reused. That study's own model fits, which the latest run replaced, are not counted. The later descriptive scoring, which covers the views by campaign size, the pooled comparison and KANITE, took a few minutes per script. The notebooks and this page read the published tables and run on CPU in seconds.

| Environment | |
|---|---|
| Processor | Intel Core i9-14900K, 24 cores and 32 threads |
| Memory | 64 GB |
| Graphics card | NVIDIA GeForce RTX 4080 SUPER, 16 GB |
| Operating system | Windows 10, build 19045 |
| Python | 3.10.19 |
| Libraries for fits and scoring | PyTorch 2.3.1 with CUDA 12.1, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, numba 0.68.1 |
| Libraries for Qwen3 8B | A separate environment: PyTorch 2.11.0 with CUDA 12.8, Transformers 5.10.0, PEFT 0.18.1, bitsandbytes 0.49.2. The model is loaded in 4-bit. |
| Parallelism | 24 worker processes for the neural fits, deterministic PyTorch algorithms, 16 to 24 threads for scoring |

[Fit records](x5-comparison/stable-fits.csv) · [KANITE fit records](x5-comparison/stable-kanite-fits.csv)

## Where to read more

| Question | Notebook |
|---|---|
| All four models side by side | [Model summary](../notebooks/retailhero_model_summary.ipynb) |
| PTONet in detail | [PTONet](../notebooks/retailhero_ptonet_vs_causalpfn.ipynb) |
| CHAUN in detail | [CHAUN](../notebooks/retailhero_chaun_vs_causalpfn.ipynb) |
| KANITE in detail | [KANITE](../notebooks/retailhero_kanite_vs_causalpfn.ipynb) |
| CausalPFN with added features | [CausalPFN additions](../notebooks/retailhero_causalpfn_augmented_vs_causalpfn.ipynb) |

Each scoring script reproduces published contrasts from the same resamples before it scores anything new. `python experiments/retailhero_abcd/comparison_figures.py --stable` copies the three charts on this page from the executed model summary.

## Earlier studies

The earlier ten-seed study chose each checkpoint by tuning yield at one reach, which let a checkpoint win on noise. Its selections were not confirmed by the latest run. Its pages are kept for reference. [Earlier ten-seed study](archive/x5-earlier-ten-seed-study.md) · [PTONet](archive/x5-causalpfn-vs-ptonet.md) · [CHAUN](archive/x5-causalpfn-vs-chaun.md) · [KANITE five-seed benchmark](archive/x5-causalpfn-vs-kanite.md) · [Archived summary notebook](../notebooks/archive/retailhero_earlier_studies_summary.ipynb) · [Archived PTONet notebook](../notebooks/archive/retailhero_ptonet_earlier_studies.ipynb) · [Archived CHAUN notebook](../notebooks/archive/retailhero_chaun_earlier_studies.ipynb)
