# Semester 2 Models

**Status:** draft for review by Jim. Overview, order and open questions: [README.md](README.md).

| | Name | Type | Research gap |
|---|---|---|---|
| Baseline | CausalPFN | Pretrained causal transformer | — |
| Model 1 | **TabDR** | Table transformer (TabPFN) + doubly robust learner | G2 |
| Model 2 | **TFM-Ensemble** | Two table transformers (TabPFN + TabICL) | G2 |
| Model 3 | **SeqUplift** | Purchase-sequence transformer | G3, G5 |
| Model 4 | **TextUplift** | LLM (Qwen3) reading customer text profiles | G4 |
| Stretch | **CausalPFN-FT** | Causal transformer fine-tuned on real data | G1 |

The gaps G1–G5 are defined in [README.md](README.md#3-research-gaps).

---

## 1. Shared recipe: doubly robust uplift

Models 1–4 share one recipe, already implemented as `dr_fit` in [experiments/retailhero_abcd/tabular.py](../../experiments/retailhero_abcd/tabular.py):

```
customer representation ──► outcome model, SMS arm      ─┐
                        └─► outcome model, no-SMS arm   ─┼─► doubly robust targets (cross-fitted formula) ─► final regressor ─► uplift score
                                       observed SMS + purchase ┘
```

- **Outcome models** predict the chance of buying with and without the SMS.
- **Doubly robust targets** correct those predictions with what each training customer actually did. The SMS was sent at random to half the customers, so the correction is exact in expectation even if the outcome models are somewhat wrong. Cross-fitting means a customer's target never uses a model that saw that customer.
- **Final regressor** learns the uplift score from the customer representation.

The models differ only in the **customer representation** (what the model sees) and the **outcome model** (which transformer predicts purchase). So any gain comes from the part that changed.

## 2. Model 1: TabDR (TabPFN doubly robust uplift)

**What it is now:** two frozen TabPFN classifiers (`tabpfn` 10.0.0, checkpoint `tabpfn-v3.5-20260909`) predict purchase with and without the SMS from six pre-SMS loyalty fields. A `HistGradientBoostingRegressor` learns the final score. 10 seeds, ranks averaged. Qini 4.31 on all customers.

**Changes for Semester 2:**

| Change | Why |
|---|---|
| Replace the final `HistGradientBoostingRegressor` with `TabPFNRegressor` | The boosted tree is traditional ML. With this change every learned part is a transformer. Results change, so re-run and re-report |
| Pre-register a claim, then test on fresh customers | TabPFN was chosen after the test results were known, so its Semester 1 result is descriptive |
| Report CUPED-adjusted intervals | Narrows intervals (see `jimhe/semester-1-compute-time`) |
| Read inputs from the gold layer | Ties the model to the pipeline; needed for live scoring |

**Gap:** G2, how to turn a general table transformer into an uplift model.
**Fallback:** if the TabPFN regressor is worse, report both final stages and the trade-off.

## 3. Model 2: TFM-Ensemble (TabPFN + TabICL)

**What:** the TabDR recipe with **TabICL** as the outcome model ([arXiv 2502.05564](https://arxiv.org/abs/2502.05564), ICML 2025), then the average of the TabPFN and TabICL ranks. TFM stands for tabular foundation model.

**Why TabICL:**
- It is a pretrained table transformer built for large tables, up to 500K rows on ordinary GPUs.
- On datasets above 10K rows, it beat TabPFNv2 and CatBoost in its paper. Our fits use about 35–44K customers.
- It should remove our dependence on an 80 GB GPU.

**Robustness:** averaging two models and ten seeds reduces dependence on any one model's errors.
**Gap:** G2, whether combining tabular foundation models makes uplift more stable.
**Fallback:** if TabICL alone is worse, the ensemble is still reported.
**To check:** TabICL is a classifier, so the final regressor stays `TabPFNRegressor`.

## 4. Model 3: SeqUplift (purchase-sequence transformer)

**What:**
1. A transformer encoder reads each customer's baskets in time order. It is pretrained with self-supervision using CoLES ([pytorch-lifestream](https://github.com/pytorch-lifestream/pytorch-lifestream)), with the library's transformer encoder instead of its default RNN.
2. Each customer's vector is added to the six fields as the TabDR input.

**Why:** the 45.8M purchase rows are our largest unused source of information. Semester 1's basket encoder (block A) was trained to predict next-basket spend and did not help. CoLES is an established method for exactly this kind of data.

**Robustness:**
- The encoder is pretrained without any test customers.
- Sequences come from the gold pipeline (`features/sequences.py`), not raw CSVs.
- Live sequences from the streaming consumer must give the same scores as batch sequences.

**Gaps:** G3, and the deployment part of G5 through the live check.
**Fallback:** if the vectors do not help, report that purchase history adds nothing beyond the summary fields, compared with Semester 1 block A.
**To check:** whether the CoLES paper's "Retail" benchmark is X5 RetailHero.

## 5. Model 4: TextUplift (LLM reading customer profiles)

**What:**
1. Write each customer as a short text profile from their features, for example: *"Shops about twice a week, spending has dropped over the last month, collects points but rarely redeems them, about a third of purchases are own-brand."*
2. Qwen3 turns the profile into a vector. Two options to compare: a plain Qwen3 embedding, and Qwen3 fine-tuned with LoRA to predict purchase from the profile.
3. The vector is added to the TabDR input.

**Why this design:**
- Semester 1 asked Qwen3 to **score** each customer directly, and it was no better than the baseline. Here the LLM only **reads and summarizes**; the proven uplift recipe makes the decision.
- In X5, product names and categories are hashed IDs (EDA finding 13), so profiles describe behaviour, not product meaning. On Hillstrom, the fields are readable (merchandise type, channel, area), so the profiles carry more meaning there.

**Robustness:** compare the same TabDR model **with and without** the LLM vector, on the same customers and seeds, to show exactly what the LLM adds.
**Gap:** G4, how an LLM can contribute to uplift when direct scoring fails.
**Fallback:** report the plain-embedding and fine-tuned versions side by side; a clear "the LLM adds nothing on numeric retail data" is still a finding.
**Compute:** scoring all customers with Qwen3 8B took about 7 h in Semester 1. A smaller Qwen3 may be enough for embeddings.

No retrieval (RAG) is used in this model. RAG belongs only to the application: [application.md](application.md).

## 6. Stretch: CausalPFN-FT (fine-tuned causal transformer)

**What:** start from CausalPFN's weights and fine-tune on X5 training customers, using the doubly robust targets as the training signal.
**Gap:** G1 directly: does a causal transformer improve once it sees real data?
**Do it only if** Models 1–3 are on schedule.

## 7. Robustness rules for every model

| Rule | Guards against |
|---|---|
| Pre-register each claim in `preregistration/` before reading any test outcome | Choosing the winner after seeing results |
| 10 seeds, ranks averaged; single-seed results also reported | A result that is luck |
| CUPED-adjusted intervals | Bands too wide to separate models |
| Second dataset (Hillstrom or Criteo) for Model 1 and the best of Models 2–4 | Results that only hold on X5 |
| Top-10% overlap across seeds | Unstable rankings |
| Calibration: predicted vs. observed uplift by decile | Right order, wrong size |
| Same score from live and batch features | Works offline, breaks in production |
| Every model writes the harness predictions table; only `eval/harness.py` scores | Inconsistent metrics |
| Every model is compared with both CausalPFN and Model 1 | Beating only a weak baseline |
