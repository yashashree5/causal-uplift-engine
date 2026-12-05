# Semester 2 Model Plan (proposal for review)

**Status:** draft for review by Jim. Nothing here has been run. Decisions needed are in Section 9.
**Constraint from the professor:** our models must be built on transformers or LLMs, not traditional ML. Classical learners (X Learner, DA Learner) may appear only as reference comparisons.

Background: [PROJECT_PLAN.md](PROJECT_PLAN.md) · Semester 1 results: [semester-1-presentation.md](../reports/semester-1-presentation.md)

---

## 1. Summary

| | Name | Type | Research gap |
|---|---|---|---|
| Baseline | CausalPFN | Pretrained causal transformer | — |
| Model 1 | **TabDR** | Pretrained table transformer + doubly robust learner | G2 |
| Model 2 | **TFM-Ensemble** | Two pretrained table transformers (TabPFN + TabICL) | G2 |
| Model 3 | **SeqUplift** | Purchase-sequence transformer | G3, G5 |
| Model 4 | **RAG-Uplift** | LLM with retrieved similar customers | G4 |
| Stretch | **CausalPFN-FT** | Causal transformer fine-tuned on real data | G1 |

**Contribution in one sentence:** a robust uplift system built entirely on transformers and LLMs (table, sequence and language models combined with doubly robust estimation), tested with pre-registered claims and checked to give the same scores on live streaming data.

## 2. Research gaps

| # | Gap | Evidence |
|---|---|---|
| G1 | Causal transformers such as CausalPFN are pretrained only on synthetic data and are weak on real marketing data | Semester 1: CausalPFN (Qini 2.36) lost to TabPFN (4.31) and to X Learner (3.85) |
| G2 | Tabular foundation models were not designed for uplift; how to use them for it is barely studied | They predict outcomes, not effects |
| G3 | Uplift models mostly use static summary features and ignore purchase sequences | Semester 1 models used six summary fields; our next-spend basket encoder (block A) did not help |
| G4 | LLMs scoring uplift directly do not work, and it is unclear how an LLM should be used for uplift | Semester 1 Qwen3 8B score alone: −0.21 Qini (−1.94 to +1.51) |
| G5 | Uplift results are rarely tested for robustness: seeds, held-out tests, pre-registration, live deployment | Semester 1 PTONet led out of fold and was level with the baseline on test |

## 3. Shared building block: the doubly robust recipe

Models 1–4 share one recipe, already implemented as `dr_fit` in [experiments/retailhero_abcd/tabular.py](../experiments/retailhero_abcd/tabular.py):

```
customer representation ──► outcome model, SMS arm      ─┐
                        └─► outcome model, no-SMS arm   ─┼─► doubly robust targets (cross-fitted, a formula) ─► final regressor ─► uplift score
                                                          observed SMS + purchase ┘
```

The models differ in the **customer representation** (what the model sees) and the **outcome model** (which transformer predicts purchase). Using one recipe means any gain comes from the part that changed.

## 4. The models

### Model 1: TabDR (TabPFN doubly robust uplift)

- **What:** two frozen TabPFN classifiers predict purchase with and without the SMS. Cross-fitted doubly robust targets are computed from them, and a final regressor learns the uplift score. 10 seeds, ranks averaged.
- **Change 1: all-transformer final stage.** The current final stage is `HistGradientBoostingRegressor`, which is traditional ML. Replace it with `TabPFNRegressor`. This changes the results, so Model 1 must be re-run and re-reported.
- **Change 2: pre-registration.** TabPFN was chosen after the test results were known. Register a claim (metric, expected gain, customers) before testing on fresh customers.
- **Change 3: CUPED intervals**, as in `jimhe/semester-1-compute-time`.
- **Gap:** G2.
- **Fallback:** if the TabPFN regressor is worse, report both final stages and explain the trade-off.

### Model 2: TFM-Ensemble (TabPFN + TabICL)

- **What:** the TabDR recipe with TabICL ([arXiv 2502.05564](https://arxiv.org/abs/2502.05564), ICML 2025) as the outcome model, then the average of the TabPFN and TabICL ranks.
- **Why TabICL:** it is built for large tables (up to 500K rows) and on datasets above 10K rows it beat TabPFNv2 and CatBoost in its paper. Our fits use about 35–44K customers. It should also remove the need for an 80 GB GPU.
- **Robustness:** averaging across two models and ten seeds reduces dependence on any one model's errors.
- **Gap:** G2.
- **Fallback:** if TabICL alone is worse, the ensemble result is still reported.
- **To check:** TabICL is a classifier; the final regressor stays TabPFN.

### Model 3: SeqUplift (purchase-sequence transformer)

- **What:** a transformer encoder reads each customer's baskets in time order. It is pretrained with self-supervision (CoLES, [pytorch-lifestream](https://github.com/pytorch-lifestream/pytorch-lifestream), transformer encoder instead of the default RNN). Its customer vector is added to the TabDR input.
- **Why:** the 45.8M purchase rows are our largest unused source of information.
- **Robustness:**
  - The encoder is pretrained without test customers.
  - Sequences come from the gold pipeline (`features/sequences.py`), not raw CSVs.
  - Live sequences from the streaming consumer must give the same scores as batch sequences.
- **Gaps:** G3; the live check covers the deployment part of G5.
- **Fallback:** if the vectors do not help, report that purchase history adds nothing beyond the summary fields. Compare with Semester 1 block A.
- **To check:** whether the CoLES paper's "Retail" benchmark is X5 RetailHero.

### Model 4: RAG-Uplift (retrieval-augmented LLM)

- **Why not "LLM understands products":** in X5, product names and categories are hashed IDs (EDA finding 13), so an LLM cannot read product meaning.
- **Why Semester 1's LLM likely failed:** Qwen3 scored each customer alone, with nothing to compare against.
- **What:**
  1. Write each customer as a short text profile from their features: visit frequency, spend trend, points use, own-brand and alcohol share.
  2. **Retrieve** the K most similar customers who got the SMS and the K most similar who did not, with whether they bought. Retrieval uses vectors from Model 3 or the summary fields.
  3. Put the profile and the retrieved neighbours in the prompt.
  4. A LoRA-fine-tuned Qwen3 predicts purchase with and without the SMS. Its predictions feed the doubly robust recipe.
- **Robustness:**
  - Neighbours come only from the training customers of the same fold. Add a leakage unit test that fails on a deliberately leaky retrieval.
  - Compare the same model **with and without** retrieval, to show what retrieval adds.
- **Gap:** G4. It asks whether an LLM can reason about effects when shown retrieved treated and control examples.
- **Fallback:** use Qwen3 only to embed the text profile, and feed that vector into TabDR.
- **Note:** this is the riskiest model and the most compute-heavy (scoring all customers took about 7 h in Semester 1). Text profiles are more meaningful on Hillstrom, whose fields are readable (merchandise type, channel, area).

### Stretch: CausalPFN-FT (fine-tuned causal transformer)

- **What:** start from CausalPFN's weights and fine-tune on X5 training customers, using doubly robust targets as the training signal.
- **Gap:** G1 directly: does a causal transformer improve once it sees real data?
- **Do it only if** Models 1–3 are on schedule.

## 5. Robustness rules for every model

| Rule | Guards against |
|---|---|
| Pre-register each claim in `preregistration/` before reading any test outcome | Choosing the winner after seeing results |
| 10 seeds, ranks averaged; single-seed results also reported | A result that is luck |
| CUPED-adjusted intervals | Bands too wide to separate models |
| Second dataset (Hillstrom or Criteo) | Results that only hold on X5 |
| Top-10% overlap across seeds | Unstable rankings |
| Calibration: predicted vs. observed uplift by decile | Right order, wrong size |
| Same score from live and batch features | Works offline, breaks in production |
| Every model writes the harness predictions table; only `eval/harness.py` scores | Inconsistent metrics |

## 6. Optional application layer: RAG and agent

This layer does **not** change any model's score. It makes the system usable and gives a demo. Build it only after Models 1–3 have results.

### Uplift Analyst Agent

A marketer asks a question in plain language. The agent answers using tools that return real numbers, plus RAG over our documentation.

```
Marketer: "Who should get the SMS if we can text 20% of customers?"
   │
   ▼
Agent (LLM, e.g. Qwen3) ── plans which tools to call
   │
   ├── tool: get_scores(model, cutoff)          → uplift scores from the model outputs
   ├── tool: plan_campaign(budget_pct)          → top customers, expected extra buyers + interval (from eval harness)
   ├── tool: segment_summary(segment)           → uplift by age, spend tier, etc.
   ├── tool: compare_models(a, b)               → paired bootstrap result
   └── RAG: search docs                         → feature definitions, EDA findings, report caveats, preregistrations
   │
   ▼
Answer: who to text, expected extra buyers with interval, which model, caveats, sources
```

**RAG knowledge base:** [features/DICTIONARY.md](../features/DICTIONARY.md), [eda/FINDINGS.md](../eda/FINDINGS.md), `reports/`, preregistrations, model cards.

**Guardrails:**
- Every number in an answer must come from a tool call, never from the LLM itself.
- The agent never sees test-customer outcomes.
- Answers cite the documents they used.

**How to evaluate the agent:** a fixed set of about 30 questions with known answers. Check that the numbers match the tools exactly and the citations are correct. Report the pass rate.

### RAG inside a model vs. RAG in the agent

| | Where | Purpose | Affects Qini? |
|---|---|---|---|
| Retrieval of similar customers | Inside Model 4 | Better predictions | Yes |
| Retrieval over documents | Inside the agent | Grounded explanations | No |

## 7. Proposed repository structure

The Semester 1 study stays in `experiments/retailhero_abcd/` as the archive. New work goes in:

```
models/
  common/            dr.py (cross-fitted doubly robust recipe), predictions writer
  tabdr/             Model 1
  tfm_ensemble/      Model 2
  sequplift/         Model 3 (encoder pretraining + features)
  rag_uplift/        Model 4 (profiles, retriever, LLM fine-tuning)
  causalpfn_ft/      stretch
preregistration/     one JSON per claim, committed before testing
serving/
  score_batch.py     scores from gold features
  score_live.py      scores from the streaming consumer's snapshots
agent/               optional application layer
  tools/             get_scores, plan_campaign, segment_summary, compare_models
  rag/               document index and retriever
  app/               chat interface (e.g. Streamlit)
  evals/             fixed questions with expected answers
eval/                unchanged: the shared harness
```

`models/common/dr.py` is extracted from `dr_fit` so all four models share one implementation. The old kickoff scaffold `models/m1/` (retrieval transformer for Criteo) can be removed or archived.

## 8. Suggested order

1. Model 1 changes (all-transformer final stage, pre-registration). Everything else is compared with it.
2. Model 2. Reuses Model 1's recipe, so it is low effort.
3. Model 3. Needs the gold sequences, so it depends on wiring gold features into the models.
4. Model 4. Highest risk and compute; can use Model 3's vectors for retrieval.
5. Stretch and agent layer, if time allows.

## 9. Questions for Jim

1. Does `TabPFNRegressor` work as the final stage with our context sizes, and should both final stages be reported?
2. Is TabICL feasible on the workstation GPU (16 GB) for about 44K customers?
3. Is CoLES the right sequence method, or is there a better transformer for X5 baskets?
4. For RAG-Uplift: what K, and which representation to retrieve on? Is fine-tuning Qwen3 8B on the GPUs we have realistic, or should we use a smaller Qwen3?
5. Where do the fresh customers for the pre-registered tests come from? `uplift_test` has no labels.
6. Is CausalPFN fine-tuning feasible with the authors' code?
