# Semester 2 Plan

**Status:** draft for team review (Jim reviews the models). Nothing here has been run yet.
**Constraint from the professor:** our models must be built on transformers or LLMs, not traditional ML. Classical learners (X Learner, DA Learner) appear only as reference comparisons.

| File | What it covers |
|---|---|
| [README.md](README.md) | This overview: goal, research gaps, lineup, order, owners, open questions |
| [models.md](models.md) | Model 1 changes, Models 2–4, the stretch model, robustness rules |
| [application.md](application.md) | The application: web app, AI assistant (agent + RAG), how it connects to the pipeline |

Background: [Project plan](../PROJECT_PLAN.md) · [Semester 1 presentation](../../reports/semester-1-presentation.md) · [Architecture](../architecture_x5_semester1.png)

---

## 1. Where Semester 1 left us

| Piece | Status |
|---|---|
| Data pipeline (Airflow: raw → bronze → silver → gold) | Built; silver and gold built locally |
| Cloud storage (GCS bucket with every layer) | Live on GCP, free tier |
| Streaming (Pub/Sub → Redis → live features) | Built and verified: 1,000 clients, 0 mismatches against gold |
| Baseline: CausalPFN | Done, Qini 2.36 |
| Model 1: TabPFN doubly robust learner | Done, Qini 4.31 (+1.95 over the baseline, interval +0.70 to +3.19) |

## 2. Goal for Semester 2

Build three more transformer/LLM uplift models, make Model 1 fully transformer-based, test every model robustly, and put them behind an application that runs on the live pipeline.

**Contribution in one sentence:** a robust uplift system built entirely on transformers and LLMs (table, sequence and language models combined with doubly robust estimation), tested with pre-registered claims and served from live streaming features through an application.

## 3. Research gaps

| # | Gap | Evidence from Semester 1 |
|---|---|---|
| G1 | Causal transformers such as CausalPFN are pretrained only on synthetic data and are weak on real marketing data | CausalPFN (2.36) lost to TabPFN (4.31) and X Learner (3.85) |
| G2 | Tabular foundation models were not designed for uplift; how to use them for it is barely studied | They predict outcomes, not effects |
| G3 | Uplift models mostly use static summary features and ignore purchase sequences | Our models used six summary fields; our next-spend basket encoder did not help |
| G4 | LLMs scoring uplift directly do not work; how an LLM should be used for uplift is unclear | Qwen3 8B score alone: −0.21 Qini (−1.94 to +1.51) |
| G5 | Uplift results are rarely tested for robustness: seeds, held-out tests, pre-registration, live deployment | PTONet led out of fold and was level with the baseline on test |

## 4. Model lineup

| | Name | Type | Gap | Status |
|---|---|---|---|---|
| Baseline | CausalPFN | Pretrained causal transformer | — | Done |
| Model 1 | **TabDR** | Table transformer (TabPFN) + doubly robust learner | G2 | Done; make the final stage a transformer |
| Model 2 | **TFM-Ensemble** | Two table transformers (TabPFN + TabICL) | G2 | Semester 2 |
| Model 3 | **SeqUplift** | Purchase-sequence transformer | G3, G5 | Semester 2 |
| Model 4 | **TextUplift** | LLM (Qwen3) reading customer text profiles | G4 | Semester 2 |
| Stretch | **CausalPFN-FT** | Causal transformer fine-tuned on real data | G1 | If time allows |

Details: [models.md](models.md).

RAG and the agent are **not** used to improve scores. They belong to the application only: [application.md](application.md).

## 5. Order of work

1. **Model 1 changes:** all-transformer final stage, pre-registered test. Everything else is compared with it.
2. **Gold features into the models.** Models read the pipeline's gold layer at one agreed cutoff; this is needed by Model 3 and by the application.
3. **Model 2.** Reuses Model 1's recipe, so it is low effort.
4. **Model 3.** Needs gold purchase sequences.
5. **Model 4.** Highest compute; can start once the text profiles are defined.
6. **Application.** Pages first, then the assistant. Can start in parallel once Model 1 scores are in the results layer.
7. **Second dataset** (Hillstrom or Criteo) for the robustness check, run on Model 1 and the best of Models 2–4.
8. **Stretch:** CausalPFN-FT.

## 6. Proposed owners

A proposal for the team to confirm.

| Work | Owner | Partner |
|---|---|---|
| Model 1 changes, Model 2 | Jim | Yashashree |
| Model 3 (SeqUplift) | Jim | Prathamesh |
| Model 4 (TextUplift) | Ameya | Jim |
| Gold features into the models | Prathamesh | Yashashree |
| Live and batch scoring service | Tejas | Prathamesh |
| Application and assistant | Yashashree | Tejas |
| Second dataset | Ameya | Yashashree |
| Final report | Yashashree | Everyone |

## 7. Proposed repository structure

The Semester 1 study stays in `experiments/retailhero_abcd/` as the archive.

```
models/
  common/            dr.py (shared cross-fitted doubly robust recipe), predictions writer
  tabdr/             Model 1
  tfm_ensemble/      Model 2
  sequplift/         Model 3
  textuplift/        Model 4
  causalpfn_ft/      stretch
preregistration/     one JSON per claim, committed before testing
serving/
  score_batch.py     scores from gold features → results layer
  score_live.py      scores from the streaming consumer's snapshots
app/
  api/               FastAPI backend
  ui/                Streamlit pages
  agent/             tools/, rag/, evals/
eval/                unchanged: the shared harness
```

`models/common/dr.py` is extracted from `dr_fit` in `experiments/retailhero_abcd/tabular.py`, so every model shares one implementation. The kickoff scaffold `models/m1/` can be archived.

## 8. Open questions

**For Jim (models):**
1. Does `TabPFNRegressor` work as Model 1's final stage at our context sizes? Should both final stages be reported?
2. Is TabICL feasible on the 16 GB workstation GPU for about 44K customers?
3. Is CoLES the right sequence method for X5 baskets, or is there a better transformer?
4. For TextUplift, is Qwen3 8B realistic on our GPUs, or should we use a smaller Qwen3?
5. Is fine-tuning CausalPFN feasible with the authors' code?

**For the team:**
6. Where do fresh labelled customers for the pre-registered tests come from? `uplift_test` has no labels.
7. Second dataset: Hillstrom or Criteo?
8. GPU budget for Semester 2.
