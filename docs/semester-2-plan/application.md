# Semester 2 Application

**Status:** draft for team review. Overview: [README.md](README.md).

The application is the top layer of the project. It turns the pipeline, streaming and models into something a marketer can use. **It does not change any model's score.** It reads the scores the models produce.

## 1. Where it sits

```
┌─────────────────────────────────────────────────────────────┐
│  APPLICATION  (Semester 2)                                  │
│  Web app (5 pages) + AI assistant (agent with RAG)          │
└──────────────▲───────────────────────────▲──────────────────┘
               │ scores, plans             │ live updates
┌──────────────┴───────────┐   ┌───────────┴─────────────────┐
│  MODELS + EVAL           │   │  STREAMING (built)          │
│  baseline, Models 1–4,   │   │  Pub/Sub → Redis →          │
│  eval harness            │   │  live client features       │
└──────────────▲───────────┘   └───────────▲─────────────────┘
               │                           │
┌──────────────┴───────────────────────────┴─────────────────┐
│  DATA PIPELINE + CLOUD STORAGE (built)                     │
│  Airflow: raw → bronze → silver → gold, GCS bucket         │
└────────────────────────────────────────────────────────────┘
```

The story it shows end to end: **data → live features → model scores → campaign decision**.

## 2. Pages

| Page | What the user does | Comes from |
|---|---|---|
| **Campaign planner** | Sets a budget (e.g. text 20%) and sees who to text, the expected extra buyers with a range, and a chart against random texting | Model scores + eval harness |
| **Customer lookup** | Enters a customer ID and sees the uplift score, rank and live features | Streaming features (Redis) + scoring service |
| **Model comparison** | Picks two models and sees which finds more buyers, with confidence intervals | Eval harness (paired bootstrap) |
| **Live pipeline monitor** | Watches events arriving, feature freshness, the consistency check and the dead-letter count | Pub/Sub, consumer, TEA-27 check |
| **Ask the assistant** | Asks in plain language, e.g. "Who should get the SMS with a 20% budget, and why?" | Agent with tools + RAG |

## 3. The assistant: agent + RAG

**Agent:** an LLM (Qwen3, already used in the project) that answers by calling tools, not by guessing.

| Tool | Returns |
|---|---|
| `plan_campaign(model, budget_pct)` | Customers to text, expected extra buyers per 1,000 SMS with interval, gain over random |
| `get_customer(client_id)` | Score, rank, live features, last update time |
| `compare_models(a, b)` | Paired bootstrap difference with interval |
| `segment_summary(segment)` | Observed uplift by age band, spend tier, gender |
| `search_docs(query)` | RAG: passages from our documents, with sources |

**RAG knowledge base:** [features/DICTIONARY.md](../../features/DICTIONARY.md), [eda/FINDINGS.md](../../eda/FINDINGS.md), `reports/`, `preregistration/`, and one model card per model. It explains what a feature means, how sure we are, and which caveats apply.

**Example:**

> **Marketer:** Who should get the SMS with a 20% budget?
> **Assistant:** Text the top 20% by TabDR. Expected *X* extra buyers per 1,000 SMS (range *A*–*B*), against *Y* for random texting. Caveat: TabDR's result is confirmed only on the pre-registered test. *Sources: plan_campaign; reports/semester-1-presentation.md*

*X*, *A*, *B* and *Y* are filled in by the tool.

### Guardrails

1. **Every number comes from a tool,** never from the LLM.
2. **Answers cite their sources** (tool calls and documents).
3. **The assistant never sees test-customer outcomes.**
4. **The assistant cannot send anything.** It recommends; a person decides.

### How to evaluate the assistant

A fixed set of about 30 questions with known answers, run on every change:

| Check | Pass when |
|---|---|
| Numbers | Every number in the answer equals the tool output |
| Citations | Every cited source exists and contains the claim |
| Refusals | Questions it cannot answer (e.g. about test outcomes) are declined |

Report the pass rate in the final report.

## 4. Tech stack

| Part | Choice | Why |
|---|---|---|
| Backend API | FastAPI | Python, like the rest of the repo |
| Frontend | Streamlit | Quickest way to build data pages and a chat |
| Scores | `results/` layer in the GCS bucket | Already created |
| Live features | Redis from the streaming consumer | Already built |
| Scoring service | `serving/score_batch.py`, `serving/score_live.py` | Same scores offline and live |
| Agent LLM | Qwen3 | Already used; runs on our GPU, no API cost |
| RAG index | Small vector store over the documents above | Our documents are small |

## 5. Build order

1. Scoring service writes Model 1 scores to the results layer.
2. Campaign planner and model comparison pages (read-only, from results).
3. Customer lookup and live monitor (need Redis and the live scoring path).
4. Assistant: tools first, then RAG, then the evaluation set.
5. Add Models 2–4 to the app as their results arrive.

## 6. Why it belongs in the project

1. It shows the whole system working end to end, not just offline results.
2. It uses the streaming work: live features drive the customer lookup and scoring.
3. It uses an LLM safely: the LLM explains, the models decide.
4. It is the final demo.
