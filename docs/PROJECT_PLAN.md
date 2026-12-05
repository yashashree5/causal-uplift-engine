# Project Plan: Causal Uplift Engine

**Team:** 5 members · **Tracking:** Linear (team key `TEA`) + GitHub · **Status:** Semester 1 complete, Semester 2 planning

Read this first. It says what we are building, what Semester 1 found, and what Semester 2 will do.

> **This plan replaces the Semester 1 kickoff plan.** That plan targeted Hillstrom and Criteo with a retrieval transformer as Model 1. During Semester 1 we moved to the **X5 RetailHero** SMS experiment, and Model 1 became **TabPFN in a doubly robust learner**. The kickoff version is in git history (`git show 3907cff:docs/PROJECT_PLAN.md`).

---

## 1. The project in one paragraph

A retailer can send a promotional SMS to only some of its customers. The customers worth contacting are the ones the SMS **persuades**: they buy because of it and would not have bought otherwise. That change in purchase probability is a customer's **uplift**. An uplift model ranks customers from most to least persuadable, and the campaign contacts the top of the ranking. We use **CausalPFN** (NeurIPS 2025), a pretrained causal transformer, as the baseline, and build models that rank customers better on a real randomized SMS experiment. We also build the data system that would run this in production: batch features, a streaming path for live features, and one evaluation harness that scores every model the same way.

## 2. Architecture

![Semester 1 architecture](architecture_x5_semester1.png)

Source: [architecture_x5_semester1.svg](architecture_x5_semester1.svg).

| Layer | What it does | Code |
|---|---|---|
| Ingestion | Download the five X5 tables from Hugging Face at a pinned revision, verify SHA-256, write MD5 manifests, draw the 1% client sample | `ingestion/` |
| EDA | Full-data exploration and the generated findings report (12 proposed cleaning decisions) | `eda/` |
| Batch pipeline | Airflow DAG `x5_batch_pipeline`: raw → bronze (typed Parquet) → silver (one row per transaction) → gold (36 client features, sequences, summaries, labels and folds) → quality checks | `dags/`, `features/`, `quality/` |
| Streaming | Replay producer → Pub/Sub `x5-transactions` → raw sink (JSONL to GCS) and consumer (Redis → hourly feature snapshots) → check that live features equal gold features. **Verified:** 20,993 replayed events for 1,000 clients through the live topic; 36,000 feature cells, 0 mismatches against gold (TEA-27) | `streaming/` |
| Infrastructure | **Live** on GCP (us-west1, free tier): one bucket with the raw, raw_sample, raw/stream, bronze, silver, gold, online and results layers; topics `x5-transactions` and `x5-transactions-dlq`; subscriptions `x5-raw-sink` and `x5-features`; three least-privilege service accounts (`x5-ingestion`, `x5-pipeline`, `x5-readonly`). No VM yet, so Airflow runs locally in Docker Compose | `infra/` |
| Models | The held-out study: CausalPFN, TabPFN, PTONet, CHAUN, KANITE, X and DA Learners, feature blocks A and C | `experiments/retailhero_abcd/` |
| Evaluation | One predictions table per model → Qini, AUUC, extra buyers per 1,000 SMS, paired bootstrap | `eval/` |
| Reports | Published tables, figures and notebooks | `reports/`, `notebooks/` |

**Known gap.** The Semester 1 study reads the raw CSVs directly and uses a March 19, 2019 cutoff. The gold features from the batch pipeline are not yet wired into any model, and the pipeline's `campaign.cutoff` is still unset. Closing this gap is Semester 2 work (Section 6).

## 3. Dataset: X5 RetailHero

| Table | Rows | Notes |
|---|---:|---|
| `purchases` | 45,786,568 | Product-level rows; 117 days of history |
| `clients` | 400,162 | Age, gender, loyalty dates |
| `uplift_train` | 200,039 | `treatment_flg` (SMS sent) and `target` (purchased) |
| `uplift_test` | 200,123 | No labels; not used for scoring |
| `products` | 43,038 | Product attributes |

- **Source:** Hugging Face `dllllb/retailhero-uplift`, pinned revision `7744156a`. Details are in [README_X5.md](../README_X5.md).
- **The SMS was randomized:** 49.98% treated. The average uplift is +3.32 pp (95% CI +2.90 to +3.75 pp).
- **The campaign date is not published.** See open decision 1 in Section 9.

## 4. Semester 1 design and results

### Customer splits

| Customers | Count | Role |
|---|---:|---|
| Reserved | 8,192 | Train the Qwen3 8B adapter behind feature C. Never scored |
| Out of fold | 131,835 | Five folds: a model is fitted on four and ranks the fifth |
| Test | 40,008 | Held back. Claims were registered before any test outcome was read |
| All | 171,843 | Out of fold and test together (added after the test results were known) |

Every model receives the same six pre-SMS loyalty fields. Feature block **A** adds 16 purchase-history features from a small transformer trained on baskets. Block **C** adds one Qwen3 8B LoRA uplift score. **AC** adds both.

### Results (Qini on all 171,843 customers)

| Model | Qini | Gain over CausalPFN (95% interval) |
|---|---:|---:|
| **Baseline:** CausalPFN | 2.36 | — |
| **Model 1:** TabPFN in a doubly robust learner | 4.31 | **+1.95** (+0.70 to +3.19) |
| X Learner, default random forests | 3.85 | +1.49 (+0.09 to +2.82) |
| PTONet | 3.42 | +1.06 (−0.42 to +2.41) |

- **TabPFN is our strongest model.** All ten of its seeds were ahead of the baseline on test.
- **Neither A nor C measurably helped** CausalPFN, PTONet or TabPFN.
- **PTONet's out-of-fold lead did not hold on test.** Its registered claim was not confirmed.

### Weaknesses Semester 2 must address

1. **TabPFN was chosen after the test results were known.** Its result describes what happened and is not a confirmed finding.
2. **A simple baseline is close.** TabPFN minus X Learner is +0.46 (−0.59 to +1.56).
3. **The test set is small.** A single comparison needed a gain of about 3.4 to 3.6 Qini for 80% power.
4. **Everything is on one dataset.**

Full results: [Semester 1 presentation](../reports/semester-1-presentation.md) · [Semester 1 summary](../reports/semester-1-summary.md) · [Full report](../reports/README.md).

## 5. Scope

| Semester | Deliverables |
|---|---|
| **Semester 1 (done)** | X5 ingestion and EDA, batch and streaming pipelines, evaluation harness, CausalPFN baseline, TabPFN as Model 1, feature blocks A and C, report and presentation |
| **Semester 2 (now)** | The five workstreams in Section 6 and the final report |

## 6. Semester 2 workstreams

> **Semester 2 plan under review:** [semester-2-plan/](semester-2-plan/README.md) proposes the model lineup (TabDR, TFM-Ensemble, SeqUplift, TextUplift), all built on transformers or LLMs, and an application with an AI assistant. Once it is agreed, the workstreams below will be updated to match.

Ordered by priority. Workstream 1 comes first because every later result depends on it.

| # | Workstream | Why | Done when |
|---|---|---|---|
| 1 | **Register the TabPFN claim, then test it on fresh customers** | Fixes weakness 1 | A dated, committed registration (hypothesis, metric, expected gain, customers, analysis) exists before any new outcome is read, and the test result is published whether or not it confirms the claim |
| 2 | **Add a second dataset** (Hillstrom or Criteo) | Fixes weakness 4 and adds statistical power | The dataset runs through ingestion, the eval harness and at least CausalPFN, TabPFN and X Learner |
| 3 | **Train the purchase-history encoder on the SMS response** | The Semester 1 encoder predicted next-basket spend, not the SMS response | Block A is rebuilt with an uplift-aware objective and compared with A under the same registered procedure |
| 4 | **Wire the gold features into the models** | Closes the gap in Section 2 | Models read `gold/client_features` at an agreed cutoff, and the six-field results reproduce within their intervals |
| 5 | **Score customers from the live features** | Turns the study into a working engine | The streaming consumer's snapshot feeds the chosen model, and its scores match the batch scores for the same clients |

### Rules that carry over from Semester 1

- **Register before testing.** Write any claim about held-out customers in the repo before reading their outcomes.
- **One scorer.** Every model writes the predictions table in [eval/README.md](../eval/README.md), and only `eval/harness.py` turns it into metrics.
- **Seeds.** Trained models use the same ten seeds, and ranks are averaged. Report single-seed results too.
- **Report what failed.** A claim that is not confirmed is published like one that is.

## 7. Tech stack

| Layer | Tool |
|---|---|
| Data source | Hugging Face (pinned revision, SHA-256 checked) |
| Storage | GCS bucket with one prefix per layer (raw to results), Parquet, a local data root (`X5_DATA_ROOT`, `data/x5` by default) for development, DuckDB for EDA |
| Orchestration | Airflow in Docker Compose (local; a Compute Engine VM is planned but not created) |
| Streaming | Pub/Sub (emulator for local runs), Redis |
| Models | PyTorch, CausalPFN, TabPFN, EconML learners, Qwen3 8B with LoRA |
| Compute | Rented GPU (TabPFN fits used an A100 80 GB) and the college GPU |
| CI | GitHub Actions: lint and tests |
| Tracking | Linear (team `TEA`) + GitHub |

The GCP setup stays inside the free tier. Add the budget alert before creating any VM, and stop a VM whenever it is idle.

**Local environment tip:** if imports hang, check whether macOS/iCloud has evicted files from `.venv` (they show as "dataless"). Keep the virtual environment outside iCloud-synced folders, for example `~/.venvs/causal-uplift-engine`.

## 8. Team roles

Semester 1 owners are taken from the merged work. Semester 2 assignments are a **proposal** for the team to confirm. Details: [WORK_DIVISION.md](WORK_DIVISION.md).

| Name | Semester 1 | Proposed Semester 2 |
|---|---|---|
| Yashashree | Lead; repo, Linear, eval harness, architecture, presentation | Lead; second dataset (2); gold-to-model wiring (4) with Prathamesh |
| Ameya | Download, raw landing, 1% sample, EDA and findings, replay producer | Ingestion and EDA for the second dataset (2) |
| Tejas | GCP, Pub/Sub, Airflow, bronze, raw sink, streaming consumer, consistency check | Live scoring (5) |
| Prathamesh | Silver and gold feature library, labels and folds | Gold-to-model wiring (4); features for the second dataset |
| Jim | Held-out study, all models, reports | Registration and fresh test of TabPFN (1); SMS-trained encoder (3) |

## 9. Open decisions

1. **Campaign date.** Needed for the leakage check and the gold features. The study uses a March 19, 2019 cutoff; the pipeline's `campaign.cutoff` is unset. Decide one cutoff for both.
2. **Points-spent sign.** The gold features use absolute values. Confirm this as the contract.
3. **`items.amount` in the event stream.** Assumed to be `trn_sum_from_iss`; not verified.
4. **Fresh customers for workstream 1.** `uplift_test` has no labels, so the fresh test needs a different source: customers never used in Semester 1, or a second dataset. Decide before registering.
5. **Second dataset.** Hillstrom (small, three arms) or Criteo (large, ad exposure). Criteo is CC BY-NC-SA 4.0: never commit its data.
6. **Compute budget.** Who pays for rented GPU time in Semester 2.
7. **Message ordering on `x5-features`.** With ordering on, about 1,600 events stalled or went to the dead-letter topic under a burst. The cause was a silent-nack bug, now fixed: transient failures are left unacked. The TEA-27 evidence run used a temporary non-ordered subscription. The feature library sorts by `tx_ts`, so correctness does not depend on ordering; it is a delivery setting. Decide whether to keep ordering on.

## 10. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| The registered TabPFN claim is not confirmed | Weaker headline | Publish it anyway; the registration is what makes the result credible |
| Fresh labelled X5 customers are too few | Underpowered test | Do the power calculation before registering; add the second dataset |
| GCP credits run out | Pipeline and streaming stop | Free tier only, budget alert, no VM yet; everything also runs locally with the Pub/Sub emulator |
| GPU memory | TabPFN fits with A ran out of memory on 16 GB | Plan rented A100 time; use `--seeds 1` for checks |
| Gold features change model results | Semester 1 numbers no longer reproduce | Reproduce the six-field results from gold before changing anything else |

## 11. How we work

Read [CONTRIBUTING.md](../CONTRIBUTING.md). In short:
- Every piece of work starts as a Linear issue with a `TEA-<number>` ID.
- Branch names come from Linear ("Copy git branch name").
- PR titles include the issue ID, and the description says `Fixes TEA-12`.
- No direct pushes to `main`. One reviewer per PR. CI must pass.
