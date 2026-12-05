# Work Division: Semester 2

Each Semester 2 workstream has one owner, a partner who reviews its PRs and can take over, and the outputs it hands to others. Assignments follow who built each part in Semester 1. **They are a proposal until the team confirms them.**

Background: [PROJECT_PLAN.md](PROJECT_PLAN.md). Issues for Linear: [LINEAR_BACKLOG.md](LINEAR_BACKLOG.md).

## Summary

| # | Workstream | Owner | Partner |
|---|---|---|---|
| 1 | Register the TabPFN claim and test it on fresh customers | Jim | Yashashree |
| 2 | Add a second dataset | Yashashree | Ameya |
| 3 | Train the purchase-history encoder on the SMS response | Jim | Prathamesh |
| 4 | Wire the gold features into the models | Prathamesh | Yashashree |
| 5 | Score customers from the live features | Tejas | Prathamesh |
| — | Final report and presentation | Yashashree | Everyone |

## What each person built in Semester 1

| Name | Built |
|---|---|
| Yashashree | Repo and Linear setup, shared evaluation harness (`eval/`, TEA-32), architecture diagrams, Semester 1 presentation |
| Ameya | Download and checksums, raw landing and manifests, 1% client sample, full-data EDA and findings, replay producer, Kiro specs |
| Tejas | Live GCP project (bucket layers, Pub/Sub topics and subscriptions, service accounts), Airflow DAGs and monitoring, bronze layer, raw stream sink, streaming consumer (TEA-24), batch-versus-stream check with 0 mismatches on 1,000 clients (TEA-27) |
| Prathamesh | Silver layer, gold feature library (`features/`), labels and folds, review of the EDA findings |
| Jim | Held-out X5 study, PTONet, CHAUN, KANITE, TabPFN and classical learners, reports and notebooks (TEA-31 to TEA-35) |

## How the work flows

```
Prathamesh: gold features at one agreed cutoff ──► Jim: models read gold ──┐
                │                                                          │
Tejas: live features ── consistency check ──► Tejas: live scores           │
                                                                           ▼
Jim: registration (committed first) ──► fresh test ──────────► eval/harness.py ──► reports/
                                                                           ▲
Ameya + Yashashree: second dataset → ingestion → splits ──► models ────────┘
```

Workstream 1 does not need to wait for the others. Its registration must be committed before any new outcome is read.

---

## Workstream 1: Registered TabPFN test

**Owner:** Jim · **Partner:** Yashashree

**Tasks:**
1. Decide which fresh customers are available (open decision 4 in the plan). `uplift_test` has no labels.
2. Run a power calculation for those customers: the smallest Qini gain they can detect at 80% power.
3. Write the registration: hypothesis, metric, expected gain, customers, model configuration, seeds and analysis. Commit it and record the commit hash.
4. Fit TabPFN, CausalPFN and X Learner on the fresh customers exactly as registered.
5. Score with `eval/harness.py` and publish the result, confirmed or not.

**Delivers:** the registration file and the result table in `reports/`.

**Done when:** the result is published, and its registration commit is older than the first fit on the fresh customers.

---

## Workstream 2: Second dataset

**Owner:** Yashashree · **Partner:** Ameya

**Tasks:**
1. Choose Hillstrom or Criteo with the team (open decision 5).
2. Ingest it the X5 way: pinned source, checksums, manifests, `row_id`. The old `pipeline/extract.py` is a starting point.
3. EDA and a randomization check.
4. Build splits with the same design as X5: out of fold, test, seed 82718.
5. Run CausalPFN, TabPFN and X Learner, and score them with the harness.
6. Write the second-dataset section of the report.

**Delivers:** model-ready data and predictions for the three models.

**Done when:** the three models' metrics are in `reports/` with paired intervals against CausalPFN.

---

## Workstream 3: SMS-trained purchase-history encoder

**Owner:** Jim · **Partner:** Prathamesh

**Tasks:**
1. Replace the next-spend objective with one tied to the SMS response, for example two outcome heads with a treatment-aware loss.
2. Keep the pretraining exclusions from Semester 1: no validation or evaluation customers in training.
3. Rebuild block A and compare it with the Semester 1 A on the same folds and seeds.
4. If it helps out of fold, register a claim before testing it on fresh customers.

**Delivers:** new block A features and a comparison table.

**Done when:** the comparison is published with intervals.

---

## Workstream 4: Gold features into the models

**Owner:** Prathamesh · **Partner:** Yashashree

**Tasks:**
1. Agree one campaign cutoff for the pipeline and the models (open decision 1), and set `campaign.cutoff`.
2. Map the six loyalty fields the study uses to gold columns, or add them to the feature library.
3. Change the model inputs to read `gold/client_features` and `gold/labels`.
4. Reproduce the Semester 1 six-field results from gold. Any difference must fall within the published intervals, or be explained.

**Delivers:** a model input path from gold, and the reproduction check.

**Done when:** CausalPFN and TabPFN six-field results from gold match the published ones.

---

## Workstream 5: Live scoring

**Owner:** Tejas · **Partner:** Prathamesh

**Tasks:**
1. Close the open data decisions the stream depends on: points-spent sign, `items.amount`.
2. Load the chosen model and score each client from the consumer's feature snapshot.
3. Check that live scores equal batch scores for the same clients and cutoff, like TEA-27 does for features.
4. Add the scoring step to Airflow and monitoring.

**Delivers:** live scores per client, and the score consistency check.

**Done when:** a replay run produces scores that match the batch scores.

---

## Final report and presentation

**Owner:** Yashashree · **Everyone contributes their section**

Each workstream owner writes their section. The lead assembles the report, updates the architecture diagram, and checks every number against `reports/`.
