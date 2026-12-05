# Linear Backlog: Semester 2

Create these in Linear under team **TEA**, project **Causal Uplift Engine: Semester 2**. Each heading is a Linear **milestone**; each row is an **issue**. Linear assigns the `TEA-<number>` IDs when the issues are created. Estimates are in points (1 = half a day, 2 = a day, 3 = two to three days, 5 = about a week).

Labels: `data`, `pipeline`, `streaming`, `model`, `eval`, `infra`, `docs`.

Owners and workstreams are in [WORK_DIVISION.md](WORK_DIVISION.md). Semester 1 work (TEA-2 to TEA-35) is done and is not repeated here.

## S0: Decisions (first week)

These block later milestones. Each issue is done when the decision is written into [PROJECT_PLAN.md](PROJECT_PLAN.md) Section 9.

| Issue | Owner | Labels | Est. | Done when |
|---|---|---|---|---|
| Confirm Semester 2 owners and partners | Yashashree | docs | 1 | WORK_DIVISION.md no longer says "proposal" |
| Decide the campaign cutoff for pipeline and models | Prathamesh | data | 1 | `campaign.cutoff` is set in `configs/x5/x5.yaml` |
| Decide the source of fresh customers for the TabPFN test | Jim | eval | 2 | Source and customer count are recorded |
| Choose the second dataset (Hillstrom or Criteo) | Yashashree | data | 1 | Choice and license notes are recorded |
| Confirm points-spent sign and `items.amount` | Tejas | data, streaming | 1 | Both decisions are recorded and the code matches |
| Decide message ordering on the `x5-features` subscription | Tejas | streaming, infra | 1 | Setting recorded; a burst replay on the chosen setting sends nothing to the dead-letter topic |
| Agree the GPU budget and add the GCP budget alert | Yashashree, Tejas | infra | 1 | Budget recorded; alert active on the GCP project |

## S1: Registered TabPFN test (workstream 1)

| Issue | Owner | Labels | Est. | Done when |
|---|---|---|---|---|
| Power calculation for the fresh customers | Jim | eval | 2 | Smallest detectable Qini gain at 80% power is recorded |
| Write and commit the TabPFN registration | Jim | eval, docs | 2 | Registration is merged; its commit is older than any fresh fit |
| Fit TabPFN, CausalPFN and X Learner on the fresh customers | Jim | model | 3 | Predictions saved in the harness format |
| Score and publish the registered test | Yashashree | eval, docs | 2 | Result table in `reports/`, confirmed or not |

## S2: Gold features into the models (workstream 4)

| Issue | Owner | Labels | Est. | Done when |
|---|---|---|---|---|
| Map the six study fields to gold columns | Prathamesh | data | 2 | Mapping documented in `features/DICTIONARY.md` |
| Model input loader that reads `gold/client_features` and `gold/labels` | Prathamesh | data, model | 3 | Unit test on a gold fixture passes |
| Reproduce the six-field CausalPFN and TabPFN results from gold | Jim | model, eval | 3 | Results match the published intervals or the difference is explained |
| Add the model-input step to `x5_batch_pipeline` | Tejas | pipeline | 2 | DAG runs end to end with the new task |

## S3: Second dataset (workstream 2)

| Issue | Owner | Labels | Est. | Done when |
|---|---|---|---|---|
| Download with pinned source, checksums and manifests | Ameya | data | 3 | Manifests written; row count recorded |
| EDA and randomization check | Ameya | data, eval | 2 | Findings report generated |
| Splits with the X5 design (out of fold, test, seed 82718) | Yashashree | data | 2 | Split file committed as a config or manifest |
| Run CausalPFN, TabPFN and X Learner | Yashashree | model | 5 | Predictions saved in the harness format |
| Score and publish the second-dataset results | Yashashree | eval, docs | 2 | Table with paired intervals in `reports/` |

## S4: SMS-trained encoder (workstream 3)

| Issue | Owner | Labels | Est. | Done when |
|---|---|---|---|---|
| Treatment-aware objective for the basket encoder | Jim | model | 5 | Overfits a 1,000-customer sample |
| Rebuild block A with the new encoder | Jim | model, data | 3 | Features saved per fold, no evaluation customers in pretraining |
| Compare new A with Semester 1 A | Jim | eval | 2 | Out-of-fold comparison table published |

## S5: Live scoring (workstream 5)

| Issue | Owner | Labels | Est. | Done when |
|---|---|---|---|---|
| Score clients from the consumer's feature snapshot | Tejas | streaming, model | 3 | Scores written per snapshot |
| Live-versus-batch score consistency check | Tejas | streaming, eval | 2 | Check passes on a replay run |
| Scoring step in Airflow and monitoring | Tejas | streaming, infra | 2 | Alert fires on a failed scoring run |

## S6: Final report

| Issue | Owner | Labels | Est. | Done when |
|---|---|---|---|---|
| Update the architecture diagram for Semester 2 | Yashashree | docs | 1 | Diagram matches the merged code |
| Section per workstream | Each owner | docs | 2 | Section merged |
| Assemble and check the final report and presentation | Yashashree | docs | 3 | Every number traced to a file in `reports/` |
