# Causal Uplift Engine

Which customers does a promotional SMS actually persuade? We rank customers by **uplift** on the randomized **X5 RetailHero** SMS experiment. **CausalPFN** (NeurIPS 2025) is the baseline, and **TabPFN in a doubly robust learner** is Model 1. Around the models we built a batch and streaming data pipeline and one shared evaluation harness.

**Semester 1 result:** TabPFN gained +1.95 Qini over CausalPFN on all 171,843 customers (95% interval +0.70 to +3.19). [Presentation](reports/semester-1-presentation.md)

**Start here:** [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)

![Semester 1 architecture](docs/architecture_x5_semester1.png)

| Document | What it covers |
|---|---|
| [Project plan](docs/PROJECT_PLAN.md) | Problem, architecture, Semester 1 results, Semester 2 workstreams, open decisions, risks |
| [Semester 2 plan](docs/semester-2-plan/README.md) | Draft: Models 1–4 on transformers and LLMs, robustness rules, the application and assistant |
| [Work division](docs/WORK_DIVISION.md) | Semester 2 owner, partner and tasks for each workstream |
| [Linear backlog](docs/LINEAR_BACKLOG.md) | Semester 2 milestones and issues to create in Linear |
| [Semester 1 presentation](reports/semester-1-presentation.md) | CausalPFN baseline against TabPFN (Model 1), with purchase-history and LLM augmentations and PTONet |
| [X5 RetailHero model reports](reports/README.md) | Every model in the held-out study, including CHAUN and KANITE |
| [X5 data collection and EDA](README_X5.md) | Download, raw landing, 1% sample, EDA findings |
| [Evaluation harness](eval/README.md) | Predictions format, metrics, bootstrap |
| [Literature review](literature-review/README.md) | Reading list, template, one folder per member |
| [Contributing](CONTRIBUTING.md) | Linear + GitHub workflow, rules |

## Repository layout

```
ingestion/          X5 download, checksums, raw landing, 1% sample
eda/                full-data EDA and the generated findings report
dags/               Airflow DAGs: batch pipeline and stream replay
features/           silver and gold feature library, data dictionary
quality/            data quality checks
streaming/          replay producer, raw sink, feature consumer, consistency check
infra/              GCP, Pub/Sub and Airflow setup
experiments/        X5 held-out study: all models and feature blocks
eval/               shared evaluation harness (Qini, AUUC, bootstrap)
reports/, notebooks/ published results
configs/x5/         settings for every X5 step
tests/              unit tests (tests/x5 for the X5 code)
third_party/        pinned CausalPFN source
pipeline/, warehouse/, baseline/, models/m1/   Semester 1 kickoff scaffold (Hillstrom/Criteo, Snowflake), not used by the X5 study
data/, outputs/     local only, git-ignored
```

## Pipeline

```
Batch (Airflow):  download → bronze (typed Parquet) → silver → gold features, labels, folds → quality checks
Streaming:        replay producer → Pub/Sub → raw sink (GCS) + consumer (Redis → hourly features) → consistency check
Models:           experiments/retailhero_abcd → predictions → eval/harness.py → reports/
```

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-x5.txt
pytest tests/x5 -q
python ingestion/download_x5.py --extract
```

See [README_X5.md](README_X5.md) for the full data steps and [experiments/retailhero_abcd/README.md](experiments/retailhero_abcd/README.md) for the models.
