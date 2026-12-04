# X5 RetailHero notebooks

Start with the [model summary](retailhero_model_summary.ipynb). It asks which customer ranking to use for an SMS campaign and covers seven models in one design: PTONet, CHAUN and CausalPFN from the preregistered study, and KANITE, TabPFN, X Learner and DA Learner, which were fitted in the same design afterwards. The models share 131,835 customers in five held-out folds and a separate test cohort of 40,008 customers. Each has four configurations: Original, purchase history (A), the Qwen3 8B score (C) and both (AC). PTONet, CHAUN, KANITE, TabPFN, X Learner and DA Learner use ten equally weighted training seeds. CausalPFN is fitted once. The notebooks run on CPU from the published tables.

In the latest run, PTONet and CHAUN were refit with one loss-based checkpoint rule, CausalPFN was added as a third model with the same configurations, and eight preregistered Qini claims were tested on the 40,008 separate customers. None was confirmed. The four later models were not part of the preregistered study. They use the same folds, seeds and configurations, and their results are descriptive. [Preregistration](../reports/x5-comparison/stable-preregistration.json) · [Test claims](../reports/x5-comparison/stable-test-claims.csv)

The TabPFN uplift estimate was a feature block, B, in the first version of the study. It is now reported as a model, and the configurations that used it as a feature are no longer in the tables. Their fits are kept.

| Notebook | What it answers |
|---|---|
| [Semester 1 summary](retailhero_semester_1_summary.ipynb) | The short version for the class, with a [report](../reports/semester-1-summary.md) of the same text: do CausalPFN, PTONet or TabPFN improve with purchase history or the Qwen3 8B score, how does Qwen3 8B rank customers on its own, and how does CausalPFN compare with PTONet, TabPFN, X Learner and DA Learner? |
| [Model summary](retailhero_model_summary.ipynb) | How large is each model's gain over the CausalPFN baseline, how large a gain could the study have detected, is CausalPFN the right bar next to the classical learners, how much of a lead comes from averaging seeds, and which additions qualify out of fold? |
| [PTONet analysis](retailhero_ptonet_vs_causalpfn.ipynb) | Does PTONet beat the CausalPFN baseline on test, across seeds, customer groups and campaign sizes, and on all 171,843 customers pooled? |
| [CHAUN analysis](retailhero_chaun_vs_causalpfn.ipynb) | Does CHAUN beat the CausalPFN baseline on test, across seeds, customer groups and campaign sizes, and on all 171,843 customers pooled? |
| [KANITE analysis](retailhero_kanite_vs_causalpfn.ipynb) | Does KANITE, refit in the latest run's design, beat the CausalPFN baseline on test, across seeds, customer groups and campaign sizes, and on all 171,843 customers pooled? |
| [CausalPFN with added features](retailhero_causalpfn_augmented_vs_causalpfn.ipynb) | Do purchase history or the Qwen3 8B score improve on CausalPFN with the six Original fields, on test, across customer groups and campaign sizes, and on all 171,843 customers pooled? |
| [TabPFN analysis](retailhero_tabpfn_vs_causalpfn.ipynb) | Does TabPFN, wrapped in a doubly robust learner with ten seeds and every training customer in each purchase model's sample, beat the CausalPFN baseline, and did the larger sample improve on the 2,048-customer estimate that used to be feature B? |
| [X Learner analysis](retailhero_xlearner_vs_causalpfn.ipynb) | Does X Learner on random forests beat the CausalPFN baseline in the study's design, and how does every other model compare with X Learner? |
| [DA Learner analysis](retailhero_dalearner_vs_causalpfn.ipynb) | The same for DA Learner, the strongest method in the CausalPFN authors' own X5 benchmark. |

The seven model notebooks have the same sections. Each opens with the model's configurations against CausalPFN Original on test, reads the comparison by campaign size, training seed, customer group and swapped customers, pools all 171,843 customers, and ends with the out-of-fold selection, the contribution of each feature block and the fit cost or checkpoints.

## How the published tables are produced

Every notebook reads the tables under `reports/x5-comparison/` whose names start with `stable-`. Run these from the repository root after the fits.

| Script | What it does |
|---|---|
| `experiments/retailhero_abcd/stable_baseline.py` | Computes the further views of each policy's gain over CausalPFN Original from the locked test predictions: by reach, by training seed and among the customers only one ranking targets. It also scores the direct Qwen3 8B prompt and the Qwen3 8B score used alone. |
| `experiments/retailhero_abcd/stable_pooled.py` | Computes the post hoc pooled comparison of every policy with the baseline on all 171,843 customers. |
| `experiments/retailhero_abcd/stable_kanite.py` and `stable_kanite_scores.py` | Fit KANITE in the study's design and score it with the same code and resamples. |
| `experiments/retailhero_abcd/stable_chaun_tune_loss.py` and `stable_chaun_tune_loss_scores.py` | Refit the published CHAUN fits with the checkpoint loss computed on all tuning customers and compare the result with the published CHAUN scores. A sensitivity check; the notebooks keep the preregistered run. New fits need neither script: `stable_hosts.py` and `stable_confirm.py` use that loss by default, and `--published-rule` keeps the study's chunked loss. |
| `experiments/retailhero_abcd/stable_learners.py` | Fits TabPFN, X Learner or DA Learner in the study's design: the same folds, test customers, seeds and configurations. |
| `experiments/retailhero_abcd/stable_added.py` | Scores those three models with the study's code and resamples. It also writes each model against the two classical learners, the two stored scores used alone as rankings, and the gain each comparison could have detected. |
| `experiments/retailhero_abcd/stable_cuped.py` | A check added afterwards: removes from the purchase outcome the part that a prediction from pre-SMS data explains (CUPED) and scores every policy again with the same resamples. It first reproduces the published pooled gains. `--publish-only` publishes its tables. |
| `experiments/retailhero_abcd/stable_tabpfn_seed_check.py` | Compares three seeds of TabPFN in the first fold at two sample sizes. |
| `experiments/retailhero_abcd/stable_causalpfn_seeds.py` | Fits the CausalPFN baseline with further seeds and compares each fit and their ensemble with the published single fit. |
| `experiments/retailhero_abcd/stable_reported.py` | Names the configurations that are reported and recalculates the out-of-fold selection bounds over them. |
| `experiments/retailhero_abcd/stable_report.py`, `stable_kanite_scores.py --publish-only`, `stable_chaun_tune_loss_scores.py --republish` and `stable_added.py --publish-only` | Publish the tables for the reported configurations. |

The views by reach, seed and swapped customers, the pooled comparison and everything about the four later models are descriptive and were not preregistered. The pooled tables give intervals and no p-values.

To explore the notebooks locally, install the analysis dependencies and start JupyterLab from the repository root.

```sh
python -m pip install -e ".[analysis]"
python -m jupyterlab notebooks
```

## Archived notebooks

These cover studies that the latest run superseded. They are kept as they were and are not re-executed.

| Notebook | What it holds |
|---|---|
| [Earlier studies summary](archive/retailhero_earlier_studies_summary.ipynb) | The earlier ten-seed study, the KANITE and CausalPFN benchmark and the direct Qwen3 8B prompt. |
| [PTONet earlier studies](archive/retailhero_ptonet_earlier_studies.ipynb) | The PTONet notebook as it stood on 1 December, with the earlier ten-seed and five-seed studies. |
| [CHAUN earlier studies](archive/retailhero_chaun_earlier_studies.ipynb) | The CHAUN notebook as it stood on 1 December, with the earlier ten-seed and five-seed studies. |
| [KANITE five-seed benchmark](archive/retailhero_kanite_five_seed_benchmark.ipynb) | KANITE and CausalPFN in KANITE's earlier five-seed study on the 40,008 evaluation customers. |

## Data and benchmark notebooks

The [RetailHero data exploration](../eda/x5_eda.ipynb) covers the raw tables, treatment assignment and purchase outcomes. The [Criteo](archive/baseline_criteo.ipynb) and [Hillstrom](archive/baseline_hillstrom.ipynb) notebooks reproduce CausalPFN benchmarks on those datasets.
