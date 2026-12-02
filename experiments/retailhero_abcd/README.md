# X5 RetailHero model experiments

## Stable held-out study and the models added after it

The latest study fits PTONet, CHAUN and CausalPFN in five folds of 131,835 customers, keeps each neural fit's epoch with the lowest loss on the tuning customers, and tests eight preregistered Qini claims on 40,008 separate customers. KANITE, TabPFN, X Learner and DA Learner were fitted afterwards in the same folds, on the same test customers and with the same ten seeds. Their results are descriptive. [Report](../../reports/README.md) · [Notebook index](../../notebooks/README.md)

The reported configurations are Original, A (purchase history), C (the Qwen3 8B score) and AC. The TabPFN uplift estimate used to be a feature block, B. It is now a model: `stable_learners.py TabPFN` calls the same recipe (`tabular.dr_fit`) with ten seeds and every training customer in each purchase model's sample, about 35,000 out of fold and about 44,000 on test, where the feature used 2,048.

Fit the three added models and score them. The study's own run folders are read, never written.

```sh
python experiments/retailhero_abcd/stable_learners.py TabPFN --context 1000000 --workers 3
python experiments/retailhero_abcd/stable_learners.py XLearner
python experiments/retailhero_abcd/stable_learners.py DALearner
python experiments/retailhero_abcd/stable_added.py
```

- **TabPFN** runs on the GPU and needs the environment that holds the pinned TabPFN package and checkpoint. A context larger than the training set uses every training customer, and the reported fits ran that way with all ten seeds (`--context 1000000 --seeds 10 --stage all --workers 3`) on a rented NVIDIA A100 with 80 GB, in 1 h 28 min. On a 16 GB card the fold fits take about five minutes each and the test fits with purchase history, about 44,000 customers in a sample, run out of memory. `--seeds 1` fits the study's first seed only. A three-seed check on the first fold (`--pilot 3`, then `stable_tabpfn_seed_check.py`) preceded the ten-seed fits and shows how little the seed changes the ranking. `stable_added.py --tabpfn-test-run` reads test fits kept in a run folder of their own.
- **X Learner and DA Learner** call the CausalPFN authors' EconML wrappers unchanged, with `hpo=False`. The wrappers set no seed, so each fit seeds Python and NumPy with the study seed and runs its forests on one core, which makes a repeated fit give identical predictions.
- **Checkpoint check and fit identity.** `stable_learners.py` hashes the TabPFN checkpoint before every fit, stops unless it is the pinned file, and records the measured hash with the fit. The 720 reported fits predate that check. They were made with the runner as of commit `414eced`, whose file hash `c1e52f24…` each fit records under `identity.sources`. For the 240 TabPFN fits, the rented machine's setup script hashed the checkpoint against the pinned value before the fits started; that script is not in the repository. A fit's identity includes the runner's hash, so the current runner stops if it is pointed at those run folders. Give it a new `--out` folder to fit again.
- **`stable_added.py`** first reproduces published out-of-fold and test results of the study from the same resamples, then scores the three models out of fold, on test and on all customers pooled. It also writes each model's Original against the two classical learners, the stored B and C scores used alone as rankings, and the gain each comparison could have detected with 80% power.
- **`stable_causalpfn_seeds.py fit`, then `score`** fits the CausalPFN baseline with further seeds and compares each fit and their rank ensemble with the published single fit.

Publish the tables for the reported configurations.

```sh
python experiments/retailhero_abcd/stable_reported.py
python experiments/retailhero_abcd/stable_report.py
python experiments/retailhero_abcd/stable_kanite_scores.py --publish-only
python experiments/retailhero_abcd/stable_chaun_tune_loss_scores.py --republish
python experiments/retailhero_abcd/stable_added.py --publish-only
python experiments/retailhero_abcd/stable_causalpfn_seeds.py publish
```

`stable_reported.py` recalculates the out-of-fold selection bounds over the three reported additions, after it has reproduced the study's saved tables for all sixteen fitted configurations. The pooled tables are published with both bootstrap intervals and without p-values, because the pooling was decided after the test results were known.

## Corrected five-fold selection for PTONet and CHAUN

The corrected experiment selects a policy separately for each model at 10% and 30% SMS reach. It reserves 8,192 of the 140,027 original training customers to fit one Qwen3 8B adapter for component C. The other 131,835 customers form five equally sized outer folds, stratified by treatment and purchase. Within each fold, 89,647 customers train the host model, 15,821 tune the checkpoint and 26,367 provide the held-out predictions. The checkpoint budget is fixed at 30% for PTONet and 10% for CHAUN. The same checkpoint supplies scores at both policy reaches.

Both models fit Original and all 15 feature combinations with the same ten training seeds in each of the five folds. The grid contains 1,600 fits. Features A and B are rebuilt within each fold. A also uses unlabeled basket histories. All folds share the reserved-customer adapter for C. Each configuration ranks customers within the held-out fold. Yield is the treatment-minus-control difference in purchase rates among those targeted, per 1,000 SMS. Fold yields are weighted by customer count and all ten seeds receive equal weight.

At each model and reach, an addition qualifies when its one-sided 95% simultaneous lower bound on gain over Original exceeds zero. The bound adjusts for all 15 comparisons using 5,000 paired customer-bootstrap draws, stratified by treatment within each fold. The draws are shared across seeds and policies, and each draw averages all ten seeds. Selection takes the highest mean yield among the qualifying configurations and Original. The reported yield and selection use the same out-of-fold predictions. [Experiment report](../../reports/README.md) · [Choices and bounds](../../reports/x5-comparison/corrected-oof-ten-seed-scores.csv) · [Fold and seed results](../../reports/x5-comparison/corrected-oof-ten-seed-fold-scores.csv)

### Reproducing the complete grid

Run these commands from the repository root with the prepared customer cohort, basket and token archives, pinned model dependencies and local Qwen3 8B checkpoint. Use the feature environment for B and Qwen. The host fits, ranking diagnostics and bootstrap scorer use the CPU host environment with scikit-uplift installed. The runners reuse completed fits after checking their data, source, checkpoint and prediction hashes.

```console
python experiments/retailhero_abcd/corrected_inputs.py prepare --source PATH_TO_STUDY/outputs
python experiments/retailhero_abcd/corrected_inputs.py A --source PATH_TO_STUDY/outputs
python experiments/retailhero_abcd/corrected_inputs.py B --source PATH_TO_STUDY/outputs
python experiments/retailhero_abcd/corrected_qwen.py --source PATH_TO_STUDY/outputs --model PATH_TO_QWEN3_8B_NF4
python experiments/retailhero_abcd/corrected_hosts.py --workers 8 --wait-for-banks
python experiments/retailhero_abcd/corrected_selection.py --wait-for-fits --threads 8
python experiments/retailhero_abcd/corrected_seed_extension.py --workers 8
python experiments/retailhero_abcd/corrected_seed_scores.py
python experiments/retailhero_abcd/corrected_ten_seed_hosts.py --workers 16
python experiments/retailhero_abcd/corrected_ten_seed_scores.py --wait-for-fits --threads 4 --publish-to reports/x5-comparison
```

The ten-seed runner verifies and reuses 800 fits in `outputs/retailhero_corrected_oof/` and 125 in `outputs/retailhero_corrected_oof_seed_extension/`. It trains the remaining 675 under the same registered procedure. The combined archive is `outputs/retailhero_corrected_oof_ten_seeds/`. Its fit manifest identifies all 1,600 records, and `selection/complete.json` records the hashes of the published tables.

| Published table | Contents |
|---|---|
| [Configuration scores](../../reports/x5-comparison/corrected-oof-ten-seed-scores.csv) and [fold scores](../../reports/x5-comparison/corrected-oof-ten-seed-fold-scores.csv) | Selection at 10% and 30% reach and the 3,200 held-out fold scores underlying the means. |
| [Individual seed yields and gains](../../reports/x5-comparison/corrected-oof-ten-seed-individual.csv) and [ten-seed summaries](../../reports/x5-comparison/corrected-oof-ten-seed-summary.csv) | Each seed’s gain over its own Original, plus mean yield, mean gain, seed standard deviation, range and number of positive seeds. |
| [Yield by reach](../../reports/x5-comparison/corrected-oof-ten-seed-reach-diagnostics.csv) | Inner tuning and outer held-out yields for each host, configuration and seed. The 20% and 50% reaches are exploratory. |
| [Ranking and fit time](../../reports/x5-comparison/corrected-oof-ten-seed-fit-diagnostics.csv) | Normalized Qini and uplift AUC computed within each held-out fold and weighted by customer count. Fit times are summed across folds. |
| [Targeting overlap](../../reports/x5-comparison/corrected-oof-ten-seed-overlaps.csv) | Share of the top-ranked customers selected by both seeds, averaged across all 45 seed pairs at each reach and weighted by held-out fold size. |

Execute and save the [archived summary of this study](../../notebooks/archive/retailhero_earlier_studies_summary.ipynb) after updating the tables. Run `python experiments/retailhero_abcd/comparison_figures.py --corrected` to copy its selection figure and both heatmaps into the report.

### Checkpoint and adapter diagnostics

Run `python experiments/retailhero_abcd/chaun_checkpoint_audit.py --seed-extension outputs/retailhero_corrected_oof_seed_extension` to replay the first ten epochs of all 50 CHAUN Original fits. The audit checks every epoch’s 10% tuning yield against its saved trace. For each reach and fit it reports the fixed fifth epoch, the mean yield across epochs 1–10, the best of those ten by inner 10% yield and the archived early-stopping choice. [Checkpoint audit](../../reports/x5-comparison/chaun-original-ten-seed-checkpoint-audit.csv)

A separate Qwen3 8B diagnostic trains three adapters on different 2,048-customer subsets of the 8,192-customer reserve and scores all four adapters on the same 8,192 validation customers. The smaller adapters selected 57–59% of the reference adapter’s top 10% and 64–66% of its top 30%. All six paired 95% intervals for yield differences included zero. The host fits use the frozen 8,192-customer adapter throughout. The Qwen command writes the underlying aggregate to `qwen/audit.json` in the five-fold run directory. [Adapter sample-size results](../../reports/x5-comparison/qwen-adapter-size-audit.json)

## KANITE-MMD

Run these commands from the repository root with NumPy, PyTorch, scikit-learn, filelock, Numba and scikit-uplift installed. Supply the private outputs directory containing the original prepared cohort, roster, frozen feature banks and locked policies for the previous three models. The component provenance checks also read the source artifacts named in the archived feature manifests. The default training device is CUDA. For a CPU run, pass `--device cpu` to the training command in a fresh output directory or worktree.

```console
python experiments/retailhero_abcd/kanite.py --inputs /path/to/private/outputs
python experiments/retailhero_abcd/kanite_evaluate.py --inputs /path/to/private/outputs
```

Training resumes verified completed fits under `outputs/retailhero_kanite` and locks all 48 policies and their validation ordering. Evaluation verifies the lock and roster before reading purchase labels. See the [four-model comparison and implementation choices](../../reports/retailhero_abcd/kanite/REPORT.md).

The [X5 results and review guide](../../reports/retailhero_abcd/README.md) includes both models' scores, paired uncertainty intervals and charts at 10%, 20%, 30% and 50% SMS reach.

Use [configurations.py](configurations.py) to assemble the input matrix for any of the 16 configurations or either formula control. This part requires Python and NumPy. Run these commands from the repository root to list the configurations and verify the implementation on synthetic inputs.

```console
python experiments/retailhero_abcd/configurations.py
python experiments/retailhero_abcd/verify_plan.py
```

The Python API takes the six baseline columns for each split and any selected A, B and C feature arrays. Rows must be in the same customer order. It computes D locally from the fixed [Qwen formulas](programs.json). The example uses synthetic arrays to show the interface.

```python
import numpy as np

from experiments.retailhero_abcd.configurations import assemble_configuration

sizes = {"train": 12, "validation": 4, "test": 6}
baseline = {part: np.zeros((n, 6)) for part, n in sizes.items()}
history = {part: np.zeros((n, 16)) for part, n in sizes.items()}
matrices = assemble_configuration("AD", baseline, {"A": history})
assert matrices["test"].shape == (6, 26)
```

## Component builders

| Source | Purpose |
|---|---|
| [baskets.py](baskets.py) | Build A from pre-SMS purchases. |
| [tabular.py](tabular.py) | Build B using TabPFN-3.5 and a doubly robust effect regressor. |
| [qwen.py](qwen.py) and [qwen_recipe.py](qwen_recipe.py) | Build C using Qwen3 8B, with per-customer SMS and no-SMS prompts. |
| [configurations.py](configurations.py) | Build D and its controls, and assemble the selected features for either host. |
| [run.py](run.py) and [hosts.py](hosts.py) | Fit a given host, seed and configuration on the chosen cohort. |
| [schedule.py](schedule.py) | Generate selected feature banks and run their configurations on both hosts. |

## Running with the prepared experiment inputs

The model-fitting path uses the existing X5 study inputs and a Windows CUDA machine. Customer data and downloaded model weights are provisioned separately. The following paths are relative to the repository root.

| Input | Expected location |
|---|---|
| Six-field cohort, treatment, masked outcomes, split indices and integrity manifest | `outputs/retailhero_removal/prepared.npz` and adjacent `data_manifest.json` |
| Customer IDs for the development and evaluation partitions | `outputs/retailhero_followup_v2/roster.npz` and adjacent `prepared.json` |
| Raw basket data for A | `outputs/retailhero_removal/data/clients.csv.gz` and `purchases.csv.gz` in the same directory |
| Eighteen summaries, eight recent transactions, masks and field names for C | `outputs/retailhero_llm/history_inputs.npz` |
| TabPFN-3.5 classifier for B | `outputs/retailhero_abcd/dependencies/tabpfn-v3.5-20260909.safetensors` |
| Offline Qwen3 8B NF4 model and tokenizer | Set `X5_QWEN_MODEL_DIR` to the local checkpoint directory. |
| Native CausalPFN sources and weights | Initialize the repository's CausalPFN submodule or set `X5_CAUSALPFN_REPO`. Set `X5_CAUSALPFN_CHECKPOINT` to the study weights. |
| Author implementation of PTONet | Set `X5_PTONET_SOURCE` to a local copy of [the authors' pinned PTONet.py](https://github.com/euzmin/PUC/blob/6c9f60839fc8707a8d5646de8944f148bcf46c65/models/PTONet.py). |

The host environment needs NumPy, pandas, scikit-learn, PyTorch, FAISS, psutil and the selected host's dependencies. The feature environment also needs TabPFN 10.0.0 for B and Transformers, PEFT, bitsandbytes and Accelerate for Qwen3 8B. Set `X5_FEATURE_PYTHON` to its Python executable if the environments are separate. With the prepared inputs available, the following commands fit one configuration or schedule both hosts.

```console
python experiments/retailhero_abcd/run.py development ptonet 20261123 D
python experiments/retailhero_abcd/schedule.py full --components A B C D
```

The scheduler writes local feature banks, model files, predictions and timings under `outputs/retailhero_abcd/`. See the [experiment protocol](PROTOCOL.md) for the fold rules, feature dimensions and distinction between C and D.

## Five-seed CHAUN experiment

The [CHAUN experiment archive](../../reports/retailhero_abcd/chaun/REPORT.md) records the matched evaluation study. Model fitting uses the prepared X5 splits, the archived full-cohort feature banks and policy locks, PyTorch, filelock, NumPy and scikit-learn. Evaluation also uses Numba, pandas and scikit-uplift. Run these commands from the project root with the prepared study inputs under `outputs/`.

```console
python experiments/retailhero_abcd/chaun.py --pilot
python experiments/retailhero_abcd/chaun.py
python experiments/retailhero_abcd/chaun_report.py --study-root .
```

With the analysis dependencies installed, the last command refreshes the archive tables and Markdown report. It also executes the [CHAUN policy notebook](../../notebooks/retailhero_chaun_vs_causalpfn.ipynb) from the five-fold policy tables. Set `--study-root` to the checkout holding the prepared outputs and frozen Direct LLM predictions. Omit the flag to render from the committed tables alone.

The pilot runs Original with seed 82718. The full command verifies completed cells before resuming. Results from the archived run retain their original code and roster identities. A fresh fit with this checkout uses its own registration.

## Five-seed KANITE replication

Run `python experiments/retailhero_abcd/kanite_five_seeds.py --inputs PATH_TO_STUDY/outputs` to fit all 16 configurations with the five CHAUN and matched CausalPFN/PTONet seeds. The runner uses the original KANITE training settings and saves the 80 fitted policies and their prediction lock under `outputs/retailhero_kanite_five_seeds/`.

## Standalone direct-prompt Qwen benchmark

Use the prepared X5 history archive and the local frozen Qwen3 8B NF4 checkpoint listed above. Inference requires a CUDA device and the Qwen environment. It uses one prompt per evaluation customer, writes verified batches under `outputs/retailhero_direct_llm/`, and resumes a partial run using the same registration. The evaluator needs NumPy, SciPy, Numba and scikit-uplift in the host environment. It reads the completed direct predictions, the original study’s locked predictions under `outputs/retailhero_abcd/full/`, and the evaluation outcomes in `outputs/retailhero_removal/test_labels.npz`. [Benchmark method and results](../../reports/retailhero_abcd/DIRECT_LLM.md)

```console
python experiments/retailhero_abcd/direct_llm.py --data-root PATH_TO_STUDY --model-dir PATH_TO_QWEN3_8B_NF4
python experiments/retailhero_abcd/direct_llm_evaluate.py --data-root PATH_TO_STUDY --predictions PATH_TO_STUDY/outputs/retailhero_direct_llm/full/predictions.npz
```

## Four-model selection at two contact budgets

From the repository root, use the completed KANITE fits in `outputs/retailhero_kanite/` and the historical study outputs to reproduce the validation rankings and paired intervals. The optional `--inputs` directory holds `retailhero_removal/`, `retailhero_followup_v2/`, `retailhero_abcd/full/` and `retailhero_chaun/`. It defaults to `outputs/`.

```sh
python experiments/retailhero_abcd/reach_selection.py
python experiments/retailhero_abcd/comparison_figures.py
```

The figure command and the four notebooks run from the published tables alone. [Four-model report](../../reports/README.md) · [Notebook index](../../notebooks/README.md)

For the matched five-seed replication, run `python experiments/retailhero_abcd/five_seed_report.py --inputs PATH_TO_STUDY/outputs` after both the CausalPFN/PTONet and CHAUN archives are complete. The command also reads the completed five-seed KANITE archive from this checkout's outputs directory (override with `--kanite`). It verifies each fit's completion record, files, customer IDs and primary validation score, then exports the 320 fit timings, environment, reach-specific selections and paired evaluation intervals under `reports/x5-comparison/`.

With the same archives, run `python experiments/retailhero_abcd/five_seed_ranges.py --inputs PATH_TO_STUDY/outputs` to reproduce the notebook tables. The command calculates per-seed evaluation yield at 10%, 20%, 30% and 50% reach and full-ranking Qini and AUUC. It uses shared, treatment-stratified customer resamples for the paired intervals on configuration gains, component effects, model comparisons and budget changes.

## Ten-seed comparison on the 40,008-customer benchmark

On the separate 40,008-customer benchmark, all 16 configurations of PTONet, CHAUN and KANITE have ten training seeds. The commands reuse the PTONet and CHAUN implementations from the prepared historical checkout, the KANITE implementation here and the frozen feature banks. Both training commands resume verified fits. Use the same Python environment as the five-seed study.

```sh
python experiments/retailhero_abcd/ten_seed_extension.py PATH_TO_STUDY cpu
python experiments/retailhero_abcd/ten_seed_extension.py PATH_TO_STUDY cuda
python experiments/retailhero_abcd/ten_seed_report.py PATH_TO_STUDY/outputs
```

The selection table reports validation choices at 10% and 30% reach, including the choice across all ten seeds. The leave-one-out counts give the number of omitted seeds for which the remaining seeds select the same configuration as the full group. Evaluation yield averages the selected configuration’s individual policies over the ten fits on the evaluation customers. The per-seed table includes validation and evaluation yields at all four budgets. [Selection table](../../reports/x5-comparison/ten-seed-selection.csv) · [Per-seed table](../../reports/x5-comparison/ten-seed-scores.csv)
