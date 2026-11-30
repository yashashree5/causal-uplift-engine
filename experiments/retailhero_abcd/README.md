# X5 configurations for PTONet and CausalPFN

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

The [executed comparison notebook](../../notebooks/retailhero_chaun_vs_causalpfn.ipynb) reads the committed aggregate tables on CPU. Model fitting uses the prepared X5 splits, the archived full-cohort feature banks and policy locks, PyTorch, filelock, NumPy and scikit-learn. Evaluation also uses Numba, pandas and scikit-uplift. Run these commands from the project root with the prepared study inputs under `outputs/`.

```console
python experiments/retailhero_abcd/chaun.py --pilot
python experiments/retailhero_abcd/chaun.py
python experiments/retailhero_abcd/chaun_report.py --study-root .
```

With the analysis dependencies installed, the last command refreshes the aggregate tables, Markdown report, executed notebook and HTML export. Set `--study-root` to the checkout holding the prepared outputs and frozen Direct LLM predictions. Omit the flag to render from the committed tables alone.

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
