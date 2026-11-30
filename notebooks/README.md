# X5 RetailHero notebooks

| Analysis | Executed notebook | Report |
|---|---|---|
| Four-model summary and shared direct Qwen benchmark | [Four-model notebook](retailhero_four_model_summary.ipynb) | [Summary](../reports/README.md) |
| CausalPFN vs PTONet | [PTONet notebook](retailhero_ptonet_vs_causalpfn.ipynb) | [Comparison](../reports/x5-causalpfn-vs-ptonet.md) |
| CausalPFN vs CHAUN | [CHAUN notebook](retailhero_chaun_vs_causalpfn.ipynb) | [Comparison](../reports/x5-causalpfn-vs-chaun.md) |
| CausalPFN vs KANITE | [KANITE notebook](retailhero_kanite_vs_causalpfn.ipynb) | [Comparison](../reports/x5-causalpfn-vs-kanite.md) |

Each notebook opens with the completed five-seed results at 10% and 30% SMS reach, followed by the earlier study. Each comparison reports CausalPFN Baseline and uses the best augmented CausalPFN as the reference. The notebooks run on CPU. Their timing tables show the devices used for the original fits. The four-model notebook also shows the two Qwen workloads timed separately. [Five-seed fit records](../reports/x5-comparison/five-seed-fits.csv) · [Five-seed selections](../reports/x5-comparison/five-seed-selected.csv) · [Shared Qwen costs](../reports/README.md#shared-qwen-costs)

Open **Five-seed ranges across SMS budgets** in any X5 notebook to see mean yield and the five-seed minimum and maximum at 10%, 20%, 30% and 50% reach. The companion plot shows paired 95% intervals for gains over each model’s Baseline. Edit `CONFIGS_BY_MODEL` to view other configurations. [Range table for all 16 configurations](../reports/x5-comparison/five-seed-ranges.csv)

The **Validation and evaluation** plots show all 16 configurations at 10% and 30% reach and mark the validation-selected configurations. **Per-seed gains for every configuration** shows the five individual gains and their mean at both reaches. Edit `SEED_REACHES` to include 20% and 50%. Each pairwise notebook also covers component contributions and removal, budget changes, same-input differences, and ranking quality. [Individual seed scores](../reports/x5-comparison/five-seed-scores.csv)

To explore a notebook locally, run these commands from the repository root and select **Run All Cells**.

```sh
python -m pip install -e ".[analysis]"
python -m jupyterlab notebooks
```

In the PTONet and CHAUN study sections, set `REACH` to explore a particular SMS budget or change `BUDGET_CONFIGS` to follow individual configurations. The CHAUN study also has an [HTML snapshot](retailhero_chaun_vs_causalpfn.html). [Published evaluation grid](../reports/retailhero_abcd/kanite/grid.csv) · [Shared validation scores](../reports/x5-comparison/validation.csv)

## Archived baseline notebooks

[Criteo](archive/baseline_criteo.ipynb) and [Hillstrom](archive/baseline_hillstrom.ipynb) contain the executed CausalPFN baseline reproductions.
