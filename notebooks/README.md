# X5 RetailHero notebooks

| Analysis | Executed notebook | Report |
|---|---|---|
| Four-model summary and shared direct Qwen benchmark | [Four-model notebook](retailhero_four_model_summary.ipynb) | [Summary](../reports/README.md) |
| CausalPFN vs PTONet | [PTONet notebook](retailhero_ptonet_vs_causalpfn.ipynb) | [Comparison](../reports/x5-causalpfn-vs-ptonet.md) |
| CausalPFN vs CHAUN | [CHAUN notebook](retailhero_chaun_vs_causalpfn.ipynb) | [Comparison](../reports/x5-causalpfn-vs-chaun.md) |
| CausalPFN vs KANITE | [KANITE notebook](retailhero_kanite_vs_causalpfn.ipynb) | [Comparison](../reports/x5-causalpfn-vs-kanite.md) |

Each notebook starts with the configurations selected at 10% and 30% SMS reach. Each comparison reports CausalPFN Baseline and uses the best augmented CausalPFN as the reference. All four read published aggregate tables and run on CPU. The PTONet and CHAUN notebooks retain their original study analyses after the two-budget results.

To explore a notebook locally, run these commands from the repository root and select **Run All Cells**.

```sh
python -m pip install -e ".[analysis]"
python -m jupyterlab notebooks
```

In the PTONet and CHAUN study sections, set `REACH` to explore a particular SMS budget or change `BUDGET_CONFIGS` to follow individual configurations. The CHAUN study also has an [HTML snapshot](retailhero_chaun_vs_causalpfn.html). [Published evaluation grid](../reports/retailhero_abcd/kanite/grid.csv) · [Shared validation scores](../reports/x5-comparison/validation.csv)

## Archived baseline notebooks

[Criteo](archive/baseline_criteo.ipynb) and [Hillstrom](archive/baseline_hillstrom.ipynb) contain the executed CausalPFN baseline reproductions.
