# RetailHero ABCD results notebook

The [CHAUN versus CausalPFN notebook](retailhero_chaun_vs_causalpfn.ipynb) and [HTML report](retailhero_chaun_vs_causalpfn.html) compare five-seed CHAUN policies with CausalPFN and show the available seed-matched comparisons. Run `python experiments/retailhero_abcd/chaun_report.py` from the repository root to regenerate both alongside the Markdown report from the same published tables.

Open [the executed notebook](retailhero_ptonet_vs_causalpfn.ipynb) to compare CausalPFN and PTONet across all 16 core configurations and the 10%, 20%, 30% and 50% SMS budgets. The saved figures and tables can be viewed directly on GitHub.

Sections 1–2 give the multi-budget overview. Starting in section 3, reach-specific results default to 10%. The direct Qwen comparison near the end shows how a frozen Qwen3 8B ranks the same 40,008 customers at the selected budget. Its table includes the baseline and all four components for both hosts, the standalone LoRA score, and random targeting. The chart shows the difference from each of those six policies at the default 10% budget, with paired 95% confidence intervals. [Direct LLM protocol and results](../reports/retailhero_abcd/DIRECT_LLM.md).

To run it locally, use Python 3.10 or newer and run these commands from the repository root.

```sh
python -m pip install -e ".[analysis]"
python -m jupyterlab notebooks/retailhero_ptonet_vs_causalpfn.ipynb
```

Select **Run All Cells** to refresh the analysis from the [published summaries](../reports/retailhero_abcd/README.md) on CPU. Set `REACH` near the top to choose the SMS budget. For individual budget profiles, choose `BUDGET_HOST` and `BUDGET_CONFIGS` in the budget comparison section. The `EXPORT` cell saves PNGs and CSVs under `reports/retailhero_abcd/notebook-exports/`.
