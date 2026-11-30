"""Render the CHAUN Markdown report, notebook and HTML from the saved aggregate tables."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

if __package__:
    from . import chaun_config as cfg
else:
    import chaun_config as cfg

ROOT = Path(__file__).resolve().parents[2]


def markdown_table(headers, records):
    rows = [headers, ["---"] * len(headers), *records]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def report_sections(directory):
    """Read the same published comparison, policy and coverage tables for both views."""
    meta = json.loads((directory / "results.json").read_bytes())
    if meta["seeds"] != list(cfg.SEEDS) or meta["reaches"] != list(cfg.REACHES):
        raise ValueError("Published seeds or reaches differ from the experiment configuration")
    reach = cfg.PRIMARY_REACH
    comparisons = pd.read_csv(directory / "host-comparisons.csv")
    primary = comparisons[comparisons.reach.eq(reach)].set_index("config", verify_integrity=True)
    core = primary.loc[list(cfg.CORE)]
    decisions = pd.read_csv(directory / "decision-table.csv")
    validation = decisions[decisions.reach.eq(reach)].set_index("config", verify_integrity=True)
    selected = cfg.validation_order(validation.validation_mean_at_10)[0]
    if selected != meta["selected"]:
        raise ValueError("Validation scores disagree with the locked configuration")
    if set(primary.index) != set(cfg.CONFIGS) or selected not in cfg.CORE:
        raise ValueError("Incomplete primary host comparison")
    labels = list(dict.fromkeys(["Original", selected, "ABCD"]))
    host_section = [
        f"## Same inputs at {reach:.0%} reach",
        f"Values are {cfg.SELECTION_METRIC}. CHAUN averages {len(cfg.SEEDS)} fitted policies. "
        "Archived CausalPFN contributes one fitted policy per configuration.",
        markdown_table(
            ["Configuration", "CHAUN", "Archived CausalPFN", "CHAUN minus archived CausalPFN [95% interval]"],
            [
                [c, f"{r.chaun:.2f}", f"{r.causalpfn:.2f}", f"{r.gap:+.2f} [{r.low:+.2f}, {r.high:+.2f}]"]
                for c, r in primary.loc[labels].iterrows()
            ],
        ),
        f"CHAUN led in {(core.gap > 0).sum()} of {len(core)} core configurations. "
        f"{(core.holm16_at_10 < 0.05).sum()} met the exploratory Holm-adjusted 0.05 threshold. "
        "Intervals are pointwise and pair customers across policies.",
    ]
    registered = pd.read_csv(directory / "comparisons.csv")
    cross = registered.loc[registered.reference.eq("causalpfn_Original") & registered.challenger.eq(selected)]
    if len(cross) != 1 or not registered.reach.eq(reach).all():
        raise ValueError("Missing planned comparison for the validation-selected CHAUN policy")
    r = cross.iloc[0]
    planned = [
        "## Planned comparison with archived original CausalPFN",
        f"Validation selected CHAUN {selected}. Its gain over archived original CausalPFN was "
        f"**{r.gain:+.2f}** [{r.low_95:+.2f}, {r.high_95:+.2f}], Holm-adjusted p = {r.p_holm_4:.4f}. "
        f"The adjustment covers the {len(registered)} planned comparisons.",
    ]
    matched = pd.read_csv(directory / "explicit-seed-host-comparisons.csv")
    matched = matched[matched.reach.eq(reach)]
    if (
        matched.duplicated(["seed", "config"]).any()
        or not matched.seed.isin(cfg.SEEDS).all()
        or not (matched.config.isin(cfg.CORE).all())
    ):
        raise ValueError("Unexpected or duplicate seed-matched policy")
    expected = len(cfg.CORE) * len(cfg.SEEDS)
    complete = matched.groupby("config").seed.nunique().eq(len(cfg.SEEDS)).sum()
    coverage = [
        "## Seed-matched CausalPFN replication",
        f"**{len(matched)} of {expected}** seed-matched CausalPFN fits are available. "
        f"**{complete} of {len(cfg.CORE)}** configurations have all {len(cfg.SEEDS)} seed pairs. "
        "Each pair uses the same seed, inputs and evaluation customers.",
    ]
    direct = pd.read_csv(directory / "notebook-tables/direct-scores.csv")
    direct = direct[direct.policy.eq("direct_qwen") & direct.cohort.eq("full")].set_index(
        "reach", verify_integrity=True
    )
    benchmark = [
        "## Shared Direct LLM benchmark",
        "Frozen Qwen3 8B supplies one customer ranking shared across hosts. "
        "Component C supplies a separate LoRA-trained uplift feature to the host model.",
        markdown_table(
            ["Policy", *[f"{r:.0%} reach" for r in cfg.REACHES]],
            [["Direct LLM", *[f"{direct.at[r, 'value']:.2f}" for r in cfg.REACHES]]],
        ),
    ]
    return {
        name: "\n\n".join(parts)
        for name, parts in [
            ("same_inputs", host_section),
            ("planned", planned),
            ("coverage", coverage),
            ("direct", benchmark),
        ]
    }


def render_markdown(directory):
    sections = report_sections(directory)
    points = pd.read_csv(directory / "decision-table.csv").set_index(
        ["config", "reach"], verify_integrity=True
    )
    grid = []
    for c in cfg.CONFIGS:
        r = points.loc[(c, cfg.PRIMARY_REACH)]
        grid.append(
            [
                c,
                f"{r.validation_mean_at_10:.2f}",
                *[f"{points.at[(c, q), 'value']:.2f}" for q in cfg.REACHES],
                f"{r.seed_sd:.2f}",
                f"{r.qini:.5f}",
                f"{r.auuc:.5f}",
                f"{r.fit_seconds / 60:.1f}",
            ]
        )
    planned = pd.read_csv(directory / "comparisons.csv")
    planned_table = markdown_table(
        ["CHAUN challenger", "Reference", "Gain", "Paired 95% interval", "Holm p"],
        [
            [
                r.challenger,
                "Archived original CausalPFN"
                if r.reference == "causalpfn_Original"
                else f"CHAUN {r.reference}",
                f"{r.gain:+.2f}",
                f"[{r.low_95:+.2f}, {r.high_95:+.2f}]",
                f"{r.p_holm_4:.4f}",
            ]
            for r in planned.itertuples()
        ],
    )
    published = json.loads((directory / "results.json").read_bytes())
    archive = json.loads((directory.parent / "results.json").read_bytes())
    counts = archive["counts"]
    ptonet_config = archive["selection"]
    archived = pd.read_csv(directory.parent / "decision-table.csv")
    ptonet = archived[
        archived.host.eq("ptonet") & archived.config.eq(ptonet_config) & archived.reach.eq(cfg.PRIMARY_REACH)
    ].challenger_value.item()
    return (
        "\n\n".join(
            [
                "# X5 RetailHero CHAUN versus CausalPFN",
                sections["same_inputs"],
                sections["planned"],
                planned_table,
                sections["coverage"],
                sections["direct"],
                "## CHAUN configuration scores",
                markdown_table(
                    [
                        "Configuration",
                        f"Validation at {cfg.PRIMARY_REACH:.0%}",
                        *[f"{q:.0%}" for q in cfg.REACHES],
                        f"Seed SD at {cfg.PRIMARY_REACH:.0%}",
                        "Qini",
                        "AUUC",
                        "Fit minutes (sum)",
                    ],
                    grid,
                ),
                "## Historical PTONet comparison",
                f"Archived PTONet {ptonet_config}, selected at "
                f"{cfg.DESIGN['primary_reach']:.0%} validation reach, "
                f"averaged {ptonet:.2f} {cfg.SELECTION_METRIC} at {cfg.PRIMARY_REACH:.0%} "
                "evaluation reach across "
                f"{len(cfg.DESIGN['host_seeds']['ptonet'])} seeds.",
                "## Methods",
                f"The {published['fits']} CHAUN fits used {counts['train']:,} training, "
                f"{counts['validation']:,} validation "
                f"and {counts['test']:,} evaluation customers. Checkpoints maximized "
                f"validation {cfg.SELECTION_METRIC} "
                f"at {cfg.PRIMARY_REACH:.0%} reach. Configuration selection averaged "
                "validation policy values across seeds "
                "and excluded the formula controls. The published intervals condition on "
                "the fitted policies and use "
                f"{published['bootstrap_replicates']:,} common treatment-stratified customer resamples. "
                "The evaluation cohort was examined previously. Fit times include checkpoint replay. "
                "Checkpoint ties favor the earliest epoch. Predictions were locked before scoring. "
                f"The secondary reaches are {' and '.join(f'{r:.0%}' for r in cfg.SECONDARY_REACHES)}. "
                f"The {cfg.EXPLORATORY_REACH:.0%} reach is exploratory. The planned contrasts use two-sided "
                "centered bootstrap p-values with the plus-one correction and Holm adjustment.",
                "A adds purchase history, B the TabPFN uplift estimate, C the Qwen uplift "
                "estimate, and D four fixed formulas. "
                "The model uses nominal IPS. Training seeds were " + ", ".join(map(str, cfg.SEEDS)) + ".",
                "[Decision table](decision-table.csv) · [Seed scores](seed-policies.csv) · "
                "[Seed-matched differences](explicit-seed-host-comparisons.csv) · [Archived "
                "ABCD report](../REPORT.md) · "
                "[Experiment and reproduction instructions]"
                "(../../../experiments/retailhero_abcd/README.md#five-seed-chaun-experiment)",
            ]
        )
        + "\n"
    )


def refresh(study_root=None):
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    if study_root is not None:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("chaun_notebook_tables.py")),
                "--study-root",
                str(study_root),
            ],
            check=True,
        )
    directory = ROOT / "reports/retailhero_abcd/chaun"
    path = ROOT / "notebooks/retailhero_chaun_vs_causalpfn.ipynb"
    report = render_markdown(directory)
    notebook = nbformat.read(path, 4)
    NotebookClient(
        notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
    ).execute(
        env={**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
    )
    html, _ = HTMLExporter().from_notebook_node(notebook)
    with TemporaryDirectory(dir=ROOT) as tmp:
        tmp = Path(tmp)
        for dest, content in [
            (directory / "REPORT.md", report),
            (path, nbformat.writes(notebook) + "\n"),
            (path.with_suffix(".html"), "\n".join(line.rstrip() for line in html.splitlines()) + "\n"),
        ]:
            (tmp / dest.name).write_text(content, encoding="utf-8", newline="\n")
        for dest in (directory / "REPORT.md", path, path.with_suffix(".html")):
            (tmp / dest.name).replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study-root",
        type=Path,
        help="Rebuild aggregate tables from this checkout's prepared outputs first.",
    )
    refresh(parser.parse_args().study_root)
