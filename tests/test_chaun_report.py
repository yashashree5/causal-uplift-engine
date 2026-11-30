import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from experiments.retailhero_abcd import chaun_config as cfg
from experiments.retailhero_abcd.chaun_report import render_markdown, report_sections

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/retailhero_abcd/chaun"


def test_published_views_share_the_current_results():
    assert render_markdown(REPORT) == (REPORT / "REPORT.md").read_text(encoding="utf-8")
    notebook = json.loads((ROOT / "notebooks/retailhero_chaun_vs_causalpfn.ipynb").read_bytes())
    rendered = [
        "".join(output["data"]["text/markdown"])
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
        if "text/markdown" in output.get("data", {})
    ]
    sections = report_sections(REPORT)
    for key in ("same_inputs", "planned", "coverage"):
        assert sections[key] in rendered
    assert rendered.index(sections["same_inputs"]) < rendered.index(sections["planned"])
    assert rendered.count(sections["direct"].split("\n\n", 1)[1]) == 1


def test_seed_coverage_tracks_completed_pairs(tmp_path):
    dest = tmp_path / "chaun"
    shutil.copytree(REPORT, dest)
    path = dest / "explicit-seed-host-comparisons.csv"
    pair = pd.DataFrame([dict(config=cfg.CORE[0], seed=cfg.SEEDS[0], reach=cfg.PRIMARY_REACH)])
    pair.to_csv(path, index=False)
    assert f"**1 of {len(cfg.CORE) * len(cfg.SEEDS)}**" in report_sections(dest)["coverage"]
    pd.concat([pair, pair]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate seed-matched"):
        report_sections(dest)


def test_validation_ties_use_design_order_and_exclude_controls():
    means = dict.fromkeys(cfg.CONFIGS, 1)
    means["D_random"] = 100
    assert cfg.validation_order(means) == list(cfg.CORE)
