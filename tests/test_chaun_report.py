import shutil
from pathlib import Path

import pandas as pd
import pytest

from experiments.retailhero_abcd import chaun_config as cfg
from experiments.retailhero_abcd.chaun_report import render_markdown, report_sections

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/retailhero_abcd/chaun"


def test_archive_report_reproduces_from_its_own_study():
    report = (REPORT / "REPORT.md").read_text(encoding="utf-8")
    assert render_markdown(REPORT) == report
    for section in report_sections(REPORT).values():
        assert report.count(section) == 1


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
