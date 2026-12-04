import base64
import hashlib
import io
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

from experiments.retailhero_abcd.chaun_config import CORE, REACHES, SEEDS

plt = pytest.importorskip("matplotlib.pyplot")
Image = pytest.importorskip("PIL.Image")
from experiments.retailhero_abcd import stable_figures  # noqa: E402
from experiments.retailhero_abcd import stable_reported as reported  # noqa: E402
from experiments.retailhero_abcd.corrected_figures import fold_gain_figure, seed_gain_figure  # noqa: E402
from experiments.retailhero_abcd.notebook_grid import seed_panels  # noqa: E402
from experiments.retailhero_abcd.stable_reported import REPORTED  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "reports/x5-comparison"


@pytest.mark.parametrize("reach", [0.10, 0.30])
def test_corrected_heatmaps_show_all_ten_seed_gains_and_published_means(reach):
    folds = pd.read_csv(DATA / "corrected-oof-ten-seed-fold-scores.csv")
    scores = pd.read_csv(DATA / "corrected-oof-ten-seed-scores.csv")
    figure = seed_gain_figure(folds, reach)
    try:
        for host, axis in zip(("PTONet", "CHAUN"), figure.axes, strict=True):
            rows = folds[(folds.host == host) & (folds.reach == reach)]
            cap = scores[(scores.host == host) & (scores.reach == reach)].set_index("configuration")
            yields = rows.pivot(index=["fold", "seed"], columns="configuration", values="oof_yield")
            gains = yields.sub(yields["Original"], axis="index")
            weights = rows[rows.configuration == "Original"].set_index(["fold", "seed"]).customers
            totals = gains.mul(weights, axis="index").groupby("seed").sum()
            per_seed = totals.div(weights.groupby("seed").sum(), axis="index")
            expected = per_seed.loc[range(1, 11), list(CORE)].to_numpy().T
            values = axis.images[0].get_array()
            assert values.shape == (16, 11)
            assert not np.ma.getmaskarray(values).any()
            assert np.isfinite(values).all() and len(axis.texts) == 16 * 11
            np.testing.assert_allclose(values[:, :10], expected, atol=1e-10)
            np.testing.assert_allclose(values[:, 10], expected.mean(axis=1), atol=1e-10)
            np.testing.assert_allclose(values[:, 10], cap.loc[list(CORE), "gain"], atol=1e-10)
            assert [tick.get_text() for tick in axis.get_xticklabels()] == [
                *[f"Seed {seed}" for seed in range(1, 11)], "Mean"
            ]
    finally:
        plt.close(figure)


def test_ten_seed_heatmap_rejects_an_incomplete_grid():
    folds = pd.read_csv(DATA / "corrected-oof-ten-seed-fold-scores.csv")
    with pytest.raises(ValueError, match="complete scores"):
        seed_gain_figure(folds.iloc[1:], 0.1)
    with pytest.raises(ValueError, match="10 seeds"):
        seed_gain_figure(folds[folds.seed.le(5)], 0.1)


def test_summary_publishes_corrected_selection_and_both_seed_heatmaps():
    notebook = DATA.parents[1] / "notebooks/archive/retailhero_earlier_studies_summary.ipynb"
    cells = [cell for cell in json.loads(notebook.read_bytes())["cells"] if cell["cell_type"] == "code"]
    report_figures = {
        "selection_figure": ["corrected-oof-selection.png"],
        "seed_gain_figure": ["corrected-oof-seed-gains-10pct.png", "corrected-oof-seed-gains-30pct.png"],
    }
    for function_name, filenames in report_figures.items():
        plot_cells = [cell for cell in cells if f"{function_name}(" in "".join(cell["source"])]
        outputs = [output.get("data", {}) for cell in plot_cells for output in cell["outputs"]]
        images = [base64.b64decode("".join(data["image/png"])) for data in outputs if "image/png" in data]
        assert len(set(images)) == len(filenames)
        for image, filename in zip(images, filenames, strict=True):
            assert (DATA / "figures" / filename).read_bytes() == image, f"Refresh {filename}"


@pytest.mark.parametrize("reach", REACHES)
def test_published_seed_panels_show_every_paired_gain(reach):
    scores = pd.read_csv(DATA / "five-seed-scores.csv")
    models = ["CausalPFN", "PTONet", "CHAUN", "KANITE"]
    figure = seed_panels(scores, models, reach)
    try:
        for model, axis in zip(models, figure.axes, strict=True):
            rows = scores[(scores.model == model) & (scores.reach == reach)]
            wide = rows.pivot(index="configuration", columns="seed", values="evaluation")
            gains = wide.loc[list(CORE), list(SEEDS)] - wide.loc["Original", list(SEEDS)]
            expected = np.column_stack([gains, gains.mean(axis=1)])
            np.testing.assert_allclose(axis.images[0].get_array(), expected)
            assert [tick.get_text() for tick in axis.get_xticklabels()] == [
                "Seed 1", "Seed 2", "Seed 3", "Seed 4", "Seed 5", "Mean"
            ]
            assert [tick.get_text() for tick in axis.get_yticklabels()] == list(CORE)
            assert len(axis.texts) == 16 * 6
    finally:
        plt.close(figure)


def test_incomplete_seed_archive_cannot_render_a_partial_grid():
    scores = pd.read_csv(DATA / "five-seed-scores.csv")
    first = scores.iloc[0]
    with pytest.raises(ValueError, match="all five seeds"):
        seed_panels(scores.iloc[1:], [first.model], first.reach)


def host_notebook(host, archived=False):
    """A model's current notebook, or the archived snapshot that holds its earlier studies."""
    name = f"archive/retailhero_{host.lower()}_earlier_studies" if archived else (
        f"retailhero_{host.lower()}_vs_causalpfn")
    return json.loads((DATA.parents[1] / f"notebooks/{name}.ipynb").read_bytes())["cells"]


def displayed_rows(cells, required_columns):
    """Read the decision table using its columns, allowing other analysis tables alongside it."""
    for cell in cells:
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", ""))
            for markup in re.findall(r"<table\b.*?</table>", html, flags=re.DOTALL):
                table = ElementTree.fromstring(markup)
                columns = {header.text for header in table.findall(".//thead//th")}
                if required_columns <= columns:
                    return table.findall("tbody/tr")
    pytest.fail(f"No displayed table contains columns {sorted(required_columns)}")


def csv_sources(cells):
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    return {Path(name).name for name in re.findall(r'"([\w./-]+\.csv)"', code)}


@pytest.mark.parametrize("notebook", [
    "retailhero_ptonet_vs_causalpfn", "retailhero_chaun_vs_causalpfn",
    "retailhero_kanite_vs_causalpfn", "retailhero_model_summary",
    "retailhero_causalpfn_augmented_vs_causalpfn", "retailhero_tabpfn_vs_causalpfn",
    "retailhero_xlearner_vs_causalpfn", "retailhero_dalearner_vs_causalpfn",
    "retailhero_semester_1_summary", "archive/retailhero_earlier_studies_summary",
    "archive/retailhero_kanite_five_seed_benchmark", "archive/retailhero_ptonet_earlier_studies",
    "archive/retailhero_chaun_earlier_studies",
])
def test_figures_are_distinct_within_each_executed_notebook(notebook):
    cells = json.loads((DATA.parents[1] / "notebooks" / f"{notebook}.ipynb").read_bytes())["cells"]
    seen = {}
    for number, cell in enumerate(cells, start=1):
        for output in cell.get("outputs", []):
            assert output["output_type"] != "error", f"Error output in cell {number}"
            encoded = output.get("data", {}).get("image/png")
            if encoded:
                with Image.open(io.BytesIO(base64.b64decode("".join(encoded)))) as image:
                    pixels = image.convert("RGBA")
                    key = (pixels.size, hashlib.sha256(pixels.tobytes()).digest())
                assert key not in seen, f"Figure repeated in cells {seen.get(key)} and {number}"
                seen[key] = number
    assert seen, "The executed notebook must include its analysis figures"


def test_model_summary_reads_only_the_latest_run():
    cells = json.loads((DATA.parents[1] / "notebooks/retailhero_model_summary.ipynb").read_bytes())["cells"]
    sources = csv_sources(cells)
    # The checkpoint figure repeats the earlier rule in grey beside the latest run.
    latest = sources - {"corrected-oof-ten-seed-reach-diagnostics.csv"}
    assert latest and all(name.startswith("stable-") for name in latest), sorted(sources)
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "corrected_figures" not in code and "notebook_grid" not in code and "five-seed" not in code


def test_causalpfn_notebook_reads_only_the_latest_run():
    path = DATA.parents[1] / "notebooks/retailhero_causalpfn_augmented_vs_causalpfn.ipynb"
    cells = json.loads(path.read_bytes())["cells"]
    sources = csv_sources(cells)
    assert len(sources) >= 8 and all(name.startswith("stable-") for name in sources), sorted(sources)
    headings = [line for cell in cells if cell["cell_type"] == "markdown"
                for line in "".join(cell["source"]).splitlines() if line.startswith("## ")]
    assert len(headings) >= 9


@pytest.mark.parametrize("host", ["PTONet", "CHAUN"])
def test_host_notebooks_follow_the_baseline_section_with_every_view(host):
    cells = host_notebook(host)
    ids = [cell["id"] for cell in cells]
    views = ["base-views", "base-reach", "base-seeds", "base-cohorts", "base-swaps", "base-pooled"]
    start = ids.index("baseline-transfer") + 1
    assert ids[start:start + 2 * len(views)] == [name for view in views for name in (f"{view}-text", view)]
    for view in views:
        cell = cells[ids.index(view)]
        assert cell["outputs"] and all(output["output_type"] == "display_data" for output in cell["outputs"])
    pooled = pd.read_csv(DATA / "stable-pooled-versus-causalpfn.csv")
    original = pooled[pooled.host.eq(host) & pooled.configuration.eq("Original")]
    row = original[original.measure.eq("yield_10")].iloc[0]
    text = "".join(cells[ids.index("base-pooled-text")]["source"])
    interval = f"{row.customer_low:+.2f} to {row.customer_high:+.2f}".replace("-", "−")
    assert f"{row.gain:+.1f}" in text and interval in text


def test_published_latest_run_tables_hold_only_the_reported_configurations():
    assert REPORTED == ("Original", "A", "C", "AC")
    tables = sorted(DATA.glob("stable-*.csv"))
    assert len(tables) >= 25
    for path in tables:
        table = pd.read_csv(path)
        for column in ("configuration", "reference"):
            if column in table.columns:
                assert not table[column].isin(set(CORE) - set(REPORTED)).any(), f"{path.name} {column}"
    # The simultaneous bounds cover the three reported additions of each model and measure.
    for name, hosts in (("stable-oof-scores.csv", 3), ("stable-kanite-oof-scores.csv", 1),
                        ("stable-added-oof-scores.csv", 3)):
        scores = pd.read_csv(DATA / name)
        assert len(scores) == 2 * hosts * 3 * len(REPORTED)
        assert scores.groupby(["bootstrap", "host", "measure"]).critical.nunique().eq(1).all()
        bound = scores.gain - scores.critical * scores.gain_se
        np.testing.assert_allclose(scores.simultaneous_lower, bound, rtol=0, atol=1e-9)
        assert scores.eligible.eq(scores.configuration.eq("Original") | (scores.simultaneous_lower > 0)).all()
        assert scores.groupby(["bootstrap", "host", "measure"]).selected.sum().eq(1).all()


def test_recalculated_tables_are_checked_against_the_run_folders_they_were_given(tmp_path):
    study, kanite = tmp_path / "study", tmp_path / "kanite"
    saved = reported.saved_tables(study, kanite)
    assert {path.relative_to(tmp_path).parts[0] for path in saved.values()} == {"study", "kanite"}
    for name, path in saved.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"saved {name}\n".encode())
        (study / reported.FOLDER).mkdir(exist_ok=True)
        (study / reported.FOLDER /name).write_bytes(f"recalculated {name}\n".encode())
    record = dict(reported=list(REPORTED), sources={name: reported.sha(path) for name, path in saved.items()},
                  files={name: reported.sha(study / reported.FOLDER /name) for name in saved})
    (study / reported.FOLDER / "complete.json").write_text(json.dumps(record), encoding="utf-8")
    for name in saved:
        assert reported.reported_table(name, study, kanite) == study / reported.FOLDER /name
    # Another KANITE run holds other scores, so its recalculated tables are refused. The study's own tables
    # do not depend on the KANITE run and are still accepted. No default folder is read.
    other = tmp_path / "other"
    for path in reported.saved_tables(study, other).values():
        if other in path.parents:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"other scores\n")
    table = "configuration_scores.csv"
    assert reported.reported_table(table, study, other) == study / reported.FOLDER /table
    with pytest.raises(ValueError, match="recalculated from other scores"):
        reported.reported_table("kanite_oof_scores.csv", study, other)
    (study / reported.FOLDER / "versus_causalpfn.csv").write_bytes(b"edited\n")
    with pytest.raises(ValueError, match="changed after it was recalculated"):
        reported.reported_table("versus_causalpfn.csv", study, kanite)


def test_published_tables_keep_lf_line_endings_and_their_recorded_hashes():
    attributes = (DATA.parents[1] / ".gitattributes").read_text(encoding="utf-8").split("\n")
    assert "reports/x5-comparison/*.csv text eol=lf" in attributes
    assert "reports/x5-comparison/*.json text eol=lf" in attributes
    files = sorted([*DATA.glob("*.csv"), *DATA.glob("*.json")])
    assert len(files) >= 60
    for path in files:
        assert b"\r" not in path.read_bytes(), f"{path.name} has CR line endings"
    manifest = json.loads((DATA / "stable-kanite-manifest.json").read_bytes())
    assert len(manifest["published"]) == 11
    for name, digest in manifest["published"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    for manifest_name, count in (("stable-manifest.json", 16), ("stable-chaun-whole-tune-manifest.json", 2)):
        manifest = json.loads((DATA / manifest_name).read_bytes())
        assert len(manifest["published"]) == count
        for name, digest in manifest["published"].items():
            assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name


def test_chaun_checkpoint_loss_check_reproduces_every_fit_and_leaves_test_results_unchanged():
    fits = pd.read_csv(DATA / "stable-chaun-whole-tune-fits.csv")
    assert fits.groupby("stage").size().to_dict() == {"confirm": 40, "oof": 200}
    assert fits.retraced.all()
    changed = fits[fits.epoch_changed]
    assert changed.epoch_changed.sum() == 2 and changed.stage.eq("oof").all()
    assert (fits.study_epoch.ne(fits.whole_split_epoch) == fits.epoch_changed).all()
    table = pd.read_csv(DATA / "stable-chaun-whole-tune-comparison.csv")
    assert len(table) == 3 * 3 * len(REPORTED) and set(table.configuration) == set(REPORTED)
    change = table.gain_whole_split - table.gain_published
    np.testing.assert_allclose(table.gain_change, change, rtol=0, atol=1e-12)
    # The published column repeats the published tables.
    pooled = pd.read_csv(DATA / "stable-pooled-versus-causalpfn.csv")
    pooled = pooled[pooled.host.eq("CHAUN")].set_index(["configuration", "measure"], verify_integrity=True)
    ours = table[table.stage.eq("Pooled")].set_index(["configuration", "measure"], verify_integrity=True)
    for published, column in (("gain", "gain_published"), ("joint_low", "joint_low_published"),
                              ("customer_high", "customer_high_published")):
        np.testing.assert_allclose(ours[column], pooled[published].reindex(ours.index), rtol=0, atol=1e-9)
    # Only the configurations with a changed fit move, and never on the test customers.
    moved = table[table.gain_change.abs() > 1e-9]
    assert set(moved.configuration) == set(changed.configuration) == {"Original"}
    assert not moved.stage.eq("Test").any()
    same = table[~table.configuration.isin(moved.configuration) | table.stage.eq("Test")]
    for column in ("joint_low", "joint_high", "customer_low", "customer_high"):
        ours, theirs = same[f"{column}_whole_split"], same[f"{column}_published"]
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-9)


def test_kanite_tables_use_the_study_baseline_and_combine_like_the_other_models():
    keys = ["configuration", "measure"]
    baseline = pd.read_csv(DATA / "stable-test-scores.csv")
    baseline = baseline[baseline.reference_host.eq("CausalPFN") & baseline.reference.eq("Original")]
    reference = baseline.groupby("measure").reference_value.first()
    test = pd.read_csv(DATA / "stable-kanite-test-scores.csv")
    assert set(test.host) == {"KANITE"} and len(test) == 2 * len(REPORTED) * 3
    against = test[test.reference_host.eq("CausalPFN")].set_index(keys, verify_integrity=True)
    expected = against.index.get_level_values("measure").map(reference)
    np.testing.assert_allclose(against.reference_value, expected, rtol=0, atol=1e-9)
    reach = pd.read_csv(DATA / "stable-kanite-test-reach-versus-causalpfn.csv")
    reach = reach[reach.host.eq("KANITE")]
    averaged = reach.groupby("configuration").buyers_gain.mean()
    qini = against.xs("qini", level="measure").gain.reindex(averaged.index)
    np.testing.assert_allclose(averaged, qini, rtol=0, atol=1e-9)
    seeds = pd.read_csv(DATA / "stable-kanite-test-seed-versus-causalpfn.csv")
    ahead = seeds[seeds.gain > 0].groupby(keys).size().reindex(against.index, fill_value=0)
    assert ahead.eq(against.seeds_better).all()
    pooled = pd.read_csv(DATA / "stable-kanite-pooled-versus-causalpfn.csv")
    pooled = pooled.set_index(keys, verify_integrity=True)
    np.testing.assert_allclose(pooled.test_gain, against.gain.reindex(pooled.index), rtol=0, atol=1e-9)
    versus = pd.read_csv(DATA / "stable-kanite-oof-versus-causalpfn.csv")
    versus = versus[versus.bootstrap.eq("joint")].set_index(keys, verify_integrity=True)
    np.testing.assert_allclose(pooled.out_of_fold_gain, versus.gain.reindex(pooled.index), rtol=0, atol=1e-9)
    weights = np.array([131835, 40008]) / 171843
    combined = weights[0] * pooled.out_of_fold_gain + weights[1] * pooled.test_gain
    np.testing.assert_allclose(pooled.gain, combined, rtol=0, atol=1e-9)
    own = pd.read_csv(DATA / "stable-kanite-oof-scores.csv")
    # Selection follows the joint bootstrap. The customer-only bootstrap is a sensitivity view and agrees.
    chosen = own[own.selected].set_index(["bootstrap", "measure"], verify_integrity=True).configuration
    assert len(chosen) == 6 and chosen.eq("Original").all()
    fits = pd.read_csv(DATA / "stable-kanite-fits.csv")
    assert fits.groupby("stage").size().to_dict() == {"confirm": 40, "oof": 200}
    assert fits.epochs_run.le(50).all()


def test_kanite_notebook_reads_only_the_latest_run():
    path = DATA.parents[1] / "notebooks/retailhero_kanite_vs_causalpfn.ipynb"
    cells = json.loads(path.read_bytes())["cells"]
    sources = csv_sources(cells)
    assert len(sources) >= 10 and all(name.startswith("stable-") for name in sources), sorted(sources)
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert 'HOST = "KANITE"' in code and "read_table" in code and "five-seed" not in code


def test_baseline_views_agree_with_the_published_test_scores():
    scores = pd.read_csv(DATA / "stable-test-scores.csv")
    scores = scores[scores.reference_host.eq("CausalPFN") & scores.reference.eq("Original")]
    scores = scores.set_index(["host", "configuration", "measure"], verify_integrity=True)
    reach = pd.read_csv(DATA / "stable-test-reach-versus-causalpfn.csv")
    assert len(reach) == 14 * 100  # 12 host configurations and the two Qwen-alone rankings.
    # A policy's gain in incremental buyers, averaged over every reach, is its Qini gain.
    qini = scores.xs("qini", level="measure").gain
    averaged = reach.groupby(["host", "configuration"]).buyers_gain.mean().reindex(qini.index)
    np.testing.assert_allclose(averaged, qini, rtol=0, atol=1e-9)
    for percent, measure in ((10, "yield_10"), (30, "yield_30")):
        published = scores.xs(measure, level="measure")
        at = reach[reach.reach.eq(percent)].set_index(["host", "configuration"], verify_integrity=True)
        at = at.reindex(published.index)
        np.testing.assert_allclose(at.yield_gain, published.gain, rtol=0, atol=1e-9)
        np.testing.assert_allclose(at.yield_gain_low, published.customer_low, rtol=0, atol=1e-9)
        np.testing.assert_allclose(at.yield_gain_high, published.customer_high, rtol=0, atol=1e-9)
    seeds = pd.read_csv(DATA / "stable-test-seed-versus-causalpfn.csv")
    ahead = seeds[seeds.gain > 0].groupby(["host", "configuration", "measure"]).size()
    expected = scores.loc[scores.index.get_level_values("host") != "CausalPFN", "seeds_better"]
    assert ahead.reindex(expected.index, fill_value=0).eq(expected).all()
    swaps = pd.read_csv(DATA / "stable-test-swaps-versus-causalpfn.csv")
    assert len(swaps) == 13 * 5 and swaps.usable_draws.eq(5000).all()
    folds = pd.read_csv(DATA / "stable-oof-fold-versus-causalpfn.csv")
    assert len(folds) == 11 * 5 * 3 and folds.customers.eq(26367).all()


def test_qwen_alone_scores_match_the_direct_llm_benchmark_and_the_reach_table():
    alone = pd.read_csv(DATA / "stable-test-llm-alone-scores.csv")
    assert set(alone.configuration) == {"Direct prompt", "Score C alone"} and len(alone) == 6
    baseline = pd.read_csv(DATA / "stable-test-scores.csv")
    baseline = baseline[baseline.reference_host.eq("CausalPFN") & baseline.reference.eq("Original")]
    reference = baseline.groupby("measure").reference_value.first()
    np.testing.assert_allclose(alone.reference_value, alone.measure.map(reference), rtol=0, atol=1e-9)
    direct = alone[alone.configuration.eq("Direct prompt")].set_index("measure")
    archived = pd.read_csv(DATA.parent / "retailhero_abcd/direct-llm-scores.csv")
    archived = archived[archived.cohort.eq("full") & archived.policy.eq("direct_qwen")]
    archived = archived.set_index("reach").value
    np.testing.assert_allclose([direct.at["yield_10", "value"], direct.at["yield_30", "value"]],
                               [archived[0.1], archived[0.3]], rtol=0, atol=1e-9)
    reach = pd.read_csv(DATA / "stable-test-reach-versus-causalpfn.csv")
    curve = reach[reach.host.eq("Qwen3 8B") & reach.configuration.eq("Direct prompt")]
    np.testing.assert_allclose(curve.buyers_gain.mean(), direct.at["qini", "gain"], rtol=0, atol=1e-9)


def test_pooled_comparison_combines_the_published_stages_by_customer_count():
    pooled = pd.read_csv(DATA / "stable-pooled-versus-causalpfn.csv")
    assert len(pooled) == 11 * 3
    keys = ["host", "configuration", "measure"]
    pooled = pooled.set_index(keys, verify_integrity=True)
    test = pd.read_csv(DATA / "stable-test-scores.csv")
    test = test[test.reference_host.eq("CausalPFN") & test.reference.eq("Original")].set_index(keys)
    np.testing.assert_allclose(pooled.test_gain, test.gain.reindex(pooled.index), rtol=0, atol=1e-9)
    versus = pd.read_csv(DATA / "stable-oof-versus-causalpfn.csv")
    own = pd.read_csv(DATA / "stable-oof-scores.csv")
    additions = own[own.bootstrap.eq("joint") & own.host.eq("CausalPFN") & own.configuration.ne("Original")]
    oof = pd.concat([versus[versus.bootstrap.eq("joint")], additions])
    out_of_fold = oof.set_index(keys).gain.reindex(pooled.index)
    np.testing.assert_allclose(pooled.out_of_fold_gain, out_of_fold, rtol=0, atol=1e-9)
    weights = np.array([131835, 40008]) / 171843
    combined = weights[0] * pooled.out_of_fold_gain + weights[1] * pooled.test_gain
    np.testing.assert_allclose(pooled.gain, combined, rtol=0, atol=1e-9)
    chaun = pooled.loc[("CHAUN", "Original")]
    assert chaun.at["yield_10", "customer_low"] > 0 and chaun.at["qini", "joint_low"] < 0
    assert (chaun.seeds_better == 10).all()


@pytest.mark.parametrize("host", ["PTONet", "CHAUN"])
def test_current_host_choices_and_matched_fold_gains(host):
    summary = pd.read_csv(DATA / "corrected-oof-ten-seed-scores.csv")
    summary = summary[summary.host.eq(host)]
    folds = pd.read_csv(DATA / "corrected-oof-ten-seed-fold-scores.csv")
    additions = summary[summary.configuration.ne("Original")]
    top = additions.loc[additions.groupby("reach").gain.idxmax()].set_index("reach")
    selected = summary[summary.selected].set_index("reach", verify_integrity=True)
    cells = host_notebook(host, archived=True)
    needed = {"corrected-oof-ten-seed-scores.csv", "corrected-oof-ten-seed-fold-scores.csv"}
    assert needed <= csv_sources(cells)
    table_rows = displayed_rows(cells, {"Selected policy", "Top addition", "Adjusted 95% lower bound"})
    fold_plots = [c for c in cells if "fold_gain_figure(" in "".join(c["source"])]
    assert any("image/png" in o.get("data", {}) for cell in fold_plots for o in cell.get("outputs", []))
    figure = fold_gain_figure(folds, host, top.configuration)
    try:
        for reach, row, axis in zip((0.1, 0.3), table_rows, figure.axes, strict=True):
            assert row.findtext("th") == f"{reach:.0%}"
            choice, value, addition, gain, bound = [cell.text for cell in row.findall("td")]
            assert choice == selected.at[reach, "configuration"]
            assert addition == top.at[reach, "configuration"]
            np.testing.assert_allclose(
                [float(value), float(gain), float(bound)],
                [selected.at[reach, "oof_yield"], top.at[reach, "gain"], top.at[reach, "simultaneous_lower"]],
                atol=0.005,
            )
            rows = folds[folds.host.eq(host) & folds.reach.eq(reach)]
            cube = rows.pivot(index=["fold", "seed"], columns="configuration", values="oof_yield")
            gains = (cube[addition] - cube["Original"]).unstack("seed")
            plotted = {series.get_label(): series for series in axis.collections}
            for seed in range(1, 11):
                points = plotted[f"Seed {seed}"].get_offsets()
                np.testing.assert_array_equal(np.rint(points[:, 0]), gains.index)
                np.testing.assert_allclose(points[:, 1], gains[seed])
            bars = plotted["Ten-seed mean"].get_segments()
            np.testing.assert_allclose([segment[0, 1] for segment in bars], gains.mean(axis=1))
    finally:
        plt.close(figure)


def test_kanite_view_reports_the_two_models_on_the_matched_evaluation_cohort():
    archived = DATA.parents[1] / "notebooks/archive/retailhero_kanite_five_seed_benchmark.ipynb"
    cells = json.loads(archived.read_bytes())["cells"]
    assert {"five-seed-selected.csv", "five-seed-ranges.csv"} <= csv_sources(cells)
    policies = pd.read_csv(DATA / "five-seed-selected.csv")
    policies = policies[policies.host.isin(["CausalPFN", "KANITE"])]
    ranges = pd.read_csv(DATA / "five-seed-ranges.csv").set_index(["model", "configuration", "reach"])
    rows = displayed_rows(cells, {"Validation", "Evaluation", "Seed range on evaluation"})
    for row, policy in zip(rows, policies.itertuples(), strict=True):
        inputs, validation, evaluation, seed_range = [cell.text for cell in row.findall("td")]
        headings = [cell.text for cell in row.findall("th")]
        assert headings[-1] == policy.selection and inputs == policy.config
        np.testing.assert_allclose(
            [float(validation), float(evaluation)], [policy.validation, policy.evaluation], atol=0.005
        )
        limits = ranges.loc[(policy.host, policy.config, policy.reach)]
        assert seed_range == f"{limits.seed_min:.2f} to {limits.seed_max:.2f}"


def test_report_charts_are_the_ones_the_model_summary_executed():
    from experiments.retailhero_abcd.comparison_figures import STABLE_FIGURES

    notebook = DATA.parents[1] / "notebooks/retailhero_model_summary.ipynb"
    cells = {cell["id"]: cell for cell in json.loads(notebook.read_bytes())["cells"]}
    report = (DATA.parent / "README.md").read_text(encoding="utf-8")
    for cell_id, name in STABLE_FIGURES.items():
        outputs = [output.get("data", {}) for output in cells[cell_id]["outputs"]]
        encoded = next(data["image/png"] for data in outputs if "image/png" in data)
        assert (DATA / "figures" / name).read_bytes() == base64.b64decode("".join(encoded)), f"Refresh {name}"
        assert f"x5-comparison/figures/{name}" in report
    links = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", report)
    assert links and all((DATA.parent / link).exists() for link in links if not link.startswith("http"))


def test_semester_summary_charts_and_text_come_from_its_executed_notebook():
    from experiments.retailhero_abcd.comparison_figures import SEMESTER_FIGURES, SEMESTER_NOTEBOOK

    cells = json.loads((DATA.parents[1] / "notebooks" / SEMESTER_NOTEBOOK).read_bytes())["cells"]
    sources = csv_sources(cells)
    assert len(sources) >= 8 and all(name.startswith("stable-") for name in sources), sorted(sources)
    by_id = {cell["id"]: cell for cell in cells}
    report = (DATA.parent / "semester-1-summary.md").read_text(encoding="utf-8")
    for cell_id, name in SEMESTER_FIGURES.items():
        outputs = [output.get("data", {}) for output in by_id[cell_id]["outputs"]]
        encoded = next(data["image/png"] for data in outputs if "image/png" in data)
        assert (DATA / "figures" / name).read_bytes() == base64.b64decode("".join(encoded)), f"Refresh {name}"
        assert f"x5-comparison/figures/{name}" in report
    links = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", report)
    assert links and all((DATA.parent / link).exists() for link in links if not link.startswith("http"))
    # The report repeats the notebook's sections, with links rewritten for the report's folder.
    relative = {"../reports/x5-comparison": "x5-comparison", "](../reports/": "](",
                "](retailhero_": "](../notebooks/retailhero_"}
    texts = [f"{key}-{part}" for key in SEMESTER_FIGURES for part in ("text", "reading")]
    order = list(by_id)
    assert order.index("scoring-text") < order.index("scoring") < order.index("scoring-reading")
    for cell_id in ("models", *texts, "limits", "conclusions", "compute"):
        text = "".join(by_id[cell_id]["source"])
        for old, new in relative.items():
            text = text.replace(old, new)
        assert text in report, cell_id
    # The seed explanation sits under the table of what is compared.
    models = "".join(by_id["models"]["source"])
    seed_heading = "**Why CausalPFN is fitted once and the other models ten"
    assert models.index("| DA Learner |") < models.index(seed_heading)
    # Check the exact set of policies included in the semester summary.
    policies = {line.split("|")[1].strip() for line in "".join(by_id["glance-text"]["source"]).splitlines()
                if line.startswith("| ") and "---" not in line and "Policy" not in line}
    added = [f"{host} + {name}" for host in ("CausalPFN", "PTONet", "TabPFN")
             for name in ("A (purchase history)", "C (LLM score)", "AC (both)")]
    alone = "Qwen3 8B score C alone"  # The language model's score used as the ranking, with no other model.
    assert policies == {*added, alone, "PTONet", "TabPFN", "X Learner", "DA Learner"}
    assert "direct prompt" not in report.lower()


def test_semester_summary_compute_times_match_the_full_report():
    def minutes(text):
        hours, mins = re.search(r"(\d+) h", text), re.search(r"(\d+) min", text)
        return 60 * int(hours.group(1) if hours else 0) + int(mins.group(1) if mins else 0)

    heading = "## Compute time and environment"
    report = (DATA.parent / "semester-1-summary.md").read_text(encoding="utf-8")
    section = report[report.index(heading):report.index("## Where to read more")]
    assert "| Approach | Device | Wall-clock time |" in section
    # The total is the full report's runs without the KANITE run, which this summary does not cover.
    full = (DATA.parent / "README.md").read_text(encoding="utf-8")
    run_row = r"^\| ([A-Za-z-]+ run), [^|]*\|[^|]*\| ([^|]+) \|$"
    runs = dict(re.findall(run_row, full[full.index(heading):], flags=re.M))
    assert len(runs) == 6 and "KANITE run" in runs
    total = sum(minutes(value) for name, value in runs.items() if name != "KANITE run")
    rented = minutes(runs["TabPFN run"])
    sentence = r"about \*\*(.+?)\*\* of wall-clock time: (.+?) on one workstation and (.+?) on a rented"
    stated = re.search(sentence, section)
    assert [minutes(part) for part in stated.groups()] == [total, total - rented, rented]
    assert total == 13 * 60 + 47
    # The environment is the full report's, word for word.
    environment = full[full.index("| Environment | |"):full.index("[Fit records]")].strip()
    assert environment in section


def test_cuped_check_starts_from_the_published_gains_and_changes_only_the_outcome():
    cuped = pd.read_csv(DATA / "stable-cuped-versus-causalpfn.csv")
    keys = ["host", "configuration", "measure"]
    versus_baseline = cuped[cuped.reference_host.eq("CausalPFN") & cuped.reference.eq("Original")]
    pooled = versus_baseline[versus_baseline.stage.eq("pooled")].set_index(keys)
    assert pooled.index.is_unique
    # Before CUPED, the table holds the published pooled gains and intervals of every model.
    published = pd.concat([pd.read_csv(DATA / name) for name in (
        "stable-pooled-versus-causalpfn.csv", "stable-kanite-pooled-versus-causalpfn.csv",
        "stable-added-pooled-versus-causalpfn.csv")]).set_index(keys)
    assert len(published) == 27 * 3 and set(published.index) < set(pooled.index)
    columns = ["gain", "joint_low", "joint_high", "customer_low", "customer_high"]
    np.testing.assert_allclose(pooled.loc[published.index, columns], published[columns], rtol=0, atol=1e-9)
    for stage, column in (("out of fold", "out_of_fold_gain"), ("test", "test_gain")):
        ours = versus_baseline[versus_baseline.stage.eq(stage)].set_index(keys).gain
        np.testing.assert_allclose(ours[published.index], published[column], rtol=0, atol=1e-9)
    alone = pd.read_csv(DATA / "stable-score-alone.csv")
    alone = alone[alone.configuration.eq("Score C alone")].set_index(["stage", "measure"])
    ours = cuped[cuped.configuration.eq("Score C alone")].set_index(["stage", "measure"])
    assert len(ours) == 9
    np.testing.assert_allclose(ours.loc[alone.index, columns], alone[columns], rtol=0, atol=1e-9)
    # The prediction is balanced between the arms, as a quantity fixed before the SMS must be.
    covariate = pd.read_csv(DATA / "stable-cuped-covariate.csv")
    assert list(covariate.group) == [*(f"fold {fold}" for fold in range(1, 6)), "test"]
    assert covariate.customers.sum() == 171843 and covariate.customers.iloc[-1] == 40008
    assert (covariate.prediction_gap_between_arms.abs() < 2.5 * covariate.prediction_gap_standard_error).all()
    assert covariate.theta.between(0.95, 1.05).all() and covariate.variance_removed.between(0.18, 0.21).all()
    # CUPED removes about that share of each comparison's variance and shifts no estimate by much.
    ratio = (cuped.cuped_standard_error / cuped.standard_error) ** 2
    np.testing.assert_allclose(cuped.variance_ratio, ratio, rtol=0, atol=1e-12)
    qini = versus_baseline[versus_baseline.measure.eq("qini")]
    assert qini.variance_ratio.between(0.74, 0.86).all()
    assert qini.joint_interval_ratio.between(0.85, 0.93).all()
    assert ((versus_baseline.cuped_gain - versus_baseline.gain).abs() < versus_baseline.standard_error).all()
    # The comparisons of the eight preregistered claims are in the table, and none clears zero on test.
    claims = pd.read_csv(DATA / "stable-test-claims.csv")
    claims = claims[claims.family.eq("primary")]
    registered = claims.merge(cuped[cuped.stage.eq("test")], on=[*keys, "reference_host", "reference"],
                              validate="one_to_one", suffixes=("_claim", ""))
    assert len(registered) == 8
    np.testing.assert_allclose(registered.gain, registered.gain_claim, rtol=0, atol=1e-9)
    assert (registered.cuped_joint_low < 0).all() and (registered.cuped_joint_high > 0).all()
    manifest = json.loads((DATA / "stable-cuped-manifest.json").read_bytes())
    assert manifest["reproduced"] == 90 and manifest["reps"] == 5000 and len(manifest["published"]) == 2
    for name, digest in manifest["published"].items():
        content = (DATA / name).read_bytes()
        assert b"\r" not in content and hashlib.sha256(content).hexdigest() == digest, name
    for name, digest in manifest["reproduced_tables"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name


ADDED = {"TabPFN": 10, "X Learner": 10, "DA Learner": 10}  # Seeds fitted for each model added later.
WEIGHTS = np.array([131835, 40008]) / 171843


def test_added_models_use_the_study_baseline_and_combine_like_the_other_models():
    keys = ["host", "configuration", "measure"]
    baseline = pd.read_csv(DATA / "stable-test-scores.csv")
    baseline = baseline[baseline.reference_host.eq("CausalPFN") & baseline.reference.eq("Original")]
    reference = baseline.groupby("measure").reference_value.first()
    test = pd.read_csv(DATA / "stable-added-test-scores.csv")
    assert set(test.host) == set(ADDED) and len(test) == len(ADDED) * 2 * len(REPORTED) * 3
    against = test[test.reference_host.eq("CausalPFN")].set_index(keys, verify_integrity=True)
    expected = against.index.get_level_values("measure").map(reference)
    np.testing.assert_allclose(against.reference_value, expected, rtol=0, atol=1e-9)
    reach = pd.read_csv(DATA / "stable-added-test-reach-versus-causalpfn.csv")
    # The reach table also carries the stored 2,048-customer estimate used alone, which is not a model policy.
    assert set(reach[~reach.configuration.isin(REPORTED)].configuration) == {"Feature B alone"}
    policies = reach[reach.host.isin(ADDED) & reach.configuration.isin(REPORTED)]
    averaged = policies.groupby(["host", "configuration"]).buyers_gain.mean()
    for name in ("stable-test-reach-versus-causalpfn.csv", "stable-test-swaps-versus-causalpfn.csv",
                 "stable-test-share-ahead.csv"):
        merged = stable_figures.read_table(DATA, name)
        assert set(merged[merged.host.isin(ADDED)].configuration) == set(REPORTED), name
    qini = against.xs("qini", level="measure").gain.reindex(averaged.index)
    np.testing.assert_allclose(averaged, qini, rtol=0, atol=1e-9)
    # Only the ten-seed models have a seed-by-seed table, and it agrees with the count in the test scores.
    seeds = pd.read_csv(DATA / "stable-added-test-seed-versus-causalpfn.csv")
    assert set(seeds.host) == {host for host, fitted in ADDED.items() if fitted == 10}
    assert seeds.groupby(keys).seed.nunique().eq(10).all()
    # The stored 2,048-customer estimate is one ranking, so it has no seed rows.
    assert set(seeds.configuration) == set(REPORTED)
    assert seeds.groupby(keys).value.nunique().eq(10).all()
    ahead = seeds[seeds.gain > 0].groupby(keys).size()
    seeded = against[against.index.get_level_values("host").isin(set(seeds.host))]
    assert ahead.reindex(seeded.index, fill_value=0).eq(seeded.seeds_better).all()
    pooled = pd.read_csv(DATA / "stable-added-pooled-versus-causalpfn.csv")
    pooled = pooled.set_index(keys, verify_integrity=True)
    assert len(pooled) == len(ADDED) * len(REPORTED) * 3
    np.testing.assert_allclose(pooled.test_gain, against.gain.reindex(pooled.index), rtol=0, atol=1e-9)
    versus = pd.read_csv(DATA / "stable-added-oof-versus-causalpfn.csv")
    versus = versus[versus.bootstrap.eq("joint")].set_index(keys, verify_integrity=True)
    np.testing.assert_allclose(pooled.out_of_fold_gain, versus.gain.reindex(pooled.index), rtol=0, atol=1e-9)
    combined = WEIGHTS[0] * pooled.out_of_fold_gain + WEIGHTS[1] * pooled.test_gain
    np.testing.assert_allclose(pooled.gain, combined, rtol=0, atol=1e-9)
    fits = pd.read_csv(DATA / "stable-added-fits.csv")
    expected = {host: 6 * len(REPORTED) * fitted for host, fitted in ADDED.items()}
    assert fits.groupby("host").size().to_dict() == expected
    assert list(fits.columns) == list(pd.read_csv(DATA / "stable-fits.csv", nrows=0).columns)
    manifest = json.loads((DATA / "stable-added-manifest.json").read_bytes())
    assert manifest["reported"] == list(REPORTED) and len(manifest["published"]) == 14
    assert all(len(manifest["seeds"][host]) == 10 for host in ADDED)
    assert len({tuple(manifest["seeds"][host]) for host in ADDED}) == 1
    # In both stages a TabPFN purchase model sees every training customer of its group: the limit is far above
    # the number available, and the fold fits and the test fits are one run.
    assert manifest["tabpfn_context"] == dict(out_of_fold=1000000, test=1000000)
    designs, test_designs = manifest["designs"], manifest["test_designs"]
    assert all(designs[host] == test_designs[host] for host in ADDED)
    for name, digest in manifest["published"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name


def test_pooled_tables_give_intervals_and_no_p_values():
    for name in ("stable-pooled-versus-causalpfn.csv", "stable-kanite-pooled-versus-causalpfn.csv",
                 "stable-added-pooled-versus-causalpfn.csv"):
        columns = set(pd.read_csv(DATA / name, nrows=0).columns)
        assert not {c for c in columns if c.endswith("_p") or c.endswith("lower95")}, name
        assert {"joint_low", "joint_high", "customer_low", "customer_high"} <= columns, name
    code = (DATA.parents[1] / "experiments/retailhero_abcd/stable_figures.py").read_text(encoding="utf-8")
    assert "Holm p over" not in code and "def holm" not in code


def test_each_model_against_the_classical_learners_mirrors_the_pooled_comparison():
    versus = pd.read_csv(DATA / "stable-versus-classical.csv")
    # Two references, the six other models' Original, three groups of customers and three measures.
    assert len(versus) == 2 * 6 * 3 * 3
    assert set(versus.reference_host) == {"X Learner", "DA Learner"}
    assert set(versus.configuration) == {"Original"}
    assert set(versus.stage) == {"out of fold", "test", "pooled"}
    pooled = pd.read_csv(DATA / "stable-added-pooled-versus-causalpfn.csv")
    pooled = pooled[pooled.configuration.eq("Original")].set_index(["host", "measure"], verify_integrity=True)
    mirrored = versus[versus.host.eq("CausalPFN") & versus.stage.eq("pooled")]
    mirrored = mirrored.set_index(["reference_host", "measure"], verify_integrity=True)
    # CausalPFN against a classical learner is that learner against CausalPFN with the sign turned.
    np.testing.assert_allclose(mirrored.gain, -pooled.gain.reindex(mirrored.index), rtol=0, atol=1e-9)
    np.testing.assert_allclose(mirrored.joint_low, -pooled.joint_high.reindex(mirrored.index), rtol=0,
                               atol=1e-9)
    stages = versus.pivot(index=["host", "reference_host", "measure"], columns="stage", values="gain")
    combined = WEIGHTS[0] * stages["out of fold"] + WEIGHTS[1] * stages["test"]
    np.testing.assert_allclose(stages["pooled"], combined, rtol=0, atol=1e-9)


def test_stored_scores_used_alone_agree_with_the_published_qwen_ranking():
    alone = pd.read_csv(DATA / "stable-score-alone.csv")
    assert set(alone.configuration) == {"Feature B alone", "Score C alone"} and len(alone) == 2 * 3 * 3
    assert "seeds_better" not in alone.columns  # One ranking against one baseline fit has no seeds to count.
    published = pd.read_csv(DATA / "stable-test-llm-alone-scores.csv")
    published = published[published.configuration.eq("Score C alone")].set_index("measure")
    ours = alone[alone.configuration.eq("Score C alone") & alone.stage.eq("test")].set_index("measure")
    for column in ("value", "reference_value", "gain", "joint_low", "customer_high"):
        np.testing.assert_allclose(ours[column], published[column].reindex(ours.index), rtol=0, atol=1e-9)


def test_detectable_gain_is_a_fixed_multiple_of_the_standard_error():
    from statistics import NormalDist

    table = pd.read_csv(DATA / "stable-detectable-gain.csv")
    z = NormalDist().inv_cdf
    np.testing.assert_allclose(table.detectable_gain, (z(0.95) + z(0.8)) * table.standard_error, rtol=1e-12)
    np.testing.assert_allclose(table.detectable_gain_holm, (z(1 - 0.05 / 8) + z(0.8)) * table.standard_error,
                               rtol=1e-12)
    share = table.detectable_gain / table.baseline_value
    np.testing.assert_allclose(table.detectable_share_of_baseline, share, rtol=1e-12)
    assert set(table.stage) == {"out of fold", "test", "pooled", "test, preregistered draws"}
    # Six models are compared with the baseline, and C is tested on each of the seven with and without A.
    assert table.groupby(["stage", "measure"]).size().eq(6 + 7 + 7).all()
    # The standard error on test matches the width of the published interval for the same contrast.
    test = pd.read_csv(DATA / "stable-test-scores.csv")
    row = test[test.host.eq("CHAUN") & test.configuration.eq("Original") & test.reference_host.eq("CausalPFN")
               & test.measure.eq("qini")].iloc[0]
    ours = table[table.stage.eq("test, preregistered draws") & table.host.eq("CHAUN")]
    ours = ours[ours.measure.eq("qini") & ours.comparison.eq("Original against CausalPFN Original")].iloc[0]
    assert ours.gain == pytest.approx(row.gain, abs=1e-9)
    assert 3.5 * ours.standard_error < row.joint_high - row.joint_low < 4.3 * ours.standard_error


def test_seed_checks_report_agreement_between_fits():
    seeds = pd.read_csv(DATA / "stable-tabpfn-seed-check.csv")
    assert all(sorted(fits) == [1, 1, 1, 3] for _, fits in seeds.groupby("sample").fits)
    agreement = pd.read_csv(DATA / "stable-tabpfn-seed-agreement.csv")
    full = agreement[agreement["sample"].eq("all training customers")]
    small = agreement[agreement["sample"].ne("all training customers")]
    assert len(full) == len(small) == 3 and full.spearman.min() > small.spearman.max()
    baseline = pd.read_csv(DATA / "stable-causalpfn-seeds.csv")
    published = baseline[baseline.published]
    assert set(published.stage) == {"out of fold", "test", "pooled"}
    assert (published[["yield_10_change", "yield_30_change", "qini_change"]] == 0).all().all()
    pooled = pd.read_csv(DATA / "stable-pooled-versus-causalpfn.csv")
    qini = pooled[pooled.measure.eq("qini")].baseline_value.iloc[0]
    assert published[published.stage.eq("pooled")].qini.item() == pytest.approx(qini, abs=1e-9)


@pytest.mark.parametrize("notebook, host", [("retailhero_tabpfn_vs_causalpfn", "TabPFN"),
                                            ("retailhero_xlearner_vs_causalpfn", "X Learner"),
                                            ("retailhero_dalearner_vs_causalpfn", "DA Learner")])
def test_added_model_notebooks_read_only_the_latest_run(notebook, host):
    cells = json.loads((DATA.parents[1] / "notebooks" / f"{notebook}.ipynb").read_bytes())["cells"]
    sources = csv_sources(cells)
    assert len(sources) >= 10 and all(name.startswith("stable-") for name in sources), sorted(sources)
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert f'HOST = "{host}"' in code and "read_table" in code
    for cell in cells:
        for output in cell.get("outputs", []):
            assert output["output_type"] != "error"

