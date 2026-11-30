import numpy as np
import pandas as pd
import pytest

from eval import metrics
from eval.harness import (
    PREDICTION_COLUMNS,
    bootstrap_intervals,
    evaluate,
    evaluate_by_fold,
    main,
    paired_bootstrap,
    save_run,
    validate_predictions,
)

# Ten clients ranked by uplift (highest first). Worked by hand:
#   treated buy 3 of 5, control buy 2 of 5, so random targeting gains ATE = 0.2.
#   top 20%: c00 (treated, buys), c01 (control, no) -> uplift 1 - 0 = 1.
#   top 40%: treated c00, c02 both buy; control c01, c03 do not -> 1.
#   top 60%: treated buy 2 of 3, control buy 1 of 3 -> 1/3.
#   CausalPFN Qini curve (normalized by its last point, 1):
#     0, 1, 2, 2, 2, 1, 2/3, 0, 1/2, 1 -> mean 61/60.
#   sklift Qini AUC = (32/3 - 5) / (23.5 - 5) = 34/111; AUUC = (18.4 - 10) / (35.6 - 10) = 21/64.
TOY = pd.DataFrame(
    {
        "client_id": [f"c{i:02d}" for i in range(10)],
        "fold": [0, 1, 2, 3, 4] * 2,
        "treatment_flg": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        "target": [1, 0, 1, 0, 0, 1, 0, 1, 1, 0],
        "uplift": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
    }
)
TOY_REACHES = (0.2, 0.4, 0.6)


def _rct(n=4000, seed=0, effect=0.15):
    """Randomized trial where only clients with x > 0 respond to the SMS."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.integers(0, 2, size=n)
    true_uplift = effect * (x > 0)
    y = (rng.random(n) < 0.2 + true_uplift * t).astype(int)
    return pd.DataFrame(
        {
            "client_id": [f"id{i}" for i in range(n)],
            "fold": rng.integers(0, 5, size=n),
            "treatment_flg": t,
            "target": y,
            "uplift": true_uplift + rng.normal(scale=0.01, size=n),
        }
    )


def test_toy_dataset_known_answers():
    scores = evaluate(TOY, TOY_REACHES)
    assert scores["ate"] == pytest.approx(0.2)
    assert scores["qini"] == pytest.approx(61 / 60, abs=1e-6)
    assert scores["qini_auc"] == pytest.approx(34 / 111)
    assert scores["auuc"] == pytest.approx(21 / 64)
    assert scores["uplift_at_20"] == pytest.approx(1.0)
    assert scores["uplift_at_40"] == pytest.approx(1.0)
    assert scores["uplift_at_60"] == pytest.approx(1 / 3)
    assert scores["buyers_per_1000_sms_at_60"] == pytest.approx(1000 / 3)
    assert scores["gain_over_random_at_20"] == pytest.approx(800.0)
    assert scores["gain_over_random_at_60"] == pytest.approx(1000 / 3 - 200)


def test_scores_do_not_depend_on_row_order():
    shuffled = TOY.sample(frac=1, random_state=7)
    assert evaluate(shuffled, TOY_REACHES) == evaluate(TOY, TOY_REACHES)


def test_good_ranking_beats_reversed_ranking():
    frame = _rct()
    good = evaluate(frame)
    bad = evaluate(frame.assign(uplift=-frame["uplift"]))
    for metric in ("qini", "qini_auc", "auuc", "gain_over_random_at_30"):
        assert good[metric] > bad[metric]
    assert good["gain_over_random_at_30"] > 0


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("ties", [False, True])
def test_metrics_match_scikit_uplift(seed, ties):
    sklift = pytest.importorskip("sklift.metrics")
    rng = np.random.default_rng(seed)
    n = int(rng.integers(200, 3000))
    t = rng.integers(0, 2, size=n)
    y = (rng.random(n) < 0.2 + 0.1 * t).astype(int)
    uplift = rng.integers(0, 5, size=n).astype(float) if ties else rng.normal(size=n)
    assert metrics.qini_auc_score(y, uplift, t) == pytest.approx(sklift.qini_auc_score(y, uplift, t))
    assert metrics.uplift_auc_score(y, uplift, t) == pytest.approx(sklift.uplift_auc_score(y, uplift, t))
    for k in (0.1, 0.2, 0.3):
        expected = sklift.uplift_at_k(y, uplift, t, strategy="overall", k=k)
        assert metrics.uplift_at_k(y, uplift, t, k) == pytest.approx(expected)


def test_uplift_at_k_rejects_a_top_group_with_one_arm():
    with pytest.raises(ValueError, match="only one treatment arm"):
        metrics.uplift_at_k([1, 0, 1, 0], [4, 3, 2, 1], [1, 1, 0, 0], 0.5)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns="uplift"), "missing columns"),
        (lambda f: f.assign(uplift=[np.nan] + [0.0] * 9), "null values"),
        (lambda f: f.assign(client_id=["same"] * 10), "more than once"),
        (lambda f: f.assign(treatment_flg=[2] + [0] * 9), "treatment_flg must contain only 0 and 1"),
        (lambda f: f.assign(target=[0.5] + [0] * 9), "target must contain only 0 and 1"),
        (lambda f: f.assign(uplift=[np.inf] + [0.0] * 9), "finite"),
        (lambda f: f.assign(treatment_flg=1), "both treated and control"),
    ],
)
def test_validation_rejects_bad_tables(change, message):
    with pytest.raises(ValueError, match=message):
        validate_predictions(change(TOY.copy()))


def test_validation_keeps_only_contract_columns_sorted_by_client():
    frame = TOY.assign(extra=1).iloc[::-1]
    out = validate_predictions(frame)
    assert tuple(out.columns) == PREDICTION_COLUMNS
    assert out["client_id"].is_monotonic_increasing


def test_by_fold_has_one_row_per_fold():
    frame = _rct()
    by_fold = evaluate_by_fold(frame)
    assert by_fold["fold"].tolist() == [0, 1, 2, 3, 4]
    assert by_fold["n_clients"].sum() == len(frame)


def test_bootstrap_intervals_cover_the_estimate_and_are_reproducible():
    frame = _rct(n=2000)
    first = bootstrap_intervals(frame, n_resamples=100, seed=1)
    second = bootstrap_intervals(frame, n_resamples=100, seed=1)
    pd.testing.assert_frame_equal(first, second)
    assert set(first["metric"]) == set(evaluate(frame))
    assert (first["low"] <= first["estimate"]).all() and (first["estimate"] <= first["high"]).all()


def test_paired_bootstrap_of_a_model_against_itself_is_zero():
    frame = _rct(n=2000)
    result = paired_bootstrap(frame, frame.copy(), n_resamples=50)
    assert np.allclose(result[["difference", "low", "high"]].to_numpy(), 0.0)
    assert "ate" not in set(result["metric"])


def test_paired_bootstrap_detects_a_better_model():
    frame = _rct(n=4000)
    noise = frame.assign(uplift=np.random.default_rng(9).normal(size=len(frame)))
    result = paired_bootstrap(frame, noise, n_resamples=200).set_index("metric")
    assert result.loc["qini", "low"] > 0
    assert result.loc["qini_auc", "low"] > 0


def test_paired_bootstrap_requires_the_same_clients_and_labels():
    with pytest.raises(ValueError, match="same clients"):
        paired_bootstrap(TOY, TOY.iloc[1:], n_resamples=10)
    flipped = TOY.assign(target=1 - TOY["target"])
    with pytest.raises(ValueError, match="disagree on target"):
        paired_bootstrap(TOY, flipped, n_resamples=10)


def test_save_run_writes_predictions_metrics_and_config(tmp_path):
    frame = _rct(n=1000)
    run_dir = save_run(frame, "m0_causalpfn", "run1", {"max_context_length": 50_000},
                       results_root=tmp_path, n_resamples=20)
    assert run_dir == tmp_path / "m0_causalpfn" / "run1"
    saved = pd.read_parquet(run_dir / "predictions.parquet")
    pd.testing.assert_frame_equal(saved, validate_predictions(frame))
    assert set(pd.read_csv(run_dir / "metrics.csv")["metric"]) == set(evaluate(frame))
    assert len(pd.read_csv(run_dir / "metrics_by_fold.csv")) == 5
    assert '"max_context_length": 50000' in (run_dir / "config.json").read_text()
    with pytest.raises(FileExistsError):
        save_run(frame, "m0_causalpfn", "run1", {}, results_root=tmp_path, n_resamples=20)


def test_command_line_scores_one_file_and_compares_two(tmp_path, capsys):
    frame = _rct(n=1000)
    a, b = tmp_path / "a.parquet", tmp_path / "b.csv"
    frame.to_parquet(a)
    frame.assign(uplift=-frame["uplift"]).to_csv(b, index=False)
    assert main([str(a), "--resamples", "10"]) == 0
    assert "buyers_per_1000_sms_at_30" in capsys.readouterr().out
    assert main([str(a), str(b), "--resamples", "10"]) == 0
    assert "difference" in capsys.readouterr().out
