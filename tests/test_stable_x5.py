import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/retailhero_abcd"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("numba")  # The scoring kernels are compiled with numba, which CI does not install.
import stable_scores as ss  # noqa: E402


def naive(order, t, y, n_keep):
    rows = order[:n_keep]
    treated, control = rows[t[rows] == 1], rows[t[rows] == 0]
    return 1000 * (y[treated].mean() - y[control].mean())


def run_curve(order, weights, t, y, grid=100):
    n = int(weights.sum())
    cutoffs = np.array([round(g * n / grid) for g in range(1, grid + 1)], dtype=np.int64)
    out_yield, out_qini = np.zeros((1, 1, 2)), np.zeros((1, 1))
    ss.curve(order.astype(np.int64), weights.astype(np.uint8), t, y, cutoffs, out_yield, out_qini, 0, 0,
             np.array([9, 29], dtype=np.int64))
    return out_yield[0, 0], out_qini[0, 0], cutoffs


def test_curve_matches_direct_top_k_yields_and_qini_area():
    rng = np.random.default_rng(0)
    n = 2000
    t = rng.integers(0, 2, n).astype(np.int32)
    y = rng.integers(0, 2, n).astype(np.int32)
    order = rng.permutation(n)
    yields, qini, cutoffs = run_curve(order, np.ones(n), t, y)
    assert yields[0] == pytest.approx(naive(order, t, y, 200))
    assert yields[1] == pytest.approx(naive(order, t, y, 600))
    uplift = np.array([naive(order, t, y, k) * k / n for k in cutoffs])
    expected = np.mean(uplift - cutoffs / n * uplift[-1])
    assert qini == pytest.approx(expected)


def test_qini_is_zero_for_a_policy_with_constant_uplift_and_positive_for_a_good_ranking():
    n = 1000
    t = np.tile([1, 0], n // 2).astype(np.int32)
    # Treated customers at the front buy, so ranking them first beats random targeting.
    y = np.zeros(n, dtype=np.int32)
    y[: n // 2][t[: n // 2] == 1] = 1
    _, good, _ = run_curve(np.arange(n), np.ones(n), t, y)
    _, flat, _ = run_curve(np.arange(n), np.ones(n), t, np.ones(n, dtype=np.int32))
    assert good > 0
    assert flat == pytest.approx(0)


def test_integer_weights_equal_duplicated_customers():
    rng = np.random.default_rng(1)
    n = 500
    t = rng.integers(0, 2, n).astype(np.int32)
    y = rng.integers(0, 2, n).astype(np.int32)
    weights = rng.integers(0, 3, n)
    order = rng.permutation(n)
    expanded = np.repeat(order, weights[order])
    yields, qini, _ = run_curve(order, weights, t, y)
    everyone = np.arange(len(expanded))
    direct, direct_qini, _ = run_curve(everyone, np.ones(len(expanded)), t[expanded], y[expanded])
    np.testing.assert_allclose(yields, direct)
    assert qini == pytest.approx(direct_qini)


def test_seed_one_hot_reproduces_each_seed_and_ones_give_the_rank_sum_ensemble():
    rng = np.random.default_rng(2)
    n, seeds = 300, 4
    ids = np.array([f"{i:05x}" for i in rng.permutation(n)])
    scores = rng.normal(size=(seeds, n))
    ranks = np.stack([ss.seed_ranks(s, ids) for s in scores])[None].astype(np.int32)
    t = rng.integers(0, 2, n).astype(np.int32)
    y = rng.integers(0, 2, n).astype(np.int32)
    idrank = np.argsort(np.argsort(ids, kind="stable"), kind="stable").astype(np.int64)
    cutoffs = np.array([round(g * n / 100) for g in range(1, 101)], dtype=np.int64)
    rows = np.array([9, 29], dtype=np.int64)
    counts = np.ones((seeds + 1, n), dtype=np.uint8)
    seed_counts = np.vstack([np.eye(seeds, dtype=np.int64), np.ones((1, seeds), np.int64)])
    yields, _ = ss.ensemble_values(ranks, seed_counts, counts, idrank, t, y, cutoffs, rows)
    for s in range(seeds):
        order = np.lexsort((ids, -scores[s]))
        assert yields[s, 0, 0] == pytest.approx(naive(order, t, y, 30))
    order = np.lexsort((ids, ranks[0].sum(axis=0)))
    assert yields[seeds, 0, 1] == pytest.approx(naive(order, t, y, 90))
    weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(5)]).astype(np.uint8)
    ones = np.ones((5, seeds), dtype=np.int64)
    with pytest.raises(ValueError, match="sum to the number of customers"):
        short = np.ones((5, n - 1), dtype=np.uint8)
        ss.values_for("customer", ranks, ones, short, idrank, t, y, cutoffs, rows)
    fast = ss.values_for("customer", ranks, ones, weights, idrank, t, y, cutoffs, rows)
    slow = ss.values_for("joint", ranks, ones, weights, idrank, t, y, cutoffs, rows)
    np.testing.assert_allclose(fast, slow)
    for name in ("joint", "customer"):
        with pytest.raises(ValueError, match="6 seed draws but 5 customer draws"):
            six = np.ones((6, seeds), dtype=np.int64)
            ss.values_for(name, ranks, six, weights, idrank, t, y, cutoffs, rows)


def test_customer_draws_come_in_the_requested_number_and_keep_each_arm_size():
    t = np.random.default_rng(3).integers(0, 2, 400)
    few, more = ss.draw_counts(t, 7, 4), ss.draw_counts(t, 7, 9)
    assert few.shape == (4, 400) and more.shape == (9, 400)
    np.testing.assert_array_equal(few, more[:4])
    for arm in (0, 1):
        assert (more[:, t == arm].sum(axis=1) == (t == arm).sum()).all()
    assert len(ss.draw_counts(t[:20], 7)) == ss.REPS


def test_selection_requires_a_positive_simultaneous_lower_bound():
    rng = np.random.default_rng(3)
    policies = len(ss.HOSTS) * len(ss.CORE)
    point = np.zeros((policies, 3))
    draws = rng.normal(scale=1.0, size=(2000, policies, 3))
    strong = ss.CORE.index("C")
    point[strong, :] = 20.0
    draws[:, strong, :] += 20.0
    table = ss.selection_tables(point, draws, "joint")
    chosen = table[table.selected].set_index(["host", "measure"]).configuration
    assert (chosen.xs("PTONet") == "C").all()
    assert (chosen.xs("CHAUN") == "Original").all()


def test_cross_host_table_compares_every_other_configuration_with_causalpfn_original():
    rng = np.random.default_rng(6)
    policies = len(ss.HOSTS) * len(ss.CORE)
    point = np.zeros((policies, 3))
    draws = rng.normal(size=(1000, policies, 3))
    ref = ss.HOSTS.index("CausalPFN") * len(ss.CORE) + ss.CORE.index("Original")
    better = ss.HOSTS.index("PTONet") * len(ss.CORE) + ss.CORE.index("C")
    point[better] = 15.0
    draws[:, better] += 15.0
    table = ss.cross_host_table(point, draws, "joint")
    assert len(table) == 2 * len(ss.CORE) * 3
    assert set(table.host) == {"PTONet", "CHAUN"}
    row = table[(table.host == "PTONet") & (table.configuration == "C") & (table.measure == "qini")].iloc[0]
    assert row.gain == pytest.approx(15.0 - point[ref, 2])
    assert row.simultaneous_lower > 0
    assert (table[(table.host == "CHAUN")].simultaneous_lower < 0).all()


def test_claims_cover_llm_history_and_selected_contrasts_without_duplicates():
    import pandas as pd
    from stable_confirm import contrasts

    rows = []
    selected = {"PTONet": "C", "CHAUN": "Original", "CausalPFN": "ABC"}
    for host in ("PTONet", "CHAUN", "CausalPFN"):
        for measure in ("qini", "yield_30"):
            for config in ss.CORE:
                rows.append(dict(bootstrap="joint", host=host, measure=measure, configuration=config,
                                 selected=measure == "qini" and config == selected[host]))
    claims, chosen = contrasts(pd.DataFrame(rows))
    assert chosen == selected
    keys = [(c["host"], c["configuration"], c["reference_host"], c["reference"]) for c in claims]
    assert len(keys) == len(set(keys))
    assert ("CausalPFN", "C", "CausalPFN", "Original") in keys
    assert ("CausalPFN", "AC", "CausalPFN", "A") in keys
    assert ("CausalPFN", "ABC", "CausalPFN", "Original") in keys
    assert ("PTONet", "C", "CausalPFN", "Original") in keys
    assert ("CHAUN", "Original", "CausalPFN", "Original") in keys
    assert not any(c["claim"] == "Best augmentation chosen out of fold" and c["host"] in ("PTONet", "CHAUN")
                   for c in claims)  # PTONet's choice duplicates its LLM claim; CHAUN chose Original.


def test_one_sided_bootstrap_p_value_and_lower_bound():
    from stable_confirm import one_sided

    rng = np.random.default_rng(4)
    p, lower = one_sided(5.0, 5.0 + rng.normal(scale=1.0, size=5000))
    assert p < 0.001
    assert lower == pytest.approx(5.0 - 1.645, abs=0.1)
    p, lower = one_sided(0.5, 0.5 + rng.normal(scale=1.0, size=5000))
    assert p > 0.2
    assert lower < 0


def test_chaun_keeps_the_lowest_tune_loss_checkpoint_deterministically():
    import stable_hosts as stable

    rng = np.random.default_rng(5)

    def part(n):
        x = rng.normal(size=(n, 6)).astype(np.float32)
        t = rng.integers(0, 2, n).astype(np.int32)
        y = (rng.random(n) < 0.3 + 0.1 * t * (x[:, 0] > 0)).astype(np.int32)
        return x, t, y

    (xa, ta, ya), (xb, tb, yb), (xc, _, _) = part(600), part(300), part(200)
    data = {"train": dict(id=np.arange(600).astype(str), t=ta, y=ya),
            "validation": dict(id=np.arange(300).astype(str), t=tb, y=yb),
            "test": dict(id=np.arange(200).astype(str))}
    bank = {"train": xa, "validation": xb, "test": xc}
    original = stable.RULE["max_epochs"]
    stable.RULE["max_epochs"] = 6
    try:
        first = stable.train_host("CHAUN", 7, bank, data)
        second = stable.train_host("CHAUN", 7, bank, data)
    finally:
        stable.RULE["max_epochs"] = original
    scores, _, record = first
    assert record["best_epoch"] == int(np.argmin(record["tune_loss_trace"])) + 1
    assert record["epochs_run"] <= 6
    for part_name in ("validation", "test"):
        assert np.isfinite(scores[part_name]).all()
        np.testing.assert_array_equal(scores[part_name], second[0][part_name])


def test_chaun_whole_split_loss_differs_from_the_chunked_loss_only_by_the_balance_penalty():
    import stable_chaun_tune_loss as refit
    import stable_hosts as stable
    import torch

    rng = np.random.default_rng(11)
    n = 2 * stable.RULE["loss_chunk"] + 500
    x = torch.as_tensor(rng.normal(size=(n, 6)).astype(np.float32))
    t = torch.as_tensor(rng.integers(0, 2, n).astype(np.float32))
    y = torch.as_tensor((rng.random(n) < 0.3).astype(np.float32))
    torch.manual_seed(3)
    model = stable.make_model("CHAUN", 6)
    model.eval()
    with torch.no_grad():
        logits, prop, _ = model(x)
        ips, propensity, penalty = model.loss_terms(logits, prop, t, y)
        chunks = [slice(s, s + stable.RULE["loss_chunk"]) for s in range(0, n, stable.RULE["loss_chunk"])]
        parts = [float(model.loss_terms(logits[c], prop[c], t[c], y[c])[2]) * len(t[c]) for c in chunks]
        chunk_penalty = sum(parts) / n
    whole = refit.whole_loss(model, x, t, y)
    chunked = stable.tune_loss("CHAUN", model, x, t, y, stable.PUBLISHED_RULE)
    assert stable.tune_loss("CHAUN", model, x, t, y) == whole  # The trainer's default.
    assert whole == pytest.approx(float(ips + propensity + penalty), abs=1e-6)
    # The outcome and propensity terms are per-customer means, so chunking changes only the penalty.
    assert chunked - whole == pytest.approx(chunk_penalty - float(penalty), abs=1e-5)
    assert chunk_penalty > float(penalty)
    # Inside one chunk the two agree.
    few = slice(0, 1000)
    assert stable.tune_loss("CHAUN", model, x[few], t[few], y[few], stable.PUBLISHED_RULE) == pytest.approx(
        refit.whole_loss(model, x[few], t[few], y[few]), abs=1e-6)


def test_chaun_refit_follows_one_trajectory_for_both_checkpoint_rules():
    import stable_chaun_tune_loss as refit
    import stable_hosts as stable

    rng = np.random.default_rng(5)

    def part(n):
        x = rng.normal(size=(n, 6)).astype(np.float32)
        t = rng.integers(0, 2, n).astype(np.int32)
        y = (rng.random(n) < 0.3 + 0.1 * t * (x[:, 0] > 0)).astype(np.int32)
        return x, t, y

    (xa, ta, ya), (xb, tb, yb), (xc, _, _) = part(600), part(300), part(200)
    data = {"train": dict(id=np.arange(600).astype(str), t=ta, y=ya),
            "validation": dict(id=np.arange(300).astype(str), t=tb, y=yb),
            "test": dict(id=np.arange(200).astype(str))}
    bank = {"train": xa, "validation": xb, "test": xc}
    original = stable.RULE["max_epochs"]
    stable.RULE["max_epochs"] = 6
    try:
        rule = dict(stable.PUBLISHED_RULE, max_epochs=6)
        study_scores, _, study = stable.train_host("CHAUN", 7, bank, data, rule)
        scores, published, _, record = refit.train(7, bank, data)
    finally:
        stable.RULE["max_epochs"] = original
    # The refit retraces the study's fit: the same chunked loss trace, epoch and predictions.
    assert record["chunked_loss_trace"] == study["tune_loss_trace"]
    assert record["chunked_best_epoch"] == study["best_epoch"]
    for name in ("validation", "test"):
        np.testing.assert_array_equal(published[name], study_scores[name])
        assert np.isfinite(scores[name]).all()
    # The tune split fits in one chunk here, so the whole-split rule agrees with the study's rule.
    assert record["tune_loss_trace"] == pytest.approx(study["tune_loss_trace"], abs=1e-6)
    assert record["best_epoch"] == int(np.argmin(record["tune_loss_trace"])) + 1


def test_trainer_scores_chaun_on_the_whole_tune_split_by_default_and_keeps_the_published_rule():
    import stable_chaun_tune_loss as refit
    import stable_hosts as stable

    assert stable.RULE["chaun_tune_loss"] == stable.WHOLE_SPLIT
    assert stable.PUBLISHED_RULE == {k: v for k, v in stable.RULE.items() if k != "chaun_tune_loss"}
    assert stable.PUBLISHED_RULE["loss_chunk"] == 4096
    rng = np.random.default_rng(13)

    def part(n):
        x = rng.normal(size=(n, 6)).astype(np.float32)
        t = rng.integers(0, 2, n).astype(np.int32)
        y = (rng.random(n) < 0.3 + 0.1 * t * (x[:, 0] > 0)).astype(np.int32)
        return x, t, y

    tune_rows = 2 * stable.PUBLISHED_RULE["loss_chunk"] + 500  # More than one chunk, so the two rules differ.
    (xa, ta, ya), (xb, tb, yb), (xc, _, _) = part(600), part(tune_rows), part(200)
    data = {"train": dict(id=np.arange(600).astype(str), t=ta, y=ya),
            "validation": dict(id=np.arange(tune_rows).astype(str), t=tb, y=yb),
            "test": dict(id=np.arange(200).astype(str))}
    bank = {"train": xa, "validation": xb, "test": xc}
    original = stable.RULE["max_epochs"]
    stable.RULE["max_epochs"] = 3
    try:
        _, _, default = stable.train_host("CHAUN", 7, bank, data)
        _, _, published = stable.train_host("CHAUN", 7, bank, data, dict(stable.PUBLISHED_RULE, max_epochs=3))
        _, _, _, both = refit.train(7, bank, data)
    finally:
        stable.RULE["max_epochs"] = original
    # The default is the loss on the whole tune split; the published rule is the larger, chunked average.
    assert default["tune_loss_trace"] == both["tune_loss_trace"]
    assert published["tune_loss_trace"] == both["chunked_loss_trace"]
    assert len(default["tune_loss_trace"]) == 3
    for whole, chunked in zip(default["tune_loss_trace"], published["tune_loss_trace"], strict=True):
        assert 0 < chunked - whole < 0.01


def test_cuped_adjustment_keeps_the_sms_effect_and_removes_only_predictable_noise():
    cuped = pytest.importorskip("stable_cuped")  # Needs the model libraries, which CI does not install.
    rng = np.random.default_rng(21)
    n = 20000
    t = rng.integers(0, 2, n).astype(np.int32)
    prediction = 1 / (1 + np.exp(-(0.4 + 1.2 * rng.normal(size=n))))  # Known before the SMS.
    y = (rng.random(n) < np.clip(prediction + 0.05 * t, 0, 1)).astype(np.int32)
    adjusted, record = cuped.adjust(y, prediction, t)
    sms, none = t == 1, t == 0
    # The adjusted difference is the raw difference minus theta times the chance gap in the prediction.
    raw = y[sms].mean() - y[none].mean()
    gap = prediction[sms].mean() - prediction[none].mean()
    assert record["prediction_gap_between_arms"] == pytest.approx(gap)
    difference = adjusted[sms].mean() - adjusted[none].mean()
    assert difference == pytest.approx(raw - record["theta"] * gap, abs=1e-12)
    assert adjusted.mean() == pytest.approx(y.mean(), abs=1e-12)
    assert record["theta"] == pytest.approx(1, abs=0.1) and 0.1 < record["variance_removed"] < 0.5

    def within(values):
        return sum(((values[arm] - values[arm].mean()) ** 2).sum() for arm in (sms, none))

    assert within(adjusted) == pytest.approx((1 - record["variance_removed"]) * within(y.astype(float)))
    # A prediction unrelated to the outcome removes nothing.
    assert abs(cuped.adjust(y, rng.random(n), t)[1]["variance_removed"]) < 1e-3
    # The scoring kernel accepts the adjusted outcome and gives the direct top-k difference.
    order = rng.permutation(n)
    yields, qini, cutoffs = run_curve(order, np.ones(n), t, adjusted)
    assert yields[0] == pytest.approx(naive(order, t, adjusted, n // 10))
    uplift = np.array([naive(order, t, adjusted, k) * k / n for k in cutoffs])
    assert qini == pytest.approx(np.mean(uplift - cutoffs / n * uplift[-1]))
    # Across reruns of the randomisation the adjusted difference centres on the same effect with less spread.
    raw_draws, adjusted_draws = [], []
    for _ in range(300):
        arm = rng.integers(0, 2, n).astype(np.int32)
        outcome = (rng.random(n) < np.clip(prediction + 0.05 * arm, 0, 1)).astype(np.int32)
        again, _ = cuped.adjust(outcome, prediction, arm)
        raw_draws.append(outcome[arm == 1].mean() - outcome[arm == 0].mean())
        adjusted_draws.append(again[arm == 1].mean() - again[arm == 0].mean())
    assert np.mean(adjusted_draws) == pytest.approx(np.mean(raw_draws), abs=0.001)
    assert np.std(adjusted_draws) < 0.95 * np.std(raw_draws)


def test_published_stable_tables_match_the_notebook_claims():
    import pandas as pd

    from experiments.retailhero_abcd import stable_figures as sf

    tables = Path(__file__).resolve().parents[1] / "reports/x5-comparison"
    if not (tables / "stable-test-claims.csv").is_file():
        pytest.skip("Stable study tables are not published")
    scores = pd.read_csv(tables / "stable-oof-scores.csv")
    test = pd.read_csv(tables / "stable-test-scores.csv")
    claims = pd.read_csv(tables / "stable-test-claims.csv")
    assert (sf.oof_selection(scores).Selected == "Original").all()
    assert not claims.confirmed.any()
    assert len(sf.claims_table(claims)) == len(claims) == 16
    paired = sf.transfer_table(scores, test)
    assert len(paired) == 3 * 3 and paired[["oof_gain", "test_gain"]].notna().all().all()


def test_tabpfn_runner_stops_unless_the_checkpoint_is_the_pinned_file(tmp_path):
    import hashlib

    import stable_learners

    checkpoint = tmp_path / "checkpoint.safetensors"
    checkpoint.write_bytes(b"pinned weights")
    pinned = hashlib.sha256(b"pinned weights").hexdigest()
    assert stable_learners.verified_checkpoint(checkpoint, pinned) == pinned
    checkpoint.write_bytes(b"replacement at the same path")
    with pytest.raises(ValueError, match="not the pinned one"):
        stable_learners.verified_checkpoint(checkpoint, pinned)
    with pytest.raises(ValueError, match="missing"):
        stable_learners.verified_checkpoint(tmp_path / "absent.safetensors", pinned)
