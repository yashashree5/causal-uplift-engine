"""End-to-end and unit tests for the X5 silver + gold builders (TEA-30).

Synthetic bronze Parquet is written to a temp data root, then the silver and gold
scripts run against it the same way the Airflow DAG calls them. No real X5 data is
needed.
"""

from __future__ import annotations

import pandas as pd
import pytest

from features.aggregates import FEATURE_NAMES, build_client_features_frame
from features.labels import assign_folds
from features.sequences import build_sequences_frame
from features.silver import main as silver_main
from features.summaries import build_summaries_frame, summarize_client

CUTOFF = pd.Timestamp("2019-03-19 00:00:00")


# --------------------------------------------------------------------------- fixtures


def _write_bronze(data_root, purchases, clients, uplift_train):
    """Write synthetic bronze Parquet in the layout features/* expect."""
    bronze = data_root / "bronze"
    (bronze / "purchases" / "ym=2019-03").mkdir(parents=True)
    (bronze / "clients").mkdir(parents=True)
    (bronze / "uplift_train").mkdir(parents=True)
    purchases.to_parquet(bronze / "purchases" / "ym=2019-03" / "data.parquet", index=False)
    clients.to_parquet(bronze / "clients" / "data.parquet", index=False)
    uplift_train.to_parquet(bronze / "uplift_train" / "data.parquet", index=False)


def _purchases_frame():
    # client c1: one transaction (t1) with two product rows; client c2: one transaction.
    base_ts = pd.Timestamp("2019-03-10 12:00:00")
    rows = [
        # c1 / t1, product row 1
        dict(client_id="c1", transaction_id="t1", transaction_datetime=base_ts,
             regular_points_received=5.0, express_points_received=0.0,
             regular_points_spent=-2.0, express_points_spent=0.0,
             purchase_sum=100.0, store_id="s1", product_id="p1",
             product_quantity=1.0, trn_sum_from_iss=60.0, trn_sum_from_red=0.0),
        # c1 / t1, product row 2 (purchase_sum and points repeat, EDA #6)
        dict(client_id="c1", transaction_id="t1", transaction_datetime=base_ts,
             regular_points_received=5.0, express_points_received=0.0,
             regular_points_spent=-2.0, express_points_spent=0.0,
             purchase_sum=100.0, store_id="s1", product_id="p2",
             product_quantity=2.0, trn_sum_from_iss=40.0, trn_sum_from_red=0.0),
        # c2 / t2
        dict(client_id="c2", transaction_id="t2",
             transaction_datetime=pd.Timestamp("2019-03-12 09:30:00"),
             regular_points_received=0.0, express_points_received=1.0,
             regular_points_spent=0.0, express_points_spent=0.0,
             purchase_sum=50.0, store_id="s2", product_id="p3",
             product_quantity=0.0, trn_sum_from_iss=50.0, trn_sum_from_red=0.0),
    ]
    return pd.DataFrame(rows)


def _clients_frame():
    return pd.DataFrame(
        {
            "client_id": ["c1", "c2", "c3"],  # c3 has no purchases
            "age": [40, 150, 30],  # 150 is invalid (EDA #4)
            "gender": ["F", "U", "M"],
        }
    )


def _uplift_train_frame():
    # 40 clients, balanced treatment and target, so stratified folds stay ~50/50.
    rows = []
    cid = 0
    for t in (0, 1):
        for y in (0, 1):
            for _ in range(10):
                rows.append({"client_id": f"u{cid}", "treatment_flg": t, "target": y})
                cid += 1
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- silver (CLI, DuckDB)


def test_silver_collapses_product_rows_and_cleans(tmp_path):
    data_root = tmp_path / "x5"
    data_root.mkdir()
    _write_bronze(data_root, _purchases_frame(), _clients_frame(), _uplift_train_frame())

    rc = silver_main(["--data-root", str(data_root)])
    assert rc == 0

    silver = pd.read_parquet(data_root / "silver" / "transactions" / "data.parquet")
    # Two transactions total (t1 collapsed from 2 product rows, t2).
    assert len(silver) == 2

    t1 = silver.set_index("transaction_id").loc["t1"]
    # purchase_sum taken once (not summed to 200), EDA #6.
    assert t1["purchase_sum"] == 100.0
    # n_items = number of product rows; product_quantity summed.
    assert t1["n_items"] == 2
    assert t1["product_quantity"] == 3.0
    # points spent stored as magnitude (EDA #10): -2.0 -> 2.0.
    assert t1["regular_points_received"] == 5.0
    assert t1["regular_points_spent"] == 2.0


# --------------------------------------------------------------------------- gold features frame


def test_build_client_features_covers_all_clients_including_no_purchase():
    silver = pd.DataFrame(
        {
            "client_id": ["c1", "c1", "c2"],
            "transaction_id": ["t1", "t1b", "t2"],
            "tx_ts": [
                CUTOFF - pd.Timedelta(days=5),
                CUTOFF - pd.Timedelta(days=2),
                CUTOFF - pd.Timedelta(days=1),
            ],
            "purchase_sum": [100.0, 50.0, 25.0],
            "store_id": ["s1", "s1", "s2"],
            "n_items": [2, 1, 1],
            "product_quantity": [3.0, 1.0, 0.0],
            "trn_sum_from_iss": [100.0, 50.0, 25.0],
            "regular_points_received": [5.0, 0.0, 0.0],
            "express_points_received": [0.0, 0.0, 1.0],
            "regular_points_spent": [2.0, 0.0, 0.0],
            "express_points_spent": [0.0, 0.0, 0.0],
        }
    )
    clients = _clients_frame()

    frame = build_client_features_frame(silver, clients, cutoff=CUTOFF, feature_version="v1")

    assert len(frame) == 3  # every client in `clients`, incl. c3 with no purchases
    assert list(frame.columns) == ["client_id", *FEATURE_NAMES, "feature_version"]
    assert (frame["feature_version"] == "v1").all()

    c1 = frame.set_index("client_id").loc["c1"]
    assert c1["n_transactions"] == 2.0
    assert c1["total_spend"] == 150.0
    assert c1["has_purchases"] == 1
    assert c1["gender_F"] == 1

    c2 = frame.set_index("client_id").loc["c2"]
    assert c2["age_invalid"] == 1  # age 150 out of range

    c3 = frame.set_index("client_id").loc["c3"]
    assert c3["has_purchases"] == 0
    assert c3["n_transactions"] == 0.0
    assert c3["gender_M"] == 1


# --------------------------------------------------------------------------- sequences


def test_sequences_tail_oldest_to_newest_and_cutoff():
    rows = []
    for i in range(300):  # more than MAX_EVENTS
        rows.append(
            dict(
                client_id="c1",
                transaction_id=f"t{i}",
                tx_ts=CUTOFF - pd.Timedelta(days=300 - i),
                purchase_sum=float(i),
                store_id="s1",
                n_items=1,
                product_quantity=1.0,
                trn_sum_from_iss=float(i),
                regular_points_received=0.0,
                express_points_received=0.0,
                regular_points_spent=0.0,
                express_points_spent=0.0,
            )
        )
    # One event after the cutoff that must be excluded.
    rows.append(
        dict(client_id="c1", transaction_id="future", tx_ts=CUTOFF + pd.Timedelta(days=1),
             purchase_sum=999.0, store_id="s1", n_items=1, product_quantity=1.0,
             trn_sum_from_iss=999.0, regular_points_received=0.0, express_points_received=0.0,
             regular_points_spent=0.0, express_points_spent=0.0)
    )
    silver = pd.DataFrame(rows)

    frame = build_sequences_frame(silver, cutoff=CUTOFF)
    assert len(frame) == 1
    events = frame.iloc[0]["events"]
    assert len(events) == 256  # capped
    # oldest -> newest
    ts = [e["ts"] for e in events]
    assert ts == sorted(ts)
    # the post-cutoff event is excluded
    assert all(e["amount"] != 999.0 for e in events)


# --------------------------------------------------------------------------- summaries


def test_summarize_no_purchase_client():
    row = dict.fromkeys(FEATURE_NAMES, 0.0)
    row.update({"has_purchases": 0, "gender_F": 1, "age": float("nan"), "age_invalid": 1})
    text = summarize_client(row)
    assert "no recorded purchases" in text
    assert len(text.split()) <= 120


def test_summarize_active_client_under_word_limit():
    row = dict.fromkeys(FEATURE_NAMES, 0.0)
    row.update(
        {
            "has_purchases": 1,
            "n_transactions": 12.0,
            "total_spend": 1500.0,
            "mean_tx_spend": 125.0,
            "n_active_days": 10.0,
            "days_since_last_tx": 3.0,
            "n_unique_stores": 2.0,
            "top_store_share": 0.75,
            "spend_30d": 400.0,
            "spend_90d": 500.0,
            "any_points_spent": 1,
            "age": 45.0,
            "age_invalid": 0,
            "gender_M": 1,
        }
    )
    text = summarize_client(row)
    assert "12 purchases" in text
    assert len(text.split()) <= 120


def test_build_summaries_frame():
    cf = pd.DataFrame(
        [
            {**dict.fromkeys(FEATURE_NAMES, 0.0), "client_id": "c1", "has_purchases": 0, "gender_U": 1},
            {**dict.fromkeys(FEATURE_NAMES, 0.0), "client_id": "c2", "has_purchases": 1,
             "n_transactions": 3.0, "total_spend": 90.0, "mean_tx_spend": 30.0,
             "n_active_days": 3.0, "n_unique_stores": 1.0, "gender_F": 1},
        ]
    )
    out = build_summaries_frame(cf)
    assert list(out.columns) == ["client_id", "summary"]
    assert len(out) == 2
    assert out["summary"].str.len().gt(0).all()


# --------------------------------------------------------------------------- labels / folds


def test_assign_folds_deterministic_and_balanced():
    labels = _uplift_train_frame()
    a = assign_folds(labels, n_folds=5, seed=82718)
    b = assign_folds(labels, n_folds=5, seed=82718)
    pd.testing.assert_frame_equal(a, b)  # deterministic

    assert set(a["fold"].unique()) == {0, 1, 2, 3, 4}
    # Every client assigned exactly once.
    assert len(a) == len(labels)
    # Treatment share per fold near 0.5 given the balanced synthetic data.
    shares = a.groupby("fold")["treatment_flg"].mean()
    assert ((shares >= 0.45) & (shares <= 0.55)).all()


def test_assign_folds_different_seed_changes_assignment():
    labels = _uplift_train_frame()
    a = assign_folds(labels, seed=82718)
    c = assign_folds(labels, seed=1)
    assert not a["fold"].equals(c["fold"])


# --------------------------------------------------------------------------- full chain smoke


def test_full_batch_chain_via_scripts(tmp_path):
    """silver -> gold features -> sequences -> summaries -> labels -> quality."""
    from features.aggregates import _main as features_main
    from features.labels import _main as labels_main
    from features.sequences import _main as sequences_main
    from features.summaries import _main as summaries_main
    from quality.run_checks import _main as quality_main

    data_root = tmp_path / "x5"
    data_root.mkdir()
    # Give the labeled clients purchases too, so quality's "labeled client present" passes.
    clients = pd.concat(
        [_clients_frame(), pd.DataFrame({"client_id": [f"u{i}" for i in range(40)],
                                         "age": [30] * 40, "gender": ["F"] * 40})],
        ignore_index=True,
    )
    purchases = _purchases_frame()
    extra = []
    for i in range(40):
        extra.append(dict(client_id=f"u{i}", transaction_id=f"ut{i}",
                          transaction_datetime=pd.Timestamp("2019-03-11 10:00:00"),
                          regular_points_received=1.0, express_points_received=0.0,
                          regular_points_spent=0.0, express_points_spent=0.0,
                          purchase_sum=20.0, store_id="s1", product_id="p1",
                          product_quantity=1.0, trn_sum_from_iss=20.0, trn_sum_from_red=0.0))
    purchases = pd.concat([purchases, pd.DataFrame(extra)], ignore_index=True)
    _write_bronze(data_root, purchases, clients, _uplift_train_frame())

    assert silver_main(["--data-root", str(data_root)]) == 0
    assert features_main(["--data-root", str(data_root), "--version", "v1"]) == 0
    assert sequences_main(["--data-root", str(data_root), "--version", "v1"]) == 0
    assert summaries_main(["--data-root", str(data_root), "--version", "v1"]) == 0
    assert labels_main(["--data-root", str(data_root)]) == 0
    # cutoff is unset in config -> leakage check skips, pipeline still passes.
    assert quality_main(["--data-root", str(data_root), "--version", "v1"]) == 0

    # Gold outputs exist.
    assert (data_root / "gold" / "client_features" / "version=v1" / "data.parquet").is_file()
    assert (data_root / "gold" / "client_sequences" / "version=v1" / "data.parquet").is_file()
    assert (data_root / "gold" / "client_summaries" / "version=v1" / "data.parquet").is_file()
    assert (data_root / "gold" / "labels" / "data.parquet").is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
