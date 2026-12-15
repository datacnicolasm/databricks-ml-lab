"""Validate synthetic data preparation and feature columns."""

from mlops_batch.data_prep import FEATURE_COLUMNS, build_training_frame, engineer_features


def test_feature_columns_and_row_count():
    _raw, features = build_training_frame(200, 42)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == 200
    assert features["customer_id"].is_unique


def test_no_nulls_and_total_charges():
    raw, features = build_training_frame(120, 7)
    assert int(features.isna().sum().sum()) == 0
    expected = (raw["monthly_charges"] * raw["tenure_months"]).round(2)
    assert features["total_charges"].tolist() == expected.tolist()


def test_ticket_rate_and_contract_indicator():
    _raw, features = build_training_frame(80, 3)
    expected_rate = features["num_support_tickets"] / features["tenure_months"]
    assert features["ticket_rate"].tolist() == expected_rate.tolist()
    month_to_month = features["contract_type"] == "month-to-month"
    assert features.loc[month_to_month, "contract_month_to_month"].eq(1).all()
    assert features.loc[~month_to_month, "contract_month_to_month"].eq(0).all()


def test_generation_is_reproducible():
    left_raw, left_features = build_training_frame(50, 42)
    right_raw, right_features = build_training_frame(50, 42)
    assert left_raw.equals(right_raw)
    assert left_features.equals(right_features)


def test_engineer_features_rejects_missing_columns():
    raw, _features = build_training_frame(10, 1)
    broken = raw.drop(columns=["tenure_months"])
    try:
        engineer_features(broken)
    except ValueError as exc:
        assert "tenure_months" in str(exc)
    else:
        raise AssertionError("engineer_features should reject a frame without tenure_months")
