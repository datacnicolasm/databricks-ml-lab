"""Validate the batch prediction schema and audit columns."""

from datetime import datetime, timezone

import pytest

from mlops_batch.batch_inference import PREDICTION_COLUMNS, assemble_predictions


def test_prediction_schema_and_audit_columns():
    scored_at = datetime(2026, 12, 15, 18, 0, tzinfo=timezone.utc)
    scored = assemble_predictions(
        customer_ids=["C000001", "C000002"],
        predictions=[1, 0],
        probabilities=[0.82, 0.11],
        environment="qa",
        model_alias="Challenger",
        timestamp=scored_at,
    )
    assert list(scored.columns) == PREDICTION_COLUMNS
    assert scored["prediction"].isin([0, 1]).all()
    assert scored["churn_probability"].between(0, 1).all()
    assert (scored["environment"] == "qa").all()
    assert (scored["model_alias"] == "Challenger").all()
    assert (scored["prediction_timestamp"] == scored_at).all()


def test_prediction_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        assemble_predictions(
            customer_ids=["C000001"],
            predictions=[1, 0],
            probabilities=[0.4],
            environment="prod",
            model_alias="Champion",
        )
