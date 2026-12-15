"""Score new feature rows in batch and append audit columns."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlops_batch.data_prep import MODEL_FEATURE_COLUMNS, get_spark, table_exists

logger = logging.getLogger(__name__)

PREDICTION_COLUMNS = [
    "customer_id",
    "prediction",
    "churn_probability",
    "prediction_timestamp",
    "environment",
    "model_alias",
]


def assemble_predictions(
    customer_ids,
    predictions,
    probabilities,
    environment: str,
    model_alias: str,
    timestamp: datetime | None = None,
) -> pd.DataFrame:
    """Build the batch scoring frame with class, probability, and audit columns."""
    ids = pd.Series(customer_ids, dtype="string").reset_index(drop=True)
    predicted = pd.Series(np.asarray(predictions).astype(int)).reset_index(drop=True)
    scores = pd.Series(np.asarray(probabilities, dtype=float)).reset_index(drop=True)
    if not (len(ids) == len(predicted) == len(scores)):
        raise ValueError("customer_ids, predictions, and probabilities must have the same length.")
    scored_at = timestamp or datetime.now(timezone.utc)
    frame = pd.DataFrame(
        {
            "customer_id": ids,
            "prediction": predicted,
            "churn_probability": scores,
            "prediction_timestamp": scored_at,
            "environment": environment,
            "model_alias": model_alias,
        }
    )
    return frame.loc[:, PREDICTION_COLUMNS]


def _load_features(cfg: dict[str, Any]) -> pd.DataFrame:
    spark = get_spark()
    table = cfg["tables"]["features_customers"]
    if spark is None or not table_exists(spark, table):
        raise RuntimeError(
            f"Feature table {table} is not available. Run the training job before batch inference."
        )
    return spark.table(table).toPandas()


def _write_predictions(spark, frame: pd.DataFrame, table: str, mode: str) -> None:
    (
        spark.createDataFrame(frame)
        .write.format("delta")
        .mode(mode)
        .option("mergeSchema", "true")
        .saveAsTable(table)
    )


def run_batch_inference(cfg: dict[str, Any], features: pd.DataFrame | None = None) -> pd.DataFrame:
    source = features if features is not None else _load_features(cfg)
    missing = [column for column in MODEL_FEATURE_COLUMNS if column not in source.columns]
    if missing or "customer_id" not in source.columns:
        raise ValueError(f"Feature frame is missing columns: {missing or ['customer_id']}")

    model_uri = f"models:/{cfg['model_name']}@{cfg['model_alias']}"
    logger.info("Loading model %s", model_uri)
    model = mlflow.sklearn.load_model(model_uri)
    model_input = source.loc[:, MODEL_FEATURE_COLUMNS]
    probabilities = model.predict_proba(model_input)[:, 1]
    predictions = model.predict(model_input)
    scored = assemble_predictions(
        source["customer_id"],
        predictions,
        probabilities,
        cfg["environment"],
        cfg["model_alias"],
    )

    spark = get_spark()
    if spark is not None:
        mode = str(cfg.get("predictions_write_mode", "append"))
        _write_predictions(spark, scored, cfg["tables"]["batch_predictions"], mode)
        logger.info("Wrote %s predictions to %s (%s).", len(scored), cfg["tables"]["batch_predictions"], mode)
    return scored


def main(argv: list[str] | None = None) -> None:
    from mlops_batch.config_loader import load_config

    logging.basicConfig(level=logging.INFO)
    cfg = load_config(argv=argv)
    scored = run_batch_inference(cfg)
    print(
        f"Scored {len(scored)} rows for {cfg['environment']} "
        f"with @{cfg['model_alias']} -> {cfg['tables']['batch_predictions']}"
    )


if __name__ == "__main__":
    main()
