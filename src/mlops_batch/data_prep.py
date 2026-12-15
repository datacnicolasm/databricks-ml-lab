"""Synthetic churn dataset and feature engineering."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RAW_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "contract_type",
    "payment_method",
    "num_support_tickets",
    "senior_citizen",
    "paperless",
    "churn",
]

FEATURE_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "payment_method",
    "num_support_tickets",
    "senior_citizen",
    "paperless",
    "ticket_rate",
    "contract_month_to_month",
    "churn",
]

MODEL_FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "senior_citizen",
    "paperless",
    "ticket_rate",
    "contract_month_to_month",
]


def generate_raw_customers(n_samples: int, random_state: int) -> pd.DataFrame:
    """Build a reproducible raw customer table with a learnable churn label."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive.")
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 73, size=n_samples)
    monthly = np.round(rng.uniform(20.0, 120.0, size=n_samples), 2)
    contract = rng.choice(
        ["month-to-month", "one_year", "two_year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    payment = rng.choice(
        ["electronic_check", "mailed_check", "bank_transfer", "credit_card"],
        size=n_samples,
    )
    tickets = rng.integers(0, 11, size=n_samples)
    senior = rng.integers(0, 2, size=n_samples)
    paperless = rng.integers(0, 2, size=n_samples)

    month_to_month = (contract == "month-to-month").astype(float)
    two_year = (contract == "two_year").astype(float)
    score = (
        1.5 * month_to_month
        + 0.9 * (tickets / 10.0)
        + 0.6 * ((monthly - 20.0) / 100.0)
        + 0.7 * (tenure < 12).astype(float)
        + 0.2 * senior
        - 0.8 * two_year
    )
    probability = 1.0 / (1.0 + np.exp(-(score - 1.3)))
    churn = (rng.random(n_samples) < probability).astype(int)

    frame = pd.DataFrame(
        {
            "customer_id": [f"C{index:06d}" for index in range(1, n_samples + 1)],
            "tenure_months": tenure.astype(int),
            "monthly_charges": monthly.astype(float),
            "contract_type": contract.astype(str),
            "payment_method": payment.astype(str),
            "num_support_tickets": tickets.astype(int),
            "senior_citizen": senior.astype(int),
            "paperless": paperless.astype(int),
            "churn": churn.astype(int),
        }
    )
    return frame.loc[:, RAW_COLUMNS]


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Add charges, ticket rate, and contract indicator columns."""
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Raw dataset is missing columns: {missing}")
    features = raw.loc[:, RAW_COLUMNS].copy()
    features["total_charges"] = (features["monthly_charges"] * features["tenure_months"]).round(2)
    features["ticket_rate"] = features["num_support_tickets"] / features["tenure_months"]
    features["contract_month_to_month"] = (features["contract_type"] == "month-to-month").astype(int)
    return features.loc[:, FEATURE_COLUMNS]


def build_training_frame(n_samples: int, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = generate_raw_customers(n_samples, random_state)
    return raw, engineer_features(raw)


def get_spark():
    """Return the active Spark session when the code runs on Databricks."""
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        return None
    return SparkSession.getActiveSession()


def table_exists(spark, full_name: str) -> bool:
    try:
        return bool(spark.catalog.tableExists(full_name))
    except Exception:
        logger.info("Could not check whether %s exists.", full_name)
        return False


def persist_delta_tables(cfg: dict[str, Any], raw: pd.DataFrame, features: pd.DataFrame) -> None:
    """Create the environment schema and write raw plus feature Delta tables."""
    spark = get_spark()
    if spark is None:
        logger.info("No active Spark session. Skipping Delta writes.")
        return

    catalog = cfg["catalog"]
    schema = cfg["schema"]
    try:
        spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
    except Exception as exc:
        logger.info("Catalog %s was not created (%s). Continuing with the schema.", catalog, exc)
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")

    mode = str(cfg.get("features_write_mode", "overwrite"))
    tables = cfg["tables"]
    _write_delta(spark, raw, tables["raw_customers"], mode)
    _write_delta(spark, features, tables["features_customers"], mode)


def _write_delta(spark, frame: pd.DataFrame, table: str, mode: str) -> None:
    (
        spark.createDataFrame(frame)
        .write.format("delta")
        .mode(mode)
        .option("overwriteSchema", "true")
        .saveAsTable(table)
    )


def prepare(cfg: dict[str, Any]) -> pd.DataFrame:
    raw, features = build_training_frame(int(cfg["n_samples"]), int(cfg["random_state"]))
    persist_delta_tables(cfg, raw, features)
    return features


def main(argv: list[str] | None = None) -> None:
    from mlops_batch.config_loader import load_config

    logging.basicConfig(level=logging.INFO)
    cfg = load_config(argv=argv)
    features = prepare(cfg)
    print(
        f"Prepared {len(features)} feature rows for {cfg['environment']} "
        f"-> {cfg['tables']['features_customers']}"
    )


if __name__ == "__main__":
    main()
