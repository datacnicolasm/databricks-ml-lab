"""Train a churn classifier and register it with the environment alias."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from mlops_batch.data_prep import (
    MODEL_FEATURE_COLUMNS,
    build_training_frame,
    get_spark,
    persist_delta_tables,
    table_exists,
)

logger = logging.getLogger(__name__)


def _on_databricks() -> bool:
    try:
        import IPython

        shell = IPython.get_ipython()
        return shell is not None and "dbutils" in getattr(shell, "user_ns", {})
    except Exception:
        return False


def configure_mlflow() -> None:
    if _on_databricks():
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")


def ensure_training_tables(cfg: dict[str, Any]) -> pd.DataFrame:
    """Read features from Delta, or build and persist them when the table is missing."""
    spark = get_spark()
    table = cfg["tables"]["features_customers"]
    if spark is not None and table_exists(spark, table):
        logger.info("Using existing feature table %s.", table)
        return spark.table(table).toPandas()

    logger.info("Feature table %s is not available. Running data prep.", table)
    raw, features = build_training_frame(int(cfg["n_samples"]), int(cfg["random_state"]))
    if spark is not None:
        persist_delta_tables(cfg, raw, features)
    return features


def _split(features: pd.DataFrame, cfg: dict[str, Any]):
    model_frame = features.loc[:, MODEL_FEATURE_COLUMNS]
    target = features["churn"].astype(int)
    stratify = target if target.nunique() > 1 else None
    return train_test_split(
        model_frame,
        target,
        test_size=float(cfg.get("test_size", 0.2)),
        random_state=int(cfg["random_state"]),
        stratify=stratify,
    )


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    features = ensure_training_tables(cfg)
    x_train, x_test, y_train, y_test = _split(features, cfg)
    model = RandomForestClassifier(
        n_estimators=int(cfg.get("n_estimators", 100)),
        max_depth=int(cfg.get("max_depth", 6)),
        random_state=int(cfg["random_state"]),
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)) if y_test.nunique() > 1 else 0.0,
    }

    configure_mlflow()
    with mlflow.start_run(run_name=f"churn-{cfg['environment']}"):
        mlflow.log_params(
            {
                "environment": cfg["environment"],
                "n_estimators": int(cfg.get("n_estimators", 100)),
                "max_depth": int(cfg.get("max_depth", 6)),
                "random_state": int(cfg["random_state"]),
                "n_rows": int(len(features)),
                "model_alias": cfg["model_alias"],
            }
        )
        mlflow.log_metrics(metrics)
        signature = infer_signature(x_train, model.predict(x_train))
        model_info = mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            input_example=x_train.head(5),
        )
        _register_alias(cfg, model_info)

    logger.info("Training metrics for %s: %s", cfg["environment"], metrics)
    return {"metrics": metrics, "model_alias": cfg["model_alias"], "rows": int(len(features))}


def _register_alias(cfg: dict[str, Any], model_info: Any) -> None:
    """Register the run artifact and point the environment alias at that version."""
    try:
        registered = mlflow.register_model(model_info.model_uri, cfg["model_name"])
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(
            cfg["model_name"],
            cfg["model_alias"],
            registered.version,
        )
        logger.info(
            "Assigned @%s to %s version %s.",
            cfg["model_alias"],
            cfg["model_name"],
            registered.version,
        )
    except Exception as exc:
        logger.warning(
            "Model registry alias was not updated for %s (%s).",
            cfg["model_name"],
            exc,
        )


def main(argv: list[str] | None = None) -> None:
    from mlops_batch.config_loader import load_config

    logging.basicConfig(level=logging.INFO)
    cfg = load_config(argv=argv)
    result = train(cfg)
    print(
        f"Trained churn model for {cfg['environment']} "
        f"alias @{result['model_alias']}: {result['metrics']}"
    )


if __name__ == "__main__":
    main()
