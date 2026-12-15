# databricks-ml-lab

Proyecto de predicción de abandono de clientes (churn) en modalidad batch para Azure Databricks. El código vive en este repositorio, se empaqueta como wheel y se despliega con Databricks Asset Bundles. Los datos de entrenamiento se generan dentro del job, así que un workspace limpio no necesita archivos externos.

## Ramas y entornos

El desarrollo entra solo por Pull Request. La promoción manual es `feature/*` → `dev` → `release` → `main`.

| Rama | Entorno | Workspace | Catálogo | Alias |
| --- | --- | --- | --- | --- |
| `feature/*` | desarrollo local | — | — | — |
| `dev` | PT | workspace PT | `mlops_pt.churn` | `@Challenger` |
| `release` | QA | workspace QA | `mlops_qa.churn` | `@Challenger` |
| `main` | PROD | workspace PROD | `mlops_prod.churn` | `@Champion` |

Cada target de [`databricks.yml`](databricks.yml) apunta a un workspace distinto:

- `pt`: `https://adb-PLACEHOLDER-pt.azuredatabricks.net`
- `qa`: `https://adb-PLACEHOLDER-qa.azuredatabricks.net`
- `prod`: `https://adb-PLACEHOLDER-prod.azuredatabricks.net`

Sustituye esos hosts por la URL real de cada workspace antes de desplegar. Las tablas de cada catálogo son `raw_customers`, `features_customers` y `batch_predictions`.

## Qué hace el pipeline de datos

1. `data_prep` genera clientes sintéticos y calcula `total_charges`, `ticket_rate` y el indicador de contrato mes a mes.
2. `train` comprueba si `features_customers` ya existe. Si no existe, ejecuta la preparación y escribe las tablas Delta. Después entrena un `RandomForestClassifier`, registra métricas (`accuracy`, `f1_score`, `roc_auc`) y la firma en MLflow, y asigna el alias del entorno.
3. `batch_inference` carga `models:/<modelo>@<alias>`, calcula la clase y la probabilidad de churn, añade `prediction_timestamp`, `environment` y `model_alias`, y escribe `batch_predictions` (`overwrite` en PT y QA, `append` en PROD).

En Databricks el tracking de MLflow usa `databricks` y el registry `databricks-uc`.

## Ejecución local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python -m build
```

Los módulos aceptan `--env pt|qa|prod`. Sin una sesión Spark activa no escriben Delta: devuelven DataFrames en memoria. En un notebook o job de Databricks, si no llega `--env`, leen el widget `env`.

## Databricks

Abre el repositorio como Git Folder para que `notebooks/*.py` se rendericen como notebooks (`# Databricks notebook source`).

- `notebooks/01_exploracion_pt.py`: exploración del dataset.
- `notebooks/02_orquestador_batch.py`: widgets `env` y `task` (`train` o `inference`). El job de entrenamiento llama `task=train`, que ya incluye la preparación si faltan las tablas.

Despliegue del bundle cuando el workspace exista:

```bash
databricks bundle validate -t pt
databricks bundle deploy -t pt
databricks bundle run training_job -t pt
```

Los jobs usan un cluster efímero de un solo nodo (`Standard_DS3_v2`, runtime ML `15.4.x`). El scoring diario queda en pausa (`PAUSED`).

## CI/CD

- Pull Request hacia `dev`: pytest y construcción del wheel (`.github/workflows/ci_feature_to_dev.yml`).
- Push a `release`: `databricks bundle validate -t qa` si existen `DATABRICKS_HOST_QA` y `DATABRICKS_TOKEN_QA`.
- Push a `main`: `databricks bundle validate -t prod` si existen `DATABRICKS_HOST_PROD` y `DATABRICKS_TOKEN_PROD`.

Si el secreto del entorno todavía no está configurado, el workflow lo indica y termina en verde. PT se despliega a mano contra su workspace.
