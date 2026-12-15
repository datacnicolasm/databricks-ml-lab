# Databricks notebook source
# MAGIC %md
# MAGIC # Orquestador batch
# MAGIC `task=train` entrena el modelo. Si `features_customers` no existe en el catálogo del entorno, `train.py` ejecuta antes la preparación de datos.
# MAGIC `task=inference` carga el alias del entorno y escribe `batch_predictions`.

# COMMAND ----------

dbutils.widgets.text("env", "pt")
dbutils.widgets.dropdown("task", "train", ["train", "inference"])

# COMMAND ----------

import sys
from pathlib import Path

notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
workspace_path = Path(notebook_path if notebook_path.startswith("/Workspace") else f"/Workspace{notebook_path}")
sys.path.insert(0, str(workspace_path.parents[1] / "src"))

# COMMAND ----------

from mlops_batch.config_loader import load_config

env = dbutils.widgets.get("env")
task = dbutils.widgets.get("task")
cfg = load_config(env=env)

if task == "train":
    from mlops_batch.train import train

    result = train(cfg)
    print(result)
elif task == "inference":
    from mlops_batch.batch_inference import run_batch_inference

    scored = run_batch_inference(cfg)
    display(scored.head(20))
else:
    raise ValueError(f"Unknown task '{task}'. Expected train or inference.")
