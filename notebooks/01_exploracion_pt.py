# Databricks notebook source
# MAGIC %md
# MAGIC # Exploración PT — churn batch
# MAGIC Genera el dataset sintético del entorno elegido (por defecto `pt`) y muestra el esquema de features.
# MAGIC Si el notebook corre dentro de Databricks, también escribe las tablas Delta del catálogo de ese entorno.

# COMMAND ----------

dbutils.widgets.text("env", "pt")

# COMMAND ----------

import sys
from pathlib import Path

notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
workspace_path = Path(notebook_path if notebook_path.startswith("/Workspace") else f"/Workspace{notebook_path}")
sys.path.insert(0, str(workspace_path.parents[1] / "src"))

# COMMAND ----------

from mlops_batch.config_loader import load_config
from mlops_batch.data_prep import prepare

env = dbutils.widgets.get("env")
cfg = load_config(env=env)
features = prepare(cfg)

print(f"environment={cfg['environment']} rows={len(features)} table={cfg['tables']['features_customers']}")
display(features.head(20))

# COMMAND ----------

features.describe(include="all")
