# databricks-ml-lab

Laboratorio de MLOps en modalidad batch para predicción de churn sobre Azure Databricks.

## Gobernanza de ramas

El código entra solo por Pull Request. `main`, `dev` y `release` no reciben commits directos de desarrollo.

| Rama | Entorno | Workspace | Catálogo | Alias del modelo |
| --- | --- | --- | --- | --- |
| `feature/*` | desarrollo | — | — | — |
| `dev` | PT | workspace PT | `mlops_pt` | `@Challenger` |
| `release` | QA | workspace QA | `mlops_qa` | `@Challenger` |
| `main` | PROD | workspace PROD | `mlops_prod` | `@Champion` |

Promoción esperada: `feature/*` → `dev` → `release` → `main`.

Cada entorno es un workspace de Azure Databricks distinto. El esquema Unity Catalog dentro de cada catálogo es `churn`.
