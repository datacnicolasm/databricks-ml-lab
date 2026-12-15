"""Load the YAML configuration for the active environment."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

VALID_ENVS = ("pt", "qa", "prod")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _env_from_widgets() -> str | None:
    try:
        import IPython

        shell = IPython.get_ipython()
        if shell is None:
            return None
        dbutils = shell.user_ns.get("dbutils")
        if dbutils is None:
            return None
        value = str(dbutils.widgets.get("env")).strip()
        return value or None
    except Exception:
        return None


def parse_env(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Batch churn MLOps entrypoint")
    parser.add_argument("--env", choices=VALID_ENVS, default=None)
    args, _unknown = parser.parse_known_args(argv)
    if args.env:
        return args.env
    widget_env = _env_from_widgets()
    if widget_env in VALID_ENVS:
        return widget_env
    raise SystemExit("Missing --env. Expected one of: pt, qa, prod.")


def load_config(env: str | None = None, argv: list[str] | None = None) -> dict[str, Any]:
    selected = env or parse_env(argv)
    if selected not in VALID_ENVS:
        raise SystemExit(f"Unknown environment '{selected}'. Expected one of: pt, qa, prod.")
    path = repo_root() / "config" / f"{selected}.yml"
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must be a mapping: {path}")
    loaded["environment"] = selected
    return loaded
