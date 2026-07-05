"""Config loading helpers.

Everything the pipeline can tune lives in a YAML file (config.yaml by
default). We deliberately keep this as a plain nested dict rather than a
dataclass/schema so that config.yaml remains the single source of truth and
modules can be added without touching a parallel schema definition.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_SENTINEL = object()


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load and return the YAML config as a plain dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. Copy config.yaml and fill in your "
            "Reddit API credentials, or pass --config <path>."
        )
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    return config or {}


def get(config: dict[str, Any], dotted_key: str, default: Any = _SENTINEL) -> Any:
    """Fetch a nested config value using a dotted path, e.g. 'signals.weights.momentum'.

    Raises KeyError if the key is missing and no default was supplied, so
    misconfigurations fail loudly instead of silently falling back.
    """
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is _SENTINEL:
                raise KeyError(f"Missing required config key: {dotted_key}")
            return default
        node = node[part]
    return node


def ensure_dirs(config: dict[str, Any]) -> None:
    """Create any directories referenced by path-like config values."""
    candidate_paths = [
        get(config, "cache.db_path", None),
        get(config, "tickers.symbol_cache_path", None),
        get(config, "output.csv_path", None),
        get(config, "output.backtest_csv_path", None),
        get(config, "output.log_path", None),
    ]
    for p in candidate_paths:
        if p:
            Path(p).parent.mkdir(parents=True, exist_ok=True)


def deep_copy_config(config: dict[str, Any]) -> dict[str, Any]:
    """Defensive copy, useful when a subcommand needs to override a value."""
    return copy.deepcopy(config)
