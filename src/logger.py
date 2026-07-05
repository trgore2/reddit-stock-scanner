"""Centralized logging setup.

Every module logs through the standard `logging` module (`logging.getLogger(__name__)`).
This file just wires up handlers once, from config, so scores are never a
"black box" - every discard, flag, and fallback should be traceable in the
log file.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from src.config import get


def setup_logging(config: dict[str, Any]) -> None:
    log_path = get(config, "output.log_path", "output/scanner.log")
    level_name = get(config, "output.log_level", "INFO")
    level = getattr(logging, str(level_name).upper(), logging.INFO)

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    root.addHandler(console_handler)

    # Third-party libraries are noisy at INFO/DEBUG; keep them at WARNING
    # unless the user explicitly asked for DEBUG on everything.
    if level > logging.DEBUG:
        for noisy in ("prawcore", "praw", "urllib3", "yfinance", "peewee"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
