"""Structured logging and experiment directory management."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


def ensure_run_directories(results_root: str | Path, run_id: str) -> dict[str, Path]:
    """Create the standardized run directory layout without overwriting existing runs."""
    run_dir = Path(results_root) / run_id
    subdirs = {
        "run_dir": run_dir,
        "raw": run_dir / "raw",
        "processed": run_dir / "processed",
        "tables": run_dir / "tables",
        "figures": run_dir / "figures",
    }
    for path in subdirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return subdirs


def configure_logger(name: str, log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a console + optional file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Serialize metadata or summary dictionaries to formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
    return out_path
