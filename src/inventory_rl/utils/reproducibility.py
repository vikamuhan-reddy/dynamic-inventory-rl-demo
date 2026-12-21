"""Reproducibility helpers: global seeding, package version capture, and run IDs."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata
import platform
import random
import sys
from typing import Any

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed Python stdlib RNG, NumPy, and PyTorch (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_run_id(prefix: str = "run") -> str:
    """Create a collision-resistant UTC timestamp run identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return f"{prefix}_{stamp}"


def collect_environment_versions() -> dict[str, Any]:
    """Capture Python, platform, and key installed package versions."""
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "gymnasium",
        "stable-baselines3",
        "torch",
        "matplotlib",
        "streamlit",
        "pyyaml",
        "pytest",
    ]
    pkg_versions: dict[str, str] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not-installed"

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": pkg_versions,
    }
