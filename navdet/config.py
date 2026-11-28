"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read a YAML configuration file (``configs/default.yaml`` by default)."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(path: str | Path) -> Path:
    """Resolve a path from the configuration relative to the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate
