"""config.py — project paths & config loader (single source of truth for locations).

Everything (src modules, Snakefile rules, the notebook) resolves paths through
here so there is exactly one place that knows the repo layout.
"""
from __future__ import annotations

from pathlib import Path

import yaml

# repo root = two levels up from this file: <root>/src/income/config.py
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config (defaults to configs/default.yaml)."""
    p = Path(path) if path is not None else CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def abspath(rel: str | Path) -> Path:
    """Resolve a repo-relative path (as stored in the config) to an absolute Path."""
    rel = Path(rel)
    return rel if rel.is_absolute() else (ROOT / rel).resolve()
