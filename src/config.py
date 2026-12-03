"""Load the base YAML and optional experiment overrides."""

from collections.abc import Mapping
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_KEYS = {"experiment_seed", "models", "segmentation"}


def repo_path(relative_path: str | Path) -> Path:
    """Resolve a repository-relative path, independent of the working directory."""
    path = Path(relative_path)
    resolved = (ROOT / path).resolve()
    if path.anchor or not resolved.is_relative_to(ROOT):
        raise ValueError(f"Expected a repository-relative path: {relative_path}")
    return resolved


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a YAML mapping in {path.name}")
    return values


def _merge(base: dict, overrides: Mapping, prefix: str = "") -> dict:
    merged = base.copy()
    for key, value in overrides.items():
        if key not in base:
            raise ValueError(f"Unknown experiment setting: {prefix}{key}")
        if isinstance(base[key], dict):
            if not isinstance(value, Mapping):
                raise ValueError(f"Expected a mapping for {prefix}{key}")
            merged[key] = _merge(base[key], value, f"{prefix}{key}.")
        else:
            merged[key] = value
    return merged


def load_config(override: str | Path | None = None) -> dict:
    """Keep the dataset, split and artifact paths fixed across experiments."""
    base = _read_yaml(repo_path("configs/base.yaml"))
    if override is None:
        return base

    overrides = _read_yaml(repo_path(override))
    if overrides.keys() - EXPERIMENT_KEYS:
        raise ValueError("Overrides may only set experiment_seed, models or segmentation")
    return _merge(base, overrides)
