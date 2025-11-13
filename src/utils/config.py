from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Set

import yaml


class ConfigError(RuntimeError):
    """Raised when a configuration file cannot be parsed or merged."""


def _deep_update(target: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update ``target`` with entries from ``source``."""
    for key, value in source.items():
        if (
            key in target
            and isinstance(target[key], dict)
            and isinstance(value, dict)
        ):
            _deep_update(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


def _resolve_bases(path: Path, bases: Iterable[str], visited: Set[Path]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for base in bases:
        base_path = (path.parent / base).resolve()
        if not base_path.exists():
            raise ConfigError(f"Base config '{base}' not found when loading '{path}'.")
        if base_path in visited:
            raise ConfigError(f"Circular config dependency detected for '{base_path}'.")
        visited.add(base_path)
        merged = _deep_update(merged, _load_config(base_path, visited))
    return merged


def _load_config(config_path: Path, visited: Set[Path]) -> Dict[str, Any]:
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed parsing YAML: {config_path}") from exc

    bases = data.pop("base_configs", [])
    if bases:
        base_dict = _resolve_bases(config_path, bases, visited)
        data = _deep_update(base_dict, data)
    return data


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """
    Load a configuration file, processing ``base_configs`` recursively.

    Args:
        config_path: YAML file to load.
    Returns:
        A dictionary with merged configuration values.
    """
    path = Path(config_path).resolve()
    if not path.exists():
        raise ConfigError(f"Configuration not found: {config_path}")
    visited: Set[Path] = {path}
    return _load_config(path, visited)
