from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def _deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_path(path: str | Path, root: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    candidates = []
    if root is not None:
        candidates.append((root / candidate).resolve())
    candidates.append((Path.cwd() / candidate).resolve())
    for resolved in candidates:
        if resolved.exists():
            return resolved
    return candidates[0]


def load_yaml_config(path: str | Path, root: Path | None = None) -> dict[str, Any]:
    path = _resolve_path(path, root=root)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    base_entries = data.pop("_base_", [])
    if not isinstance(base_entries, list):
        raise TypeError(f"_base_ must be a list in {path}")

    merged: dict[str, Any] = {}
    for base_entry in base_entries:
        base_cfg = load_yaml_config(base_entry, root=path.parent)
        merged = _deep_update(merged, base_cfg)

    merged = _deep_update(merged, data)
    return merged


def parse_override_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    if not overrides:
        return config

    updated = dict(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override: {override}")
        key_path, raw_value = override.split("=", 1)
        value = parse_override_value(raw_value)
        cursor = updated
        keys = key_path.split(".")
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = value
    return updated


def save_config_snapshot(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to experiment yaml.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotlist override, e.g. training.epochs=5",
    )
    return parser
