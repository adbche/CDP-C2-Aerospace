"""Local LLM configuration loading.

Priority: explicit argument > environment > configs/llm.local.json.
The local file is ignored by Git; commit only configs/llm.example.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "llm.local.json"


def load_section(section: str, path: str | Path | None = None) -> dict:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    if not config_path.exists():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"LLM_CONFIG_INVALID:{config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"LLM_CONFIG_NOT_OBJECT:{config_path}")
    value = data.get(section, {})
    if not isinstance(value, dict):
        raise ValueError(f"LLM_CONFIG_SECTION_NOT_OBJECT:{section}")
    return value


def resolve(section: str, key: str, explicit: str | None = None,
            env_name: str | None = None, default: str = "",
            path: str | Path | None = None) -> str:
    if explicit:
        return explicit
    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    value = load_section(section, path).get(key)
    if value is None:
        return default
    return str(value)
