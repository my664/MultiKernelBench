from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any


DEFAULT_ENV_FILE = Path("~/.config/multikernelbench/kernel_agent.env")


def runtime_env_file_candidates() -> list[Path]:
    configured = os.environ.get("KERNEL_AGENT_ENV_FILE")
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(DEFAULT_ENV_FILE.expanduser())
    return candidates


def load_agent_env_file(path: str | Path) -> dict[str, str]:
    source = Path(path).expanduser()
    if not source.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in source.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key.startswith("KERNEL_AGENT_"):
            continue
        values[key] = _parse_env_value(raw_value)
    return values


def load_agent_env_files() -> dict[str, str]:
    merged: dict[str, str] = {}
    for path in runtime_env_file_candidates():
        for key, value in load_agent_env_file(path).items():
            merged.setdefault(key, value)
    return merged


def get_agent_env(name: str, default: Any = None) -> Any:
    if os.environ.get(name) not in (None, ""):
        return os.environ.get(name)
    return load_agent_env_files().get(name, default)


def _parse_env_value(raw_value: str) -> str:
    value = raw_value.strip()
    if not value:
        return ""
    try:
        parsed = shlex.split(value, comments=False, posix=True)
    except ValueError:
        parsed = []
    if len(parsed) == 1:
        return parsed[0]
    if value[:1] == value[-1:] and value.startswith(("'", '"')):
        return value[1:-1]
    return value
