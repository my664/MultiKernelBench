from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def save_run_state(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def load_run_state(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    return json.loads(target.read_text(encoding="utf-8"))


def clone_state_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    return deepcopy(payload) if isinstance(payload, dict) else {}
