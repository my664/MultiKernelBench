from __future__ import annotations

from copy import deepcopy
from typing import Any


LEGACY_PROMPT_FIELDS = {"prompt_requirements", "prompt_context"}


def strip_legacy_prompt_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: strip_legacy_prompt_fields(val)
            for key, val in value.items()
            if key not in LEGACY_PROMPT_FIELDS
        }
    if isinstance(value, list):
        return [strip_legacy_prompt_fields(item) for item in value]
    return deepcopy(value)
