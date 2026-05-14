from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PlanDecision:
    task_name: str
    round_id: int
    strategy: str
    must_use_native_kernel: bool
    stop: bool
    notes: list[str] = field(default_factory=list)
    variation_operator_id: str | None = None
    operator_params: dict[str, Any] = field(default_factory=dict)
    operator_application: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolResult:
    ok: bool
    stage: str
    payload: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
