from __future__ import annotations

from copy import deepcopy
from typing import Any


AGENT_THOUGHT_SCHEMA_VERSION = "agent_thought_v1"
_TEXT_LIMIT = 1000


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if len(text) > _TEXT_LIMIT:
        return text[:_TEXT_LIMIT] + f"...[truncated {len(text) - _TEXT_LIMIT} chars]"
    return text


def _refs(values: Any) -> list[Any]:
    if not isinstance(values, list):
        return []
    return [deepcopy(value) for value in values[:8] if value is not None]


def _confidence(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.5
    return max(0.0, min(1.0, float(value)))


def build_agent_thought(
    *,
    role: str,
    stage: str,
    observation: Any = "",
    hypothesis: Any = "",
    decision_reason: Any = "",
    risk: Any = "",
    recommended_next: Any = "",
    confidence: Any = 0.5,
    input_refs: list[Any] | None = None,
    evidence_refs: list[Any] | None = None,
    created_by: str = "heuristic",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact reasoning summary for traces, not raw chain-of-thought."""

    thought = {
        "schema_version": AGENT_THOUGHT_SCHEMA_VERSION,
        "role": _text(role).lower() or "unknown",
        "stage": _text(stage) or "unknown",
        "observation": _text(observation),
        "hypothesis": _text(hypothesis),
        "decision_reason": _text(decision_reason),
        "risk": _text(risk),
        "recommended_next": _text(recommended_next),
        "confidence": _confidence(confidence),
        "input_refs": _refs(input_refs),
        "evidence_refs": _refs(evidence_refs),
        "created_by": _text(created_by) or "heuristic",
    }
    if isinstance(metadata, dict) and metadata:
        thought["metadata"] = deepcopy(metadata)
    return thought


def coerce_agent_thought(
    *,
    raw: dict[str, Any] | None,
    role: str,
    stage: str,
    created_by: str,
    input_refs: list[Any] | None = None,
    evidence_refs: list[Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Normalize an agent-authored thought summary without inventing content."""

    body = raw if isinstance(raw, dict) else {}
    fields = {
        "observation": body.get("observation") or body.get("summary") or "",
        "hypothesis": body.get("hypothesis") or body.get("claim") or body.get("interpretation") or "",
        "decision_reason": body.get("decision_reason") or body.get("reason") or body.get("why") or "",
        "risk": body.get("risk") or body.get("uncertainty") or "",
        "recommended_next": body.get("recommended_next") or body.get("next_action") or body.get("do_next") or "",
    }
    if not any(_text(value) for value in fields.values()):
        return None
    return build_agent_thought(
        role=role,
        stage=stage,
        observation=fields["observation"],
        hypothesis=fields["hypothesis"],
        decision_reason=fields["decision_reason"],
        risk=fields["risk"],
        recommended_next=fields["recommended_next"],
        confidence=body.get("confidence_value") or body.get("confidence") or 0.5,
        input_refs=input_refs,
        evidence_refs=evidence_refs,
        created_by=created_by,
        metadata=metadata,
    )
