from __future__ import annotations

from copy import deepcopy
from typing import Any


AGENT_OPERATOR_PROPOSAL_SCHEMA_VERSION = "agent_operator_proposal_v1"
NORMALIZED_OPERATOR_ACTION_SCHEMA_VERSION = "normalized_operator_action_v1"


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if str(item).strip()]


def _text(value: Any) -> str:
    return str(value or "").strip()


def _contains_any(text: str, tokens: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in tokens)


def _canonical_tags(proposal: dict[str, Any]) -> list[str]:
    text = " ".join(
        _text(proposal.get(key))
        for key in (
            "agent_action_name",
            "action_rationale",
            "operator_hypothesis",
            "new_operator_description",
            "expected_hardware_effect",
        )
    )
    tags: list[str] = []
    if _contains_any(text, ("compose", "combine", "fuse", "hybrid", "merge")):
        tags.append("composition")
    if _contains_any(text, ("create", "new", "invent", "novel", "from scratch")):
        tags.append("creation")
    if _contains_any(text, ("modify", "mutate", "change", "changing", "split", "specialize", "tune", "adjust", "sweep", "try")):
        tags.append("mutation")
    if _contains_any(text, ("retire", "abandon", "prune", "avoid", "discard")):
        tags.append("retirement")
    if _contains_any(text, ("rebenchmark", "measure", "evidence", "inspect", "read", "profile")):
        tags.append("measurement_request")
    if not tags:
        tags.append("agent_defined")
    return tags


def _ledger_effect(tags: list[str]) -> str:
    if "retirement" in tags:
        return "retire_candidate"
    if "measurement_request" in tags and len(tags) == 1:
        return "needs_evidence"
    if "creation" in tags or "composition" in tags:
        return "new_candidate"
    return "update_existing"


def _language_boundary_ok(proposal: dict[str, Any], *, language: str | None = None) -> bool:
    if str(language or "").strip().lower() != "triton":
        return True
    text = " ".join(str(value or "") for value in proposal.values())
    return not _contains_any(
        text,
        (
            "avoid triton execution",
            "torch native fallback",
            "replace triton with torch",
            "torch builtin hot path",
            "avoid custom triton",
        ),
    )


def coerce_agent_operator_proposal(
    raw: dict[str, Any] | None,
    *,
    created_operator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = _as_dict(raw)
    created_operator = _as_dict(created_operator)
    operator_id = _text(raw.get("operator_id") or created_operator.get("operator_id"))
    action_name = _text(raw.get("agent_action_name") or raw.get("action_name") or raw.get("action"))
    if not action_name:
        action_name = "create operator" if created_operator.get("operator_id") else "agent-defined operator action"
    base_refs = _string_list(raw.get("base_operator_refs") or raw.get("base_operator_ids") or raw.get("parent_operator_ids"))
    operator_params = _as_dict(raw.get("operator_params")) or _as_dict(created_operator.get("operator_params"))
    return {
        "schema_version": AGENT_OPERATOR_PROPOSAL_SCHEMA_VERSION,
        "agent_action_name": action_name,
        "action_rationale": _text(raw.get("action_rationale") or raw.get("why_this_action") or raw.get("reason") or raw.get("rationale")),
        "operator_id": operator_id,
        "base_operator_refs": base_refs,
        "operator_params": deepcopy(operator_params),
        "operator_hypothesis": _text(raw.get("operator_hypothesis") or raw.get("hypothesis")),
        "new_operator_description": _text(
            raw.get("new_operator_description")
            or raw.get("implementation_sketch")
            or created_operator.get("implementation_sketch")
        ),
        "implementation_constraints": _string_list(raw.get("implementation_constraints")),
        "expected_hardware_effect": _text(
            raw.get("expected_hardware_effect") or created_operator.get("expected_hardware_effect")
        ),
        "risk_analysis": _text(raw.get("risk_analysis") or raw.get("risk") or raw.get("risk_level") or created_operator.get("risk_level")),
        "evidence_needed": _string_list(raw.get("evidence_needed")),
        "avoid_repeating": _string_list(raw.get("avoid_repeating")),
    }


def normalize_operator_proposal(
    proposal: dict[str, Any] | None,
    *,
    language: str | None = None,
) -> dict[str, Any]:
    proposal = _as_dict(proposal)
    tags = _canonical_tags(proposal)
    return {
        "schema_version": NORMALIZED_OPERATOR_ACTION_SCHEMA_VERSION,
        "raw_agent_action_name": _text(proposal.get("agent_action_name")),
        "canonical_tags": tags,
        "valid_for_contract": True,
        "language_boundary_ok": _language_boundary_ok(proposal, language=language),
        "operator_ledger_effect": _ledger_effect(tags),
        "operator_id": _text(proposal.get("operator_id")),
        "base_operator_ids": _string_list(proposal.get("base_operator_refs")),
        "operator_params": deepcopy(_as_dict(proposal.get("operator_params"))),
        "operator_hypothesis": _text(proposal.get("operator_hypothesis")),
        "expected_hardware_effect": _text(proposal.get("expected_hardware_effect")),
        "risk": _text(proposal.get("risk_analysis") or "medium"),
        "why_this_action": _text(proposal.get("action_rationale")),
        "avoid_repeating": _string_list(proposal.get("avoid_repeating")),
        "raw_agent_proposal": deepcopy(proposal),
    }


def coerce_operator_action(
    raw: dict[str, Any] | None,
    *,
    created_operator: dict[str, Any] | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Compatibility entry point: returns the harness-normalized action, not an agent enum."""

    proposal = coerce_agent_operator_proposal(raw, created_operator=created_operator)
    return normalize_operator_proposal(proposal, language=language)


def operator_action_from_episode_decision(decision: dict[str, Any] | None, *, language: str | None = None) -> dict[str, Any]:
    decision = _as_dict(decision)
    proposal = coerce_agent_operator_proposal(
        _as_dict(decision.get("agent_operator_proposal") or decision.get("operator_action")),
        created_operator=_as_dict(decision.get("created_operator")),
    )
    return normalize_operator_proposal(proposal, language=language)
