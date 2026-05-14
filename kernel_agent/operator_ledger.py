from __future__ import annotations

from copy import deepcopy
from typing import Any


OPERATOR_LEDGER_SCHEMA_VERSION = "operator_ledger_v1"


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str:
    return str(value or "").strip()


def _unique_append(values: list[Any], item: Any) -> list[Any]:
    text = _text(item)
    if text and text not in {str(value) for value in values}:
        values.append(text)
    return values


def _operator_id(action: dict[str, Any], application: dict[str, Any]) -> str:
    return _text(action.get("operator_id") or application.get("operator_id"))


def _canonical_tags(action: dict[str, Any]) -> set[str]:
    return {str(item) for item in _as_list(action.get("canonical_tags")) if str(item).strip()}


def _status_from_feedback(action: dict[str, Any], feedback: dict[str, Any]) -> str:
    if action.get("operator_ledger_effect") == "retire_candidate":
        return "retired"
    if not feedback:
        return "candidate"
    if feedback.get("correctness_passed") is False:
        return "implementation_failed"
    if feedback.get("accepted") is True or feedback.get("improved") is True:
        return "supported"
    reason = _text(feedback.get("rejection_reason"))
    if reason == "missing_comparison_metric":
        return "needs_rebenchmark"
    if reason:
        return "rejected"
    return "candidate"


def _recommended_next(entry: dict[str, Any], status: str) -> str:
    if status == "supported":
        return "reuse"
    if status == "needs_rebenchmark":
        return "request_evidence"
    if status == "implementation_failed":
        return "mutate" if int(entry.get("failure_count") or 0) < 2 else "retire"
    if status == "rejected":
        return "mutate" if int(entry.get("failure_count") or 0) < 2 else "retire"
    if status == "retired":
        return "retired"
    return "reuse"


def _new_entry(operator_id: str, action: dict[str, Any], application: dict[str, Any]) -> dict[str, Any]:
    tags = _canonical_tags(action)
    source = "agent_defined"
    if "creation" in tags:
        source = "agent_created"
    elif "composition" in tags:
        source = "composed"
    elif "mutation" in tags:
        source = "agent_modified"
    return {
        "schema_version": "operator_ledger_entry_v1",
        "operator_id": operator_id,
        "source": source,
        "parent_operator_ids": list(action.get("base_operator_ids") or []),
        "canonical_tags": sorted(tags),
        "status": "candidate",
        "attempt_count": 0,
        "success_count": 0,
        "failure_count": 0,
        "candidate_ids": [],
        "parent_candidate_ids": [],
        "best_candidate_id": None,
        "latest_outcome": {},
        "failure_reasons": [],
        "use_when": [],
        "avoid_when": list(action.get("avoid_repeating") or []),
        "operator_params": deepcopy(application.get("operator_params") or action.get("operator_params") or {}),
        "operator_hypothesis": _text(action.get("operator_hypothesis")),
        "expected_hardware_effect": _text(action.get("expected_hardware_effect") or application.get("expected_effect")),
        "recommended_next": "reuse",
        "latest_agent_action_name": _text(action.get("raw_agent_action_name")),
        "events": [],
    }


def _summary(operators: dict[str, Any]) -> dict[str, int]:
    result = {
        "total": 0,
        "candidate": 0,
        "supported": 0,
        "rejected": 0,
        "implementation_failed": 0,
        "needs_rebenchmark": 0,
        "retired": 0,
    }
    for entry in operators.values():
        if not isinstance(entry, dict):
            continue
        result["total"] += 1
        status = _text(entry.get("status"))
        if status in result:
            result[status] += 1
    return result


def build_operator_ledger(
    *,
    previous_ledger: dict[str, Any] | None = None,
    operator_action: dict[str, Any] | None = None,
    operator_application: dict[str, Any] | None = None,
    optimization_feedback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    previous = _as_dict(previous_ledger)
    action = _as_dict(operator_action)
    application = _as_dict(operator_application)
    feedback = _as_dict(optimization_feedback)
    operators = deepcopy(_as_dict(previous.get("operators")))
    ordered_ids = [str(item) for item in _as_list(previous.get("ordered_operator_ids")) if str(item).strip()]
    operator_id = _operator_id(action, application)
    if not operator_id:
        return {
            "schema_version": OPERATOR_LEDGER_SCHEMA_VERSION,
            "active_operator_id": previous.get("active_operator_id"),
            "ordered_operator_ids": ordered_ids,
            "operators": operators,
            "summary": _summary(operators),
            "recommended_next": deepcopy(_as_dict(previous.get("recommended_next"))),
        }
    if operator_id not in operators:
        operators[operator_id] = _new_entry(operator_id, action, application)
        ordered_ids.append(operator_id)
    entry = operators[operator_id]
    if not isinstance(entry, dict):
        entry = _new_entry(operator_id, action, application)
        operators[operator_id] = entry
    entry["attempt_count"] = int(entry.get("attempt_count") or 0) + (1 if feedback else 0)
    _unique_append(entry.setdefault("candidate_ids", []), feedback.get("candidate_id"))
    _unique_append(entry.setdefault("parent_candidate_ids", []), application.get("parent_candidate_id"))
    status = _status_from_feedback(action, feedback)
    entry["status"] = status
    if status == "supported":
        entry["success_count"] = int(entry.get("success_count") or 0) + 1
        entry["best_candidate_id"] = feedback.get("candidate_id") or entry.get("best_candidate_id")
        if action.get("why_this_action"):
            _unique_append(entry.setdefault("use_when", []), action.get("why_this_action"))
    elif status in {"rejected", "implementation_failed"}:
        entry["failure_count"] = int(entry.get("failure_count") or 0) + 1
        _unique_append(entry.setdefault("failure_reasons", []), feedback.get("rejection_reason") or status)
        _unique_append(entry.setdefault("avoid_when", []), feedback.get("rejection_reason") or status)
    elif status == "needs_rebenchmark":
        _unique_append(entry.setdefault("failure_reasons", []), "missing_comparison_metric")
    entry["latest_outcome"] = {
        "candidate_id": feedback.get("candidate_id"),
        "correctness_passed": feedback.get("correctness_passed"),
        "accepted": feedback.get("accepted"),
        "improved": feedback.get("improved"),
        "rejection_reason": feedback.get("rejection_reason"),
        "candidate_metric": feedback.get("candidate_metric"),
        "baseline_metric": feedback.get("baseline_metric"),
    }
    entry["operator_params"] = deepcopy(application.get("operator_params") or action.get("operator_params") or {})
    entry["operator_hypothesis"] = _text(action.get("operator_hypothesis") or entry.get("operator_hypothesis"))
    entry["expected_hardware_effect"] = _text(
        action.get("expected_hardware_effect") or application.get("expected_effect") or entry.get("expected_hardware_effect")
    )
    entry["canonical_tags"] = sorted(_canonical_tags(action) or set(entry.get("canonical_tags") or []))
    entry["latest_agent_action_name"] = _text(action.get("raw_agent_action_name") or entry.get("latest_agent_action_name"))
    entry["recommended_next"] = _recommended_next(entry, status)
    events = [item for item in _as_list(entry.get("events")) if isinstance(item, dict)]
    events.append(
        {
            "operator_id": operator_id,
            "agent_action_name": action.get("raw_agent_action_name"),
            "canonical_tags": list(action.get("canonical_tags") or []),
            "operator_ledger_effect": action.get("operator_ledger_effect"),
            "status": status,
            "candidate_id": feedback.get("candidate_id"),
            "rejection_reason": feedback.get("rejection_reason"),
            "recommended_next": entry["recommended_next"],
        }
    )
    entry["events"] = events[-12:]
    return {
        "schema_version": OPERATOR_LEDGER_SCHEMA_VERSION,
        "active_operator_id": operator_id,
        "ordered_operator_ids": ordered_ids,
        "operators": operators,
        "summary": _summary(operators),
        "recommended_next": {
            "operator_id": operator_id,
            "action": entry["recommended_next"],
            "status": status,
            "reason": feedback.get("rejection_reason") or status,
        },
    }
