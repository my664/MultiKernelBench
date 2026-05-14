from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from kernel_agent.agent_runtime import AgentRuntimeError, get_last_runtime_metadata, run_agent_schema
from kernel_agent.schemas import ToolResult


RESOURCE_SEARCH_SESSION_SCHEMA_VERSION = "resource_search_session_v1"
RESOURCE_ACTION_DECISION_SCHEMA_VERSION = "resource_action_decision_v1"
RESOURCE_READING_REPORT_SCHEMA_VERSION = "resource_reading_report_v1"


ActionBackend = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
SearchExecutor = Callable[[dict[str, Any]], dict[str, Any]]


def _tool_result(ok: bool, stage: str, payload: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if str(item).strip()]


def _bounded_limit(value: Any, default: int = 3, maximum: int = 6) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = default
    return max(1, min(maximum, limit))


def resource_handoff_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "next_stage": {"type": "string"},
            "ready_for_generation": {"type": "boolean"},
            "reason": {"type": "string"},
            "required_context": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["next_stage", "ready_for_generation", "reason", "required_context"],
    }


def resource_reading_report_schema() -> dict[str, Any]:
    lesson_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "lesson_id": {"type": "string"},
            "claim": {"type": "string"},
            "why_relevant": {"type": "string"},
            "constraint_for_next_action": {"type": "string"},
        },
        "required": ["lesson_id", "claim", "why_relevant", "constraint_for_next_action"],
    }
    rejected_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "lesson_id": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["lesson_id", "reason"],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "resource_question": {"type": "string"},
            "accepted_lessons": {"type": "array", "items": lesson_schema},
            "rejected_lessons": {"type": "array", "items": rejected_schema},
            "recommended_direction": {"type": "string"},
            "avoid_repeating": {"type": "array", "items": {"type": "string"}},
            "open_questions": {"type": "array", "items": {"type": "string"}},
            "next_action_hint": {
                "type": "object",
                "additionalProperties": True,
                "properties": {
                    "action": {"type": "string"},
                    "operator_preference": {"type": "string"},
                },
            },
            "handoff": resource_handoff_schema(),
        },
        "required": [
            "resource_question",
            "accepted_lessons",
            "rejected_lessons",
            "recommended_direction",
            "avoid_repeating",
            "open_questions",
            "next_action_hint",
            "handoff",
        ],
    }


def resource_action_schema(*, tool_names: list[str], report_schema: dict[str, Any] | None = None) -> dict[str, Any]:
    tool_enum = tool_names or ["query_experience"]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["search_resource", "skip_search", "finish_search"]},
            "reason": {"type": "string"},
            "resource_question": {"type": "string"},
            "tool_name": {"type": "string", "enum": tool_enum},
            "query_intent": {"type": "string"},
            "query_text": {"type": "string"},
            "target_record_kinds": {"type": "array", "items": {"type": "string"}},
            "current_observation": {"type": "string"},
            "expected_signal": {"type": "string"},
            "how_result_will_be_used": {"type": "string"},
            "follow_up_if_insufficient": {"type": "string"},
            "query": {"type": "object", "additionalProperties": True},
            "finish_report": report_schema or resource_reading_report_schema(),
            "handoff": resource_handoff_schema(),
        },
        "required": ["action", "reason", "resource_question", "tool_name", "query"],
    }


def call_resource_agent(
    prompt_payload: dict[str, Any],
    schema: dict[str, Any],
    *,
    role: str,
    cwd: Path | None = None,
) -> dict[str, Any]:
    prompt = (
        f"You are the {role} role inside a kernel optimization agent.\n"
        "Return JSON only following the schema.\n"
        "Do not write kernel code and do not decide promotion.\n"
        "Your job is to control a resource-search action loop.\n"
        "After every observation, choose one of three generic actions:\n"
        "- search_resource: continue searching because a specific missing signal remains.\n"
        "- finish_search: stop searching and hand off a compact report to the next stage, often planner or generator.\n"
        "- skip_search: do not search because the current state is already sufficient or search is not useful.\n"
        "For search_resource, produce query_intent, query_text, target_record_kinds, current_observation, "
        "expected_signal, how_result_will_be_used, and follow_up_if_insufficient. The executable query is in query; "
        "the other fields explain the agent's reasoning and downstream use.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
    )
    return run_agent_schema(prompt, schema, cwd=cwd, role=role)


def build_resource_action_input(
    *,
    resource_kind: str,
    task_name: str,
    task_family: str,
    language: str,
    stage: str,
    role_context: dict[str, Any] | None,
    previous_resource_state: dict[str, Any] | None,
    resource_state: dict[str, Any],
    tool_contract: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "resource_action_input_v1",
        "resource_kind": resource_kind,
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "stage": stage,
        "role_context": deepcopy(_as_dict(role_context)),
        "previous_resource_state": deepcopy(_as_dict(previous_resource_state)),
        "resource_state": deepcopy(resource_state),
        "allowed_actions": ["search_resource", "skip_search", "finish_search"],
        "tool_contract": deepcopy(tool_contract),
        "post_search_policy": {
            "continue_search_when": [
                "the observation is empty",
                "the observation contradicts the current hypothesis",
                "the next stage still lacks a concrete constraint or direction",
            ],
            "finish_search_when": [
                "the observation contains enough constraints for the next stage",
                "additional search would likely add context volume without changing the action",
                "remaining questions can be carried as open_questions",
            ],
            "handoff_targets": ["planner", "generator", "critic", "reflection"],
        },
    }


def coerce_resource_action(
    raw: dict[str, Any],
    *,
    default_tool_name: str,
    default_query: dict[str, Any],
    action_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    raw = _as_dict(raw)
    aliases = action_aliases or {}
    raw_action = str(raw.get("action") or "skip_search")
    action = aliases.get(raw_action, raw_action)
    if action not in {"search_resource", "skip_search", "finish_search"}:
        action = "skip_search"
    query = deepcopy(default_query)
    query.update(_as_dict(raw.get("query")))
    query["limit"] = _bounded_limit(query.get("limit"))
    tool_name = str(raw.get("tool_name") or default_tool_name)
    return {
        "schema_version": RESOURCE_ACTION_DECISION_SCHEMA_VERSION,
        "action": action,
        "input_action": raw_action,
        "action_was_normalized": raw_action != action,
        "reason": str(raw.get("reason") or ""),
        "resource_question": str(raw.get("resource_question") or raw.get("memory_question") or ""),
        "tool_name": tool_name,
        "query_intent": str(raw.get("query_intent") or ""),
        "query_text": str(raw.get("query_text") or raw.get("resource_question") or raw.get("memory_question") or ""),
        "target_record_kinds": _string_list(raw.get("target_record_kinds")),
        "current_observation": str(raw.get("current_observation") or ""),
        "expected_signal": str(raw.get("expected_signal") or ""),
        "how_result_will_be_used": str(raw.get("how_result_will_be_used") or ""),
        "follow_up_if_insufficient": str(raw.get("follow_up_if_insufficient") or ""),
        "query": query,
        "finish_report": coerce_resource_report(_as_dict(raw.get("finish_report")), action_decision=raw),
        "handoff": coerce_handoff(_as_dict(raw.get("handoff"))),
    }


def coerce_handoff(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "next_stage": str(raw.get("next_stage") or "planner"),
        "ready_for_generation": bool(raw.get("ready_for_generation", False)),
        "reason": str(raw.get("reason") or ""),
        "required_context": [str(item) for item in _as_list(raw.get("required_context")) if str(item).strip()],
    }


def coerce_resource_report(raw: dict[str, Any], *, action_decision: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    handoff = coerce_handoff(_as_dict(raw.get("handoff")) or _as_dict(action_decision.get("handoff")))
    return {
        "schema_version": RESOURCE_READING_REPORT_SCHEMA_VERSION,
        "resource_question": str(
            raw.get("resource_question")
            or raw.get("memory_question")
            or action_decision.get("resource_question")
            or action_decision.get("memory_question")
            or ""
        ),
        "accepted_lessons": [deepcopy(item) for item in _as_list(raw.get("accepted_lessons")) if isinstance(item, dict)],
        "rejected_lessons": [deepcopy(item) for item in _as_list(raw.get("rejected_lessons")) if isinstance(item, dict)],
        "recommended_direction": str(raw.get("recommended_direction") or ""),
        "avoid_repeating": [str(item) for item in _as_list(raw.get("avoid_repeating")) if str(item).strip()],
        "open_questions": [str(item) for item in _as_list(raw.get("open_questions")) if str(item).strip()],
        "next_action_hint": deepcopy(_as_dict(raw.get("next_action_hint"))),
        "handoff": handoff,
    }


def skip_resource_report(action_decision: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": RESOURCE_READING_REPORT_SCHEMA_VERSION,
        "resource_question": action_decision.get("resource_question") or "",
        "accepted_lessons": [],
        "rejected_lessons": [],
        "recommended_direction": "",
        "avoid_repeating": [],
        "open_questions": [],
        "next_action_hint": {"action": "none", "operator_preference": ""},
        "handoff": coerce_handoff(action_decision.get("handoff")),
    }


def merge_observation_payloads(observations: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for observation in observations:
        payload = observation.get("raw_payload")
        if not isinstance(payload, dict):
            continue
        for key, value in payload.items():
            if isinstance(value, list):
                merged.setdefault(key, [])
                seen = {repr(item) for item in merged[key] if isinstance(merged[key], list)}
                for item in value:
                    marker = repr(item)
                    if marker in seen:
                        continue
                    merged[key].append(deepcopy(item))
                    seen.add(marker)
            elif key not in merged:
                merged[key] = deepcopy(value)
    return merged


def run_resource_search_session(
    *,
    resource_kind: str,
    task_name: str,
    task_family: str,
    language: str,
    stage: str,
    role_context: dict[str, Any] | None,
    tool_contract: dict[str, Any],
    execute_search_action: SearchExecutor,
    action_backend=call_resource_agent,
    action_schema: dict[str, Any] | None = None,
    role_name: str = "resource_reader_action",
    previous_resource_state: dict[str, Any] | None = None,
    default_tool_name: str = "query_experience",
    default_query: dict[str, Any] | None = None,
    action_aliases: dict[str, str] | None = None,
    max_steps: int = 3,
    cwd: Path | None = None,
) -> ToolResult:
    try:
        resource_state = {
            "schema_version": "resource_session_state_v1",
            "resource_kind": resource_kind,
            "actions": [],
            "observations": [],
            "remaining_steps": _bounded_limit(max_steps, default=3, maximum=6),
        }
        schema = action_schema or resource_action_schema(tool_names=[default_tool_name])
        final_action = None
        final_report = None
        status = "budget_exhausted"
        for _ in range(resource_state["remaining_steps"]):
            action_input = build_resource_action_input(
                resource_kind=resource_kind,
                task_name=task_name,
                task_family=task_family,
                language=language,
                stage=stage,
                role_context=role_context,
                previous_resource_state=previous_resource_state,
                resource_state=resource_state,
                tool_contract=tool_contract,
            )
            raw_action = action_backend(action_input, schema, role=role_name, cwd=cwd)
            action = coerce_resource_action(
                raw_action,
                default_tool_name=default_tool_name,
                default_query=default_query or {},
                action_aliases=action_aliases,
            )
            resource_state["actions"].append(deepcopy(action))
            final_action = action
            if action["action"] == "skip_search":
                final_report = skip_resource_report(action)
                status = "skipped"
                break
            if action["action"] == "finish_search":
                final_report = action["finish_report"]
                status = "completed"
                break
            observation = execute_search_action(action)
            resource_state["observations"].append(observation)

        if final_report is None:
            final_action = final_action or coerce_resource_action(
                {
                    "action": "finish_search",
                    "reason": "Resource search budget exhausted.",
                    "resource_question": "",
                    "tool_name": default_tool_name,
                    "query": default_query or {},
                },
                default_tool_name=default_tool_name,
                default_query=default_query or {},
                action_aliases=action_aliases,
            )
            final_report = coerce_resource_report({}, action_decision=final_action)

        observations = deepcopy(resource_state["observations"])
        retrieved_resources = merge_observation_payloads(observations)
        for observation in observations:
            observation.pop("raw_payload", None)
        return _tool_result(
            True,
            "resource_search_session",
            {
                "schema_version": RESOURCE_SEARCH_SESSION_SCHEMA_VERSION,
                "resource_kind": resource_kind,
                "status": status,
                "action_decision": deepcopy(resource_state["actions"][0]) if resource_state["actions"] else deepcopy(final_action),
                "resource_actions": deepcopy(resource_state["actions"]),
                "tool_observations": observations,
                "retrieved_resources": retrieved_resources,
                "resource_reading_report": final_report,
                "handoff": deepcopy(final_report.get("handoff") if isinstance(final_report, dict) else {}),
                "agent_runtime": get_last_runtime_metadata(),
            },
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "resource_search_session",
            {
                "schema_version": RESOURCE_SEARCH_SESSION_SCHEMA_VERSION,
                "resource_kind": resource_kind,
                "status": "agent_failed",
                "agent_runtime": dict(exc.metadata or get_last_runtime_metadata()),
            },
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "resource_search_session", error=str(exc))
