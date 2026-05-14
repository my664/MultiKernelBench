from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime import AgentRuntimeError
from kernel_agent.agent_runtime import get_last_runtime_metadata
from kernel_agent.agent_thought import coerce_agent_thought
from kernel_agent.resource_search_session import (
    call_resource_agent,
    coerce_handoff,
    resource_action_schema,
    resource_reading_report_schema,
    run_resource_search_session,
)
from kernel_agent.schemas import ToolResult
from kernel_agent.tools import query_experience


MEMORY_READING_SESSION_SCHEMA_VERSION = "memory_reading_session_v1"
MEMORY_ACTION_DECISION_SCHEMA_VERSION = "memory_action_decision_v1"
MEMORY_READING_REPORT_SCHEMA_VERSION = "memory_reading_report_v1"


def _tool_result(ok: bool, stage: str, payload: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _memory_action_schema() -> dict[str, Any]:
    return resource_action_schema(tool_names=["query_experience"], report_schema=resource_reading_report_schema())


def _compact_experience_payload(payload: dict[str, Any], *, limit: int = 3) -> dict[str, Any]:
    compact = {
        "task_family": payload.get("task_family"),
        "error_type": payload.get("error_type"),
        "limit": payload.get("limit"),
    }
    for key in (
        "optimization_lessons",
        "failure_analyses",
        "optimizations",
        "performance_records",
        "raw_attempts",
        "lessons",
    ):
        values = payload.get(key)
        if isinstance(values, list):
            compact[key] = deepcopy(values[:limit])
    return compact


def _call_memory_agent(prompt_payload: dict[str, Any], schema: dict[str, Any], *, role: str, cwd: Path | None = None) -> dict[str, Any]:
    return call_resource_agent(prompt_payload, schema, role=role, cwd=cwd)


def _memory_tool_contract() -> dict[str, Any]:
    return {
        "query_experience": {
            "tool": "query_experience",
            "required_query_fields": ["task_family"],
            "optional_executable_query_fields": ["error_type", "limit"],
            "semantic_query_fields_for_agent_reasoning": [
                "task_name",
                "operator_id",
                "outcome",
                "bottleneck_type",
                "candidate_id",
                "baseline_candidate_id",
                "record_kinds",
                "metric_context",
            ],
        }
    }


def _memory_role_context(
    *,
    critic_feedback: dict[str, Any] | None,
    population_summary: dict[str, Any] | None,
    selection_summary: dict[str, Any] | None,
    agent_decision: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "critic_feedback": deepcopy(_as_dict(critic_feedback)),
        "population_summary": deepcopy(_as_dict(population_summary)),
        "selection_summary": deepcopy(_as_dict(selection_summary)),
        "agent_decision": deepcopy(_as_dict(agent_decision)),
    }


def _memory_action_aliases() -> dict[str, str]:
    return {
        "search_experience": "search_resource",
        "skip_experience": "skip_search",
        "finish_memory_read": "finish_search",
    }


def _with_memory_question(value: dict[str, Any]) -> dict[str, Any]:
    value = deepcopy(_as_dict(value))
    question = str(value.get("memory_question") or value.get("resource_question") or "")
    value["memory_question"] = question
    if "resource_question" not in value:
        value["resource_question"] = question
    return value


def _memory_report_from_resource(report: dict[str, Any]) -> dict[str, Any]:
    memory_report = _with_memory_question(report)
    memory_report["schema_version"] = MEMORY_READING_REPORT_SCHEMA_VERSION
    memory_report["handoff"] = coerce_handoff(_as_dict(memory_report.get("handoff")))
    return memory_report


def _memory_action_from_resource(action: dict[str, Any]) -> dict[str, Any]:
    memory_action = _with_memory_question(action)
    memory_action["schema_version"] = MEMORY_ACTION_DECISION_SCHEMA_VERSION
    return memory_action


def _execute_memory_action(action: dict[str, Any], *, task_family: str, query_backend) -> dict[str, Any]:
    query = action["query"]
    query_result = query_backend(
        query.get("task_family") or task_family,
        error_type=query.get("error_type"),
        limit=query.get("limit"),
        task_name=query.get("task_name"),
        operator_id=query.get("operator_id"),
        outcome=query.get("outcome"),
        record_kinds=query.get("record_kinds"),
        bottleneck_type=query.get("bottleneck_type"),
        candidate_id=query.get("candidate_id"),
        baseline_candidate_id=query.get("baseline_candidate_id"),
        metric_context=query.get("metric_context"),
    )
    observation_payload = deepcopy(query_result.payload) if getattr(query_result, "ok", False) else {}
    return {
        "tool": "query_experience",
        "ok": bool(getattr(query_result, "ok", False)),
        "error": getattr(query_result, "error", None),
        "query_intent": action.get("query_intent"),
        "query_text": action.get("query_text"),
        "target_record_kinds": list(action.get("target_record_kinds") or []),
        "expected_signal": action.get("expected_signal"),
        "how_result_will_be_used": action.get("how_result_will_be_used"),
        "follow_up_if_insufficient": action.get("follow_up_if_insufficient"),
        "query": deepcopy(query),
        "payload": _compact_experience_payload(observation_payload),
        "raw_payload": observation_payload,
    }


def agent_thought_from_memory_reading_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize memory-reader agent output into trace form without adding new reasoning."""

    payload = _as_dict(payload)
    action = _as_dict(payload.get("action_decision"))
    report = _as_dict(payload.get("memory_reading_report"))
    handoff = _as_dict(payload.get("handoff") or report.get("handoff"))
    next_action_hint = _as_dict(report.get("next_action_hint"))
    raw = {
        "observation": action.get("current_observation") or action.get("resource_question") or action.get("memory_question"),
        "hypothesis": report.get("recommended_direction") or action.get("expected_signal"),
        "decision_reason": action.get("reason") or action.get("how_result_will_be_used"),
        "risk": "; ".join(
            [
                *[str(item) for item in _as_list(report.get("avoid_repeating")) if str(item).strip()],
                *[str(item) for item in _as_list(report.get("open_questions")) if str(item).strip()],
                str(action.get("follow_up_if_insufficient") or "").strip(),
            ]
        ).strip("; "),
        "recommended_next": handoff.get("next_stage") or next_action_hint.get("action"),
    }
    return coerce_agent_thought(
        raw=raw,
        role="memory_reader",
        stage=str(payload.get("stage") or "before_planner"),
        created_by="memory_reader_agent",
        input_refs=["critic_feedback", "population_summary", "selection_summary"],
        evidence_refs=["experience_store", "query_experience", "memory_reading_report"],
        metadata={
            "schema_version": MEMORY_READING_SESSION_SCHEMA_VERSION,
            "action": action.get("action"),
            "status": payload.get("status"),
        },
    )


def run_memory_reading_session(
    *,
    task_name: str,
    task_family: str,
    language: str = "cuda",
    stage: str = "before_planner",
    critic_feedback: dict[str, Any] | None = None,
    population_summary: dict[str, Any] | None = None,
    selection_summary: dict[str, Any] | None = None,
    agent_decision: dict[str, Any] | None = None,
    previous_memory_state: dict[str, Any] | None = None,
    memory_agent_backend=_call_memory_agent,
    query_backend=query_experience,
    max_steps: int = 3,
    cwd: Path | None = None,
) -> ToolResult:
    try:
        role_context = _memory_role_context(
            critic_feedback=critic_feedback,
            population_summary=population_summary,
            selection_summary=selection_summary,
            agent_decision=agent_decision,
        )
        default_query = {
            "task_family": task_family,
            "error_type": _as_dict(critic_feedback).get("error_type"),
            "limit": 3,
        }
        resource_result = run_resource_search_session(
            resource_kind="experience",
            task_name=task_name,
            task_family=task_family,
            language=language,
            stage=stage,
            role_context=role_context,
            previous_resource_state=previous_memory_state,
            tool_contract=_memory_tool_contract(),
            execute_search_action=lambda action: _execute_memory_action(
                action,
                task_family=task_family,
                query_backend=query_backend,
            ),
            action_backend=memory_agent_backend,
            action_schema=_memory_action_schema(),
            role_name="memory_reader_action",
            default_tool_name="query_experience",
            default_query=default_query,
            action_aliases=_memory_action_aliases(),
            max_steps=max_steps,
            cwd=cwd,
        )
        if not resource_result.ok:
            return _tool_result(False, "memory_reading_session", deepcopy(resource_result.payload), error=resource_result.error)
        resource_payload = deepcopy(resource_result.payload)
        memory_actions = [_memory_action_from_resource(action) for action in _as_list(resource_payload.get("resource_actions"))]
        action_decision = (
            _memory_action_from_resource(_as_dict(resource_payload.get("action_decision")))
            if isinstance(resource_payload.get("action_decision"), dict)
            else {}
        )
        final_report = _memory_report_from_resource(_as_dict(resource_payload.get("resource_reading_report")))
        retrieved_experience = deepcopy(_as_dict(resource_payload.get("retrieved_resources")))
        observations = deepcopy(_as_list(resource_payload.get("tool_observations")))
        payload = {
            "schema_version": MEMORY_READING_SESSION_SCHEMA_VERSION,
            "resource_session_schema_version": resource_payload.get("schema_version"),
            "status": resource_payload.get("status") or "completed",
            "stage": stage,
            "action_decision": action_decision,
            "memory_actions": memory_actions,
            "resource_actions": deepcopy(resource_payload.get("resource_actions") or []),
            "tool_observations": observations,
            "retrieved_experience": retrieved_experience,
            "memory_reading_report": final_report,
            "handoff": deepcopy(final_report.get("handoff") or {}),
            "agent_runtime": get_last_runtime_metadata(),
        }
        agent_thought = agent_thought_from_memory_reading_payload(payload)
        if isinstance(agent_thought, dict):
            payload["agent_thought"] = agent_thought
        return _tool_result(
            True,
            "memory_reading_session",
            payload,
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "memory_reading_session",
            {
                "schema_version": MEMORY_READING_SESSION_SCHEMA_VERSION,
                "status": "agent_failed",
                "agent_runtime": dict(exc.metadata or get_last_runtime_metadata()),
            },
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "memory_reading_session", error=str(exc))
