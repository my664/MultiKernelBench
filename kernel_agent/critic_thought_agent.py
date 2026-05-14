from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime import AgentRuntimeError, get_last_runtime_metadata, run_agent_schema
from kernel_agent.evidence_packet import build_agent_context_view
from kernel_agent.schemas import ToolResult


CRITIC_THOUGHT_ACTION_SCHEMA_VERSION = "critic_thought_action_v1"
CRITIC_THOUGHT_AGENT_RESULT_SCHEMA_VERSION = "critic_thought_agent_result_v1"
_CONFIDENCE = {"low", "medium", "high"}
_TEXT_LIMIT = 1200
_LIST_LIMIT = 6
_NEXT_ACTIONS = {
    "generate",
    "repair",
    "optimize",
    "rollback",
    "retry_generation",
    "request_resources",
    "pause_external_service",
    "stop",
}


def _tool_result(ok: bool, stage: str, payload: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value)[:_LIST_LIMIT] if str(item).strip()]


def _text(value: Any, limit: int = _TEXT_LIMIT) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f"...[truncated {len(text) - limit} chars]"


def _compact_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return "<truncated>"
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_compact_value(item, depth=depth + 1) for item in value[:_LIST_LIMIT]]
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if key in {"code", "candidate_code", "parent_candidate_code", "raw_log", "prompt"}:
                compact[key] = "<omitted_heavy_text>"
            else:
                compact[key] = _compact_value(item, depth=depth + 1)
        return compact
    return _text(value)


def _critic_thought_action_schema() -> dict[str, Any]:
    thought_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "observation": {"type": "string"},
            "failure_interpretation": {"type": "string"},
            "root_cause_hypothesis": {"type": "string"},
            "evidence_used": {"type": "array", "items": {"type": "string"}},
            "uncertainty": {"type": "string"},
            "decision_reason": {"type": "string"},
            "confidence": {"type": "string", "enum": sorted(_CONFIDENCE)},
        },
        "required": [
            "observation",
            "failure_interpretation",
            "root_cause_hypothesis",
            "evidence_used",
            "uncertainty",
            "decision_reason",
            "confidence",
        ],
    }
    action_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "error_type": {"type": "string"},
            "failure_stage": {"type": "string"},
            "next_action": {"type": "string"},
            "repair_focus": {"type": "string"},
            "resource_requests": {"type": "array", "items": {"type": "object"}},
            "risk_to_next_generator": {"type": "array", "items": {"type": "string"}},
            "handoff_to_planner": {"type": "string"},
        },
        "required": [
            "error_type",
            "failure_stage",
            "next_action",
            "repair_focus",
            "resource_requests",
            "risk_to_next_generator",
            "handoff_to_planner",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "critic_thought_action": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "thought": thought_schema,
                    "action": action_schema,
                },
                "required": ["thought", "action"],
            }
        },
        "required": ["critic_thought_action"],
    }


def _coerce_critic_thought_action(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    thought = _as_dict(raw.get("thought"))
    action = _as_dict(raw.get("action"))
    confidence = str(thought.get("confidence") or "low")
    if confidence not in _CONFIDENCE:
        confidence = "low"
    next_action = _text(action.get("next_action"))
    if next_action not in _NEXT_ACTIONS:
        next_action = "request_resources" if _string_list(action.get("resource_requests")) else "repair"
    return {
        "schema_version": CRITIC_THOUGHT_ACTION_SCHEMA_VERSION,
        "thought": {
            "observation": _text(thought.get("observation")),
            "failure_interpretation": _text(thought.get("failure_interpretation")),
            "root_cause_hypothesis": _text(thought.get("root_cause_hypothesis")),
            "evidence_used": _string_list(thought.get("evidence_used")),
            "uncertainty": _text(thought.get("uncertainty")),
            "decision_reason": _text(thought.get("decision_reason")),
            "confidence": confidence,
        },
        "action": {
            "error_type": _text(action.get("error_type")),
            "failure_stage": _text(action.get("failure_stage")),
            "next_action": next_action,
            "repair_focus": _text(action.get("repair_focus")),
            "resource_requests": [deepcopy(item) for item in _as_list(action.get("resource_requests"))[:_LIST_LIMIT] if isinstance(item, dict)],
            "risk_to_next_generator": _string_list(action.get("risk_to_next_generator")),
            "handoff_to_planner": _text(action.get("handoff_to_planner")),
        },
    }


def critic_thought_action_from_result(agent_result: ToolResult | dict[str, Any] | None) -> dict[str, Any]:
    payload = agent_result.payload if isinstance(agent_result, ToolResult) else _as_dict(agent_result)
    return _coerce_critic_thought_action(_as_dict(payload.get("critic_thought_action")))


def agent_thought_from_critic_thought_action(action: dict[str, Any]) -> dict[str, Any]:
    action = _coerce_critic_thought_action(action)
    thought = action["thought"]
    body = action["action"]
    confidence = {"low": 0.35, "medium": 0.65, "high": 0.85}.get(thought.get("confidence"), 0.5)
    return {
        "schema_version": "agent_thought_v1",
        "role": "critic",
        "stage": "post_evaluation",
        "observation": thought["observation"],
        "hypothesis": thought["root_cause_hypothesis"],
        "decision_reason": thought["decision_reason"],
        "risk": "; ".join(body["risk_to_next_generator"]),
        "recommended_next": body["next_action"],
        "confidence": confidence,
        "input_refs": ["candidate_snapshot", "evaluation_snapshot", "record_snapshot", "evidence_packet"],
        "evidence_refs": list(thought["evidence_used"]) + ["critic_thought_action"],
        "created_by": "critic_thought_agent",
        "metadata": {
            "schema_version": CRITIC_THOUGHT_ACTION_SCHEMA_VERSION,
            "error_type": body["error_type"],
            "failure_stage": body["failure_stage"],
            "repair_focus": body["repair_focus"],
        },
    }


def _prompt_context(
    *,
    task_name: str,
    task_family: str | None,
    language: str,
    final_status: str | None,
    candidate_id: str | None,
    critic_feedback: dict[str, Any] | None,
    evidence_packet: dict[str, Any] | None,
    candidate_snapshot: dict[str, Any] | None,
    evaluation_snapshot: dict[str, Any] | None,
    record_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    packet = _as_dict(evidence_packet)
    context_view = build_agent_context_view("critic", evidence_packet=packet)
    agent_trace = _as_dict(packet.get("agent_trace"))
    return {
        "schema_version": "critic_thought_agent_input_v1",
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "final_status": final_status,
        "candidate_id": candidate_id,
        "context_view": context_view,
        "must_read": {
            "critic_feedback": _compact_value(_as_dict(critic_feedback)),
            "candidate_snapshot": _compact_value(_as_dict(candidate_snapshot)),
            "evaluation_snapshot": _compact_value(_as_dict(evaluation_snapshot)),
            "record_snapshot": _compact_value(_as_dict(record_snapshot)),
            "basic_perception": _compact_value(_as_dict(agent_trace.get("basic_perception"))),
            "optimization_feedback": _compact_value(_as_dict(agent_trace.get("optimization_feedback"))),
            "operator_application": _compact_value(_as_dict(agent_trace.get("operator_application"))),
            "recent_thoughts": _compact_value(_as_list(agent_trace.get("thoughts"))[-4:]),
            "performance_observations": _compact_value(_as_list(agent_trace.get("performance_observations"))[-4:]),
            "third_layer_observations": _compact_value(_as_list(agent_trace.get("third_layer_observations"))[-4:]),
        },
        "instructions": {
            "do": [
                "think as the critic after candidate evaluation",
                "separate correctness failure, performance regression, harness failure, and successful improvement",
                "state the root-cause hypothesis and what evidence supports it",
                "handoff a concise action recommendation to the planner",
            ],
            "do_not": [
                "write code in this response",
                "invent benchmark results not present in evidence",
                "treat a correct-but-slower candidate as a correctness repair",
                "hide uncertainty when profiler or resource signals are missing",
            ],
        },
    }


def run_critic_thought_agent(
    *,
    task_name: str,
    task_family: str | None,
    language: str,
    final_status: str | None,
    candidate_id: str | None,
    critic_feedback: dict[str, Any] | None,
    evidence_packet: dict[str, Any] | None,
    candidate_snapshot: dict[str, Any] | None = None,
    evaluation_snapshot: dict[str, Any] | None = None,
    record_snapshot: dict[str, Any] | None = None,
    cwd: Path | None = None,
) -> ToolResult:
    prompt_payload = _prompt_context(
        task_name=task_name,
        task_family=task_family,
        language=language,
        final_status=final_status,
        candidate_id=candidate_id,
        critic_feedback=critic_feedback,
        evidence_packet=evidence_packet,
        candidate_snapshot=candidate_snapshot,
        evaluation_snapshot=evaluation_snapshot,
        record_snapshot=record_snapshot,
    )
    prompt = (
        "You are the critic_thought_agent inside a kernel optimization harness.\n"
        "Return JSON only following the schema. Do not write code.\n"
        "Your job is to think after evaluation: interpret correctness/performance/harness signals, "
        "state a root-cause hypothesis, and produce a planner handoff action.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
    )
    try:
        raw = run_agent_schema(prompt, _critic_thought_action_schema(), cwd=cwd, role="critic_thought_agent")
        thought_action = _coerce_critic_thought_action(_as_dict(raw.get("critic_thought_action")))
        agent_thought = agent_thought_from_critic_thought_action(thought_action)
        return _tool_result(
            True,
            "critic_thought_agent",
            {
                "schema_version": CRITIC_THOUGHT_AGENT_RESULT_SCHEMA_VERSION,
                "critic_thought_action": thought_action,
                "agent_thought": agent_thought,
                "agent_runtime": get_last_runtime_metadata(),
            },
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "critic_thought_agent",
            {"schema_version": CRITIC_THOUGHT_AGENT_RESULT_SCHEMA_VERSION, "agent_runtime": dict(exc.metadata or {})},
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "critic_thought_agent", error=str(exc))
