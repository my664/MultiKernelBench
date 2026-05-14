from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime import AgentRuntimeError, get_last_runtime_metadata, run_agent_schema
from kernel_agent.evidence_packet import build_agent_context_view
from kernel_agent.schemas import ToolResult


GENERATOR_THOUGHT_ACTION_SCHEMA_VERSION = "generator_thought_action_v1"
GENERATOR_THOUGHT_AGENT_RESULT_SCHEMA_VERSION = "generator_thought_agent_result_v1"
_CONFIDENCE = {"low", "medium", "high"}
_TEXT_LIMIT = 1200
_LIST_LIMIT = 6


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


def _positive_int(value: Any, default: int = 1) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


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


def _generator_thought_action_schema() -> dict[str, Any]:
    thought_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "observation": {"type": "string"},
            "contract_understanding": {"type": "string"},
            "operator_understanding": {"type": "string"},
            "evidence_used": {"type": "array", "items": {"type": "string"}},
            "implementation_hypothesis": {"type": "string"},
            "uncertainty": {"type": "string"},
            "decision_reason": {"type": "string"},
            "confidence": {"type": "string", "enum": sorted(_CONFIDENCE)},
        },
        "required": [
            "observation",
            "contract_understanding",
            "operator_understanding",
            "evidence_used",
            "implementation_hypothesis",
            "uncertainty",
            "decision_reason",
            "confidence",
        ],
    }
    action_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "parent_candidate_id": {"type": "string"},
            "safe_baseline_candidate_id": {"type": "string"},
            "implementation_intent": {"type": "string"},
            "code_change_plan": {"type": "array", "items": {"type": "string"}},
            "correctness_risks": {"type": "array", "items": {"type": "string"}},
            "avoid_repeating": {"type": "array", "items": {"type": "string"}},
            "fusion_plan": {"type": "object"},
            "fusion_rationale": {"type": "string"},
            "required_checks_before_code": {"type": "array", "items": {"type": "string"}},
            "local_iteration_decision": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "hypothesis_id": {"type": "string"},
                    "attempt_index": {"type": "integer"},
                    "continuation_mode": {
                        "type": "string",
                        "enum": [
                            "first_attempt",
                            "local_patch_same_hypothesis",
                            "local_performance_revision",
                            "rebenchmark_or_minimal_revision",
                            "expand_supported_hypothesis",
                            "abandon_or_escalate",
                        ],
                    },
                    "previous_attempt_interpretation": {"type": "string"},
                    "local_change_scope": {"type": "string"},
                    "preserve_from_previous": {"type": "array", "items": {"type": "string"}},
                    "change_from_previous": {"type": "array", "items": {"type": "string"}},
                    "abandon_or_escalate_if": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "hypothesis_id",
                    "attempt_index",
                    "continuation_mode",
                    "previous_attempt_interpretation",
                    "local_change_scope",
                    "preserve_from_previous",
                    "change_from_previous",
                    "abandon_or_escalate_if",
                ],
            },
            "handoff_to_code_generator": {"type": "string"},
        },
        "required": [
            "parent_candidate_id",
            "safe_baseline_candidate_id",
            "implementation_intent",
            "code_change_plan",
            "correctness_risks",
            "avoid_repeating",
            "required_checks_before_code",
            "local_iteration_decision",
            "handoff_to_code_generator",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "generator_thought_action": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "thought": thought_schema,
                    "action": action_schema,
                },
                "required": ["thought", "action"],
            }
        },
        "required": ["generator_thought_action"],
    }


def _coerce_generator_thought_action(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    thought = _as_dict(raw.get("thought"))
    action = _as_dict(raw.get("action"))
    local_iteration = _as_dict(action.get("local_iteration_decision"))
    confidence = str(thought.get("confidence") or "low")
    if confidence not in _CONFIDENCE:
        confidence = "low"
    continuation_mode = str(local_iteration.get("continuation_mode") or "first_attempt")
    if continuation_mode not in {
        "first_attempt",
        "local_patch_same_hypothesis",
        "local_performance_revision",
        "rebenchmark_or_minimal_revision",
        "expand_supported_hypothesis",
        "abandon_or_escalate",
    }:
        continuation_mode = "first_attempt"
    return {
        "schema_version": GENERATOR_THOUGHT_ACTION_SCHEMA_VERSION,
        "thought": {
            "observation": _text(thought.get("observation")),
            "contract_understanding": _text(thought.get("contract_understanding")),
            "operator_understanding": _text(thought.get("operator_understanding")),
            "evidence_used": _string_list(thought.get("evidence_used")),
            "implementation_hypothesis": _text(thought.get("implementation_hypothesis")),
            "uncertainty": _text(thought.get("uncertainty")),
            "decision_reason": _text(thought.get("decision_reason")),
            "confidence": confidence,
        },
        "action": {
            "parent_candidate_id": _text(action.get("parent_candidate_id")),
            "safe_baseline_candidate_id": _text(action.get("safe_baseline_candidate_id")),
            "implementation_intent": _text(action.get("implementation_intent")),
            "code_change_plan": _string_list(action.get("code_change_plan")),
            "correctness_risks": _string_list(action.get("correctness_risks")),
            "avoid_repeating": _string_list(action.get("avoid_repeating")),
            "fusion_plan": _compact_value(_as_dict(action.get("fusion_plan"))),
            "fusion_rationale": _text(action.get("fusion_rationale")),
            "required_checks_before_code": _string_list(action.get("required_checks_before_code")),
            "local_iteration_decision": {
                "hypothesis_id": _text(local_iteration.get("hypothesis_id")),
                "attempt_index": _positive_int(local_iteration.get("attempt_index")),
                "continuation_mode": continuation_mode,
                "previous_attempt_interpretation": _text(local_iteration.get("previous_attempt_interpretation")),
                "local_change_scope": _text(local_iteration.get("local_change_scope")),
                "preserve_from_previous": _string_list(local_iteration.get("preserve_from_previous")),
                "change_from_previous": _string_list(local_iteration.get("change_from_previous")),
                "abandon_or_escalate_if": _string_list(local_iteration.get("abandon_or_escalate_if")),
            },
            "handoff_to_code_generator": _text(action.get("handoff_to_code_generator")),
        },
    }


def generator_thought_action_from_result(agent_result: ToolResult | dict[str, Any] | None) -> dict[str, Any]:
    payload = agent_result.payload if isinstance(agent_result, ToolResult) else _as_dict(agent_result)
    return _coerce_generator_thought_action(_as_dict(payload.get("generator_thought_action")))


def agent_thought_from_generator_thought_action(action: dict[str, Any]) -> dict[str, Any]:
    action = _coerce_generator_thought_action(action)
    thought = action["thought"]
    body = action["action"]
    confidence = {"low": 0.35, "medium": 0.65, "high": 0.85}.get(thought.get("confidence"), 0.5)
    return {
        "schema_version": "agent_thought_v1",
        "role": "generator",
        "stage": "before_generation",
        "observation": thought["observation"],
        "hypothesis": thought["implementation_hypothesis"],
        "decision_reason": thought["decision_reason"],
        "risk": "; ".join(body["correctness_risks"]),
        "recommended_next": "generate_candidate",
        "confidence": confidence,
        "input_refs": ["evidence_packet", "operator_application", "generator_directive"],
        "evidence_refs": list(thought["evidence_used"]) + ["generator_thought_action"],
        "created_by": "generator_thought_agent",
        "metadata": {
            "schema_version": GENERATOR_THOUGHT_ACTION_SCHEMA_VERSION,
            "parent_candidate_id": body["parent_candidate_id"],
            "safe_baseline_candidate_id": body["safe_baseline_candidate_id"],
            "avoid_repeating": list(body["avoid_repeating"]),
            "fusion_rationale": body["fusion_rationale"],
            "local_iteration_decision": deepcopy(body["local_iteration_decision"]),
        },
    }


def _tile_fusion_state_from_feedback(generation_feedback: dict[str, Any] | None) -> dict[str, Any]:
    feedback = _as_dict(generation_feedback)
    evidence_packet = _as_dict(feedback.get("evidence_packet"))
    state = _as_dict(evidence_packet.get("state"))
    tile_fusion_state = _as_dict(state.get("tile_fusion_state"))
    if tile_fusion_state:
        return tile_fusion_state
    return _as_dict(evidence_packet.get("tile_fusion_state"))


def _requires_agent_fusion_action(
    *,
    task_family: str | None,
    language: str,
    generation_feedback: dict[str, Any] | None,
    agent_decision: dict[str, Any] | None,
) -> bool:
    if str(task_family or "").strip().lower() != "communication":
        return False
    if str(language or "").strip().lower() != "triton":
        return False
    next_action = str(_as_dict(agent_decision).get("next_action") or "").strip().lower()
    if next_action and next_action not in {"optimize", "rewrite"}:
        return False
    tile_fusion_state = _tile_fusion_state_from_feedback(generation_feedback)
    focus_candidate = _as_dict(tile_fusion_state.get("focus_candidate"))
    return bool(_as_dict(focus_candidate.get("tile_graph")) or _as_dict(focus_candidate.get("tile_community")))


def _validate_agent_fusion_action(
    thought_action: dict[str, Any],
    *,
    task_family: str | None,
    language: str,
    generation_feedback: dict[str, Any] | None,
    agent_decision: dict[str, Any] | None,
) -> str | None:
    if not _requires_agent_fusion_action(
        task_family=task_family,
        language=language,
        generation_feedback=generation_feedback,
        agent_decision=agent_decision,
    ):
        return None
    action = _as_dict(thought_action.get("action"))
    fusion_plan = _as_dict(action.get("fusion_plan"))
    fusion_rationale = _text(action.get("fusion_rationale"))
    if not fusion_plan:
        return "generator_thought_agent must provide action.fusion_plan in tile-fusion context"
    if not fusion_rationale:
        return "generator_thought_agent must provide action.fusion_rationale in tile-fusion context"
    return None


def _prompt_context(
    *,
    task_name: str,
    task_family: str | None,
    language: str,
    strategy: str | None,
    candidate_plan: dict[str, Any] | None,
    generation_feedback: dict[str, Any] | None,
    agent_decision: dict[str, Any] | None,
) -> dict[str, Any]:
    feedback = _as_dict(generation_feedback)
    evidence_packet = _as_dict(feedback.get("evidence_packet"))
    context_view = build_agent_context_view("generator", evidence_packet=evidence_packet)
    agent_trace = _as_dict(evidence_packet.get("agent_trace"))
    return {
        "schema_version": "generator_thought_agent_input_v1",
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "strategy": strategy,
        "candidate_plan": _compact_value(_as_dict(candidate_plan)),
        "agent_decision": _compact_value(_as_dict(agent_decision)),
        "context_view": context_view,
        "must_read": {
            "target_contract": _compact_value(_as_dict(evidence_packet.get("contracts"))),
            "operator_application": _compact_value(
                _as_dict(feedback.get("operator_application")) or _as_dict(agent_trace.get("operator_application"))
            ),
            "generator_directive": _compact_value(
                _as_dict(feedback.get("generator_plan")) or _as_dict(agent_trace.get("generator_plan"))
            ),
            "optimization_hypothesis": _compact_value(
                _as_dict(feedback.get("optimization_hypothesis")) or _as_dict(agent_trace.get("optimization_hypothesis"))
            ),
            "generator_iteration_state": _compact_value(
                _as_dict(feedback.get("generator_iteration_state"))
                or _as_dict(agent_trace.get("generator_iteration_state"))
            ),
            "recent_thoughts": _compact_value(_as_list(agent_trace.get("thoughts"))[-4:]),
            "performance_observations": _compact_value(
                _as_list(agent_trace.get("performance_observations"))[-4:]
                or _as_list(feedback.get("performance_observations"))[-4:]
            ),
            "third_layer_observations": _compact_value(
                _as_list(agent_trace.get("third_layer_observations"))[-4:]
                or _as_list(feedback.get("third_layer_observations"))[-4:]
            ),
        },
        "instructions": {
            "do": [
                "think as the generator before code is written",
                "translate operator_application and generator_directive into concrete implementation intent",
                "treat generator_directive.fusion_plan as the implementation-level fusion contract when present",
                "state contract understanding and correctness risks",
                "if generator_iteration_state has previous attempts for the same hypothesis, choose a local_iteration_decision and keep the next code change local to that hypothesis unless you explicitly abandon_or_escalate",
                "when a previous same-hypothesis attempt failed correctness, produce a local_patch_same_hypothesis decision rather than a new unrelated implementation",
                "when a previous same-hypothesis attempt was correct but slower, produce a local_performance_revision decision that changes only the suspected slow part",
                "name evidence used; include third-layer observations when relevant",
                "when tile_fusion_state is present, you must author action.fusion_plan and action.fusion_rationale yourself as the implementation-level tile-fusion decision",
                "treat fusion_rationale as the why: explain why this shape, tiling, overlap choice, and communication schedule are appropriate",
                "produce a handoff that the code generator must follow",
            ],
            "do_not": [
                "write code in this response",
                "invent a different optimization family when operator_application is present",
                "restart from an unrelated hypothesis when generator_iteration_state says this is attempt_index > 1",
                "use torch fallback to escape Triton optimization unless the contract explicitly allows it",
                "claim correctness or speed before evaluation",
                "ask the harness to invent a fusion strategy for you; the harness only validates and executes",
            ],
        },
    }


def run_generator_thought_agent(
    *,
    task_name: str,
    task_family: str | None,
    language: str,
    strategy: str | None,
    candidate_plan: dict[str, Any] | None,
    generation_feedback: dict[str, Any] | None,
    agent_decision: dict[str, Any] | None = None,
    cwd: Path | None = None,
) -> ToolResult:
    prompt_payload = _prompt_context(
        task_name=task_name,
        task_family=task_family,
        language=language,
        strategy=strategy,
        candidate_plan=candidate_plan,
        generation_feedback=generation_feedback,
        agent_decision=agent_decision,
    )
    prompt = (
        "You are the generator_thought_agent inside a kernel optimization harness.\n"
        "Return JSON only following the schema. Do not write code.\n"
        "Your job is to think as the generator before code generation: understand contracts, operator intent, "
        "evidence, implementation hypothesis, uncertainty, and produce a concrete handoff to the code generator.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
    )
    try:
        raw = run_agent_schema(prompt, _generator_thought_action_schema(), cwd=cwd, role="generator_thought_agent")
        thought_action = _coerce_generator_thought_action(_as_dict(raw.get("generator_thought_action")))
        fusion_error = _validate_agent_fusion_action(
            thought_action,
            task_family=task_family,
            language=language,
            generation_feedback=generation_feedback,
            agent_decision=agent_decision,
        )
        if fusion_error:
            return _tool_result(
                False,
                "generator_thought_agent",
                {
                    "schema_version": GENERATOR_THOUGHT_AGENT_RESULT_SCHEMA_VERSION,
                    "generator_thought_action": thought_action,
                    "agent_runtime": get_last_runtime_metadata(),
                },
                error=fusion_error,
            )
        agent_thought = agent_thought_from_generator_thought_action(thought_action)
        return _tool_result(
            True,
            "generator_thought_agent",
            {
                "schema_version": GENERATOR_THOUGHT_AGENT_RESULT_SCHEMA_VERSION,
                "generator_thought_action": thought_action,
                "agent_thought": agent_thought,
                "agent_runtime": get_last_runtime_metadata(),
            },
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "generator_thought_agent",
            {"schema_version": GENERATOR_THOUGHT_AGENT_RESULT_SCHEMA_VERSION, "agent_runtime": dict(exc.metadata or {})},
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "generator_thought_agent", error=str(exc))
