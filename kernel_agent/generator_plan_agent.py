from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime import AgentRuntimeError, get_last_runtime_metadata, run_agent_schema
from kernel_agent.agent_thought import coerce_agent_thought
from kernel_agent.schemas import ToolResult


GENERATOR_PLAN_SCHEMA_VERSION = "generator_plan_v1"
GENERATOR_PLAN_AGENT_RESULT_SCHEMA_VERSION = "generator_plan_agent_result_v1"

_CONFIDENCE = {"low", "medium", "high"}


def _tool_result(ok: bool, stage: str, payload: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if str(item).strip()]


def _generator_plan_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "generator_plan": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "parent_candidate_id": {"type": "string"},
                    "safe_baseline_candidate_id": {"type": "string"},
                    "operator_id": {"type": "string"},
                    "implementation_intent": {"type": "string"},
                    "contract_requirements": {"type": "array", "items": {"type": "string"}},
                    "evidence_used": {"type": "array", "items": {"type": "string"}},
                    "code_change_plan": {"type": "array", "items": {"type": "string"}},
                    "performance_hypothesis": {"type": "string"},
                    "correctness_risks": {"type": "array", "items": {"type": "string"}},
                    "avoid_repeating": {"type": "array", "items": {"type": "string"}},
                    "fusion_plan": {"type": "object"},
                    "fusion_rationale": {"type": "string"},
                    "expected_effect": {"type": "string"},
                    "handoff_to_generator": {"type": "string"},
                    "confidence": {"type": "string", "enum": sorted(_CONFIDENCE)},
                },
                "required": [
                    "parent_candidate_id",
                    "safe_baseline_candidate_id",
                    "operator_id",
                    "implementation_intent",
                    "contract_requirements",
                    "evidence_used",
                    "code_change_plan",
                    "performance_hypothesis",
                    "correctness_risks",
                    "avoid_repeating",
                    "expected_effect",
                    "handoff_to_generator",
                    "confidence",
                ],
            }
        },
        "required": ["generator_plan"],
    }


def _coerce_generator_plan(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    confidence = str(raw.get("confidence") or "low")
    if confidence not in _CONFIDENCE:
        confidence = "low"
    return {
        "schema_version": GENERATOR_PLAN_SCHEMA_VERSION,
        "parent_candidate_id": str(raw.get("parent_candidate_id") or ""),
        "safe_baseline_candidate_id": str(raw.get("safe_baseline_candidate_id") or ""),
        "operator_id": str(raw.get("operator_id") or ""),
        "implementation_intent": str(raw.get("implementation_intent") or ""),
        "contract_requirements": _string_list(raw.get("contract_requirements")),
        "evidence_used": _string_list(raw.get("evidence_used")),
        "code_change_plan": _string_list(raw.get("code_change_plan")),
        "performance_hypothesis": str(raw.get("performance_hypothesis") or ""),
        "correctness_risks": _string_list(raw.get("correctness_risks")),
        "avoid_repeating": _string_list(raw.get("avoid_repeating")),
        "fusion_plan": deepcopy(_as_dict(raw.get("fusion_plan"))),
        "fusion_rationale": str(raw.get("fusion_rationale") or ""),
        "expected_effect": str(raw.get("expected_effect") or ""),
        "handoff_to_generator": str(raw.get("handoff_to_generator") or ""),
        "confidence": confidence,
    }


def generator_plan_from_result(agent_result: ToolResult | dict[str, Any] | None) -> dict[str, Any]:
    payload = agent_result.payload if isinstance(agent_result, ToolResult) else _as_dict(agent_result)
    return _coerce_generator_plan(_as_dict(payload.get("generator_plan")))


def agent_thought_from_generator_plan(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    plan = _as_dict(plan)
    raw = {
        "observation": plan.get("implementation_intent"),
        "hypothesis": plan.get("performance_hypothesis"),
        "decision_reason": plan.get("expected_effect"),
        "risk": "; ".join(_string_list(plan.get("correctness_risks"))),
        "recommended_next": plan.get("handoff_to_generator"),
        "confidence": {"low": 0.35, "medium": 0.65, "high": 0.85}.get(str(plan.get("confidence") or ""), 0.5),
    }
    return coerce_agent_thought(
        raw=raw,
        role="generator_plan",
        stage="before_generation",
        created_by="generator_plan_agent",
        input_refs=["evidence_packet", "operator_application", "optimization_hypothesis"],
        evidence_refs=["generator_plan", *list(plan.get("evidence_used") or [])],
        metadata={
            "schema_version": GENERATOR_PLAN_SCHEMA_VERSION,
            "operator_id": plan.get("operator_id"),
            "parent_candidate_id": plan.get("parent_candidate_id"),
            "safe_baseline_candidate_id": plan.get("safe_baseline_candidate_id"),
        },
    )


def run_generator_plan_agent(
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
    feedback = _as_dict(generation_feedback)
    evidence_packet = _as_dict(feedback.get("evidence_packet"))
    agent_trace = _as_dict(evidence_packet.get("agent_trace"))
    operator_application = _as_dict(feedback.get("operator_application")) or _as_dict(agent_trace.get("operator_application"))
    prompt_payload = {
        "schema_version": "generator_plan_input_v1",
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "strategy": strategy,
        "candidate_plan": deepcopy(_as_dict(candidate_plan)),
        "agent_decision": deepcopy(_as_dict(agent_decision)),
        "must_preserve": {
            "contracts": deepcopy(_as_dict(evidence_packet.get("contracts"))),
            "required_interface": _as_dict(evidence_packet.get("task")).get("required_interface"),
            "operator_application": deepcopy(operator_application),
        },
        "optimization_hypothesis": deepcopy(
            _as_dict(feedback.get("optimization_hypothesis"))
            or _as_dict(agent_trace.get("optimization_hypothesis"))
        ),
        "evidence_summaries": {
            "knowledge": deepcopy(_as_dict(evidence_packet.get("knowledge"))),
            "experience": deepcopy(_as_dict(evidence_packet.get("experience"))),
            "state": deepcopy(_as_dict(evidence_packet.get("state"))),
            "evaluation": deepcopy(_as_dict(evidence_packet.get("evaluation"))),
            "agent_trace": deepcopy(agent_trace),
        },
        "instructions": {
            "do": [
                "plan exactly how the generator should implement this candidate",
                "name the parent and safe baseline when known",
                "translate the variation operator into concrete code-change steps",
                "center the plan on optimization_hypothesis.selected_hypothesis when present",
                "list contract requirements and correctness risks",
                "when tile_fusion_state or optimization_plan already implies a fusion strategy, carry forward a concrete fusion_plan",
                "when carrying or authoring a tile-fusion plan, also provide fusion_rationale that explains the tile, buffer, and overlap choice",
                "name evidence used and failures to avoid",
            ],
            "do_not": [
                "write code",
                "change benchmark or evaluator facts",
                "claim correctness or speed before evaluator runs",
                "block generation; this is planning guidance only",
            ],
        },
    }
    prompt = (
        "You are the generator_plan_agent inside a kernel optimization harness.\n"
        "Return JSON only following the schema. Do not write code.\n"
        "Your job is to turn the planner decision, resource handoffs, contracts, and operator_application "
        "into a compact implementation plan for the code generator. The evaluator will judge correctness and performance later.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
    )
    try:
        raw = run_agent_schema(prompt, _generator_plan_schema(), cwd=cwd, role="generator_plan_agent")
        plan = _coerce_generator_plan(_as_dict(raw.get("generator_plan")))
        agent_thought = agent_thought_from_generator_plan(plan)
        payload = {
            "schema_version": GENERATOR_PLAN_AGENT_RESULT_SCHEMA_VERSION,
            "generator_plan": plan,
            "agent_runtime": get_last_runtime_metadata(),
        }
        if isinstance(agent_thought, dict):
            payload["agent_thought"] = agent_thought
        return _tool_result(
            True,
            "generator_plan_agent",
            payload,
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "generator_plan_agent",
            {"schema_version": GENERATOR_PLAN_AGENT_RESULT_SCHEMA_VERSION, "agent_runtime": dict(exc.metadata or {})},
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "generator_plan_agent", error=str(exc))
