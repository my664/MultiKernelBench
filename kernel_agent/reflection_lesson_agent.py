from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime import AgentRuntimeError, get_last_runtime_metadata, run_agent_schema
from kernel_agent.agent_thought import coerce_agent_thought
from kernel_agent.schemas import ToolResult


REFLECTION_LESSON_SCHEMA_VERSION = "reflection_lesson_v1"
REFLECTION_LESSON_AGENT_RESULT_SCHEMA_VERSION = "reflection_lesson_agent_result_v1"

_SCOPES = {"task_local", "task_family", "cross_task"}
_CONFIDENCE = {"low", "medium", "high"}
_LESSON_STATUSES = {"accepted_lesson", "weak_lesson", "insufficient_evidence", "contradiction"}
_MEMORY_TYPES = {
    "success",
    "failure",
    "hypothesis_update",
    "operator_note",
    "measurement_noise",
    "rebenchmark_request",
    "skip",
}


def _tool_result(ok: bool, stage: str, payload: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if str(item).strip()]


def _reflection_lesson_schema() -> dict[str, Any]:
    agent_memory_proposal_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "should_remember": {"type": "boolean"},
            "memory_kind": {"type": "string"},
            "raw_lesson": {"type": "string"},
            "why_this_matters": {"type": "string"},
            "retrieval_hints": {"type": "array", "items": {"type": "string"}},
            "reuse_when": {"type": "array", "items": {"type": "string"}},
            "avoid_when": {"type": "array", "items": {"type": "string"}},
            "rebenchmark_when": {"type": "array", "items": {"type": "string"}},
            "hypothesis_interpretation": {"type": "string"},
        },
        "required": [
            "should_remember",
            "memory_kind",
            "raw_lesson",
            "why_this_matters",
            "retrieval_hints",
            "reuse_when",
            "avoid_when",
            "rebenchmark_when",
            "hypothesis_interpretation",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "agent_lesson": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "lesson_status": {"type": "string", "enum": sorted(_LESSON_STATUSES)},
                    "claim": {"type": "string"},
                    "why": {"type": "string"},
                    "scope": {"type": "string", "enum": sorted(_SCOPES)},
                    "confidence": {"type": "string", "enum": sorted(_CONFIDENCE)},
                    "evidence_strength": {"type": "string"},
                    "conditions": {"type": "array", "items": {"type": "string"}},
                    "avoid_when": {"type": "array", "items": {"type": "string"}},
                    "do_next": {"type": "array", "items": {"type": "string"}},
                    "related_prior_lessons": {"type": "array", "items": {"type": "string"}},
                    "contradicted_lessons": {"type": "array", "items": {"type": "string"}},
                    "should_write_to_experience": {"type": "boolean"},
                    "agent_memory_proposal": agent_memory_proposal_schema,
                },
                "required": [
                    "lesson_status",
                    "claim",
                    "why",
                    "scope",
                    "confidence",
                    "evidence_strength",
                    "conditions",
                    "avoid_when",
                    "do_next",
                    "related_prior_lessons",
                    "contradicted_lessons",
                    "should_write_to_experience",
                    "agent_memory_proposal",
                ],
            }
        },
        "required": ["agent_lesson"],
    }


def _coerce_agent_memory_proposal(raw: dict[str, Any], *, should_write_to_experience: bool) -> dict[str, Any]:
    raw = _as_dict(raw)
    should_remember = bool(raw.get("should_remember", should_write_to_experience))
    return {
        "schema_version": "agent_memory_proposal_v1",
        "should_remember": should_remember,
        "memory_kind": str(raw.get("memory_kind") or ("hypothesis_update" if should_remember else "skip")),
        "raw_lesson": str(raw.get("raw_lesson") or ""),
        "why_this_matters": str(raw.get("why_this_matters") or ""),
        "retrieval_hints": _string_list(raw.get("retrieval_hints")),
        "reuse_when": _string_list(raw.get("reuse_when")),
        "avoid_when": _string_list(raw.get("avoid_when")),
        "rebenchmark_when": _string_list(raw.get("rebenchmark_when")),
        "hypothesis_interpretation": str(raw.get("hypothesis_interpretation") or ""),
    }


def _memory_type_from_proposal(proposal: dict[str, Any], *, should_write_to_experience: bool) -> str:
    if not should_write_to_experience or proposal.get("should_remember") is False:
        return "skip"
    text = " ".join(
        str(proposal.get(key) or "").lower()
        for key in ("memory_kind", "raw_lesson", "why_this_matters", "hypothesis_interpretation")
    )
    if "noise" in text or "unstable" in text or "inconclusive" in text:
        return "measurement_noise"
    if "rebenchmark" in text or "repeat" in text:
        return "rebenchmark_request"
    if "success" in text or "supported" in text:
        return "success"
    if "failure" in text or "rejected" in text:
        return "failure"
    if "operator" in text:
        return "operator_note"
    if "hypothesis" in text:
        return "hypothesis_update"
    return "hypothesis_update"


def _normalize_memory_write_decision_from_proposal(proposal: dict[str, Any], *, should_write_to_experience: bool) -> dict[str, Any]:
    proposal = _as_dict(proposal)
    memory_type = _memory_type_from_proposal(proposal, should_write_to_experience=should_write_to_experience)
    should_write = bool(memory_type != "skip")
    return {
        "schema_version": "memory_write_decision_v1",
        "source": "harness_normalized_agent_proposal",
        "should_write": should_write,
        "memory_type": memory_type,
        "write_reason": str(proposal.get("why_this_matters") or ""),
        "lesson_summary": str(proposal.get("raw_lesson") or ""),
        "retrieval_keys": _string_list(proposal.get("retrieval_hints")),
        "reuse_when": _string_list(proposal.get("reuse_when")),
        "avoid_when": _string_list(proposal.get("avoid_when")),
        "rebenchmark_when": _string_list(proposal.get("rebenchmark_when")),
    }


def _coerce_agent_lesson(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    status = str(raw.get("lesson_status") or "weak_lesson")
    if status not in _LESSON_STATUSES:
        status = "weak_lesson"
    scope = str(raw.get("scope") or "task_local")
    if scope not in _SCOPES:
        scope = "task_local"
    confidence = str(raw.get("confidence") or "low")
    if confidence not in _CONFIDENCE:
        confidence = "low"
    should_write_to_experience = bool(raw.get("should_write_to_experience", True))
    agent_memory_proposal = _coerce_agent_memory_proposal(
        _as_dict(raw.get("agent_memory_proposal") or raw.get("memory_proposal")),
        should_write_to_experience=should_write_to_experience,
    )
    memory_write_decision = _normalize_memory_write_decision_from_proposal(
        agent_memory_proposal,
        should_write_to_experience=should_write_to_experience,
    )
    should_write_to_experience = bool(memory_write_decision.get("should_write"))
    return {
        "schema_version": REFLECTION_LESSON_SCHEMA_VERSION,
        "lesson_status": status,
        "claim": str(raw.get("claim") or ""),
        "why": str(raw.get("why") or ""),
        "scope": scope,
        "confidence": confidence,
        "evidence_strength": str(raw.get("evidence_strength") or "single_observation"),
        "conditions": _string_list(raw.get("conditions")),
        "avoid_when": _string_list(raw.get("avoid_when")),
        "do_next": _string_list(raw.get("do_next")),
        "related_prior_lessons": _string_list(raw.get("related_prior_lessons")),
        "contradicted_lessons": _string_list(raw.get("contradicted_lessons")),
        "should_write_to_experience": should_write_to_experience,
        "agent_memory_proposal": agent_memory_proposal,
        "memory_write_decision": memory_write_decision,
    }


def agent_thought_from_reflection_lesson(lesson: dict[str, Any] | None) -> dict[str, Any] | None:
    lesson = _as_dict(lesson)
    raw = {
        "observation": lesson.get("evidence_strength"),
        "hypothesis": lesson.get("claim"),
        "decision_reason": lesson.get("why"),
        "risk": "; ".join(_string_list(lesson.get("avoid_when"))),
        "recommended_next": "; ".join(_string_list(lesson.get("do_next"))),
        "confidence": lesson.get("confidence"),
    }
    return coerce_agent_thought(
        raw=raw,
        role="reflection",
        stage="post_evaluation",
        created_by="reflection_lesson_agent",
        input_refs=["optimization_reflection", "optimization_feedback", "evaluation_payload"],
        evidence_refs=["agent_lesson", "retrieved_experience"],
        metadata={
            "schema_version": REFLECTION_LESSON_SCHEMA_VERSION,
            "lesson_status": lesson.get("lesson_status"),
            "should_write_to_experience": lesson.get("should_write_to_experience"),
            "memory_write_decision": deepcopy(_as_dict(lesson.get("memory_write_decision"))),
        },
    )


def merge_reflection_lesson(heuristic_reflection: dict[str, Any], agent_result: ToolResult | dict[str, Any] | None) -> dict[str, Any]:
    reflection = deepcopy(_as_dict(heuristic_reflection))
    payload = agent_result.payload if isinstance(agent_result, ToolResult) else _as_dict(agent_result)
    lesson = _coerce_agent_lesson(_as_dict(payload.get("agent_lesson")))
    reflection["agent_lesson"] = lesson
    reflection["lesson_status"] = lesson["lesson_status"]
    reflection["claim"] = lesson["claim"]
    reflection["why"] = lesson["why"]
    reflection["conditions"] = lesson["conditions"]
    reflection["avoid_when"] = lesson["avoid_when"]
    reflection["do_next"] = lesson["do_next"]
    reflection["related_prior_lessons"] = lesson["related_prior_lessons"]
    reflection["should_write_to_experience"] = lesson["should_write_to_experience"]
    reflection["agent_memory_proposal"] = deepcopy(lesson["agent_memory_proposal"])
    reflection["memory_write_decision"] = deepcopy(lesson["memory_write_decision"])
    if lesson["scope"]:
        reflection["scope"] = lesson["scope"]
    if lesson["confidence"]:
        reflection["confidence"] = lesson["confidence"]
    if lesson["evidence_strength"]:
        reflection["evidence_strength"] = lesson["evidence_strength"]
    if lesson["claim"] and lesson["should_write_to_experience"]:
        reflection["lesson"] = lesson["claim"]
    avoid = list(reflection.get("avoid_repeating") or [])
    for item in lesson["avoid_when"]:
        if item not in avoid:
            avoid.append(item)
    reflection["avoid_repeating"] = avoid
    contradicted = list(reflection.get("contradicted_by") or [])
    for item in lesson["contradicted_lessons"]:
        if item not in contradicted:
            contradicted.append(item)
    reflection["contradicted_by"] = contradicted
    return reflection


def run_reflection_lesson_agent(
    *,
    task_name: str,
    task_family: str | None,
    heuristic_reflection: dict[str, Any],
    optimization_plan: dict[str, Any] | None,
    optimization_feedback: dict[str, Any] | None,
    evaluation_payload: dict[str, Any] | None,
    retrieved_experience: dict[str, Any] | None = None,
    cwd: Path | None = None,
) -> ToolResult:
    objective_facts = {
        key: deepcopy(heuristic_reflection.get(key))
        for key in (
            "task_name",
            "task_family",
            "candidate_id",
            "parent_candidate_id",
            "baseline_candidate_id",
            "operator_id",
            "operator_family",
            "operator_params",
            "accepted",
            "improved",
            "correctness_passed",
            "rejection_reason",
            "candidate_metric",
            "baseline_metric",
            "bottleneck_type",
            "shape_scope",
            "hardware_scope",
            "optimization_hypothesis",
            "hypothesis_ledger",
            "operator_ledger",
            "search_hypothesis_outcome",
        )
        if key in heuristic_reflection
    }
    prompt_payload = {
        "schema_version": "reflection_lesson_input_v1",
        "task_name": task_name,
        "task_family": task_family,
        "objective_facts_do_not_modify": objective_facts,
        "heuristic_reflection": deepcopy(heuristic_reflection),
        "optimization_plan": deepcopy(_as_dict(optimization_plan)),
        "optimization_feedback": deepcopy(_as_dict(optimization_feedback)),
        "evaluation_payload_summary": deepcopy(_as_dict(evaluation_payload)),
        "retrieved_experience": deepcopy(_as_dict(retrieved_experience)),
        "instructions": {
            "do": [
                "derive a conservative lesson from the objective facts",
                "state scope and confidence",
                "write insufficient_evidence when metrics are missing or noisy",
                "decide whether this observation should become retrievable memory or stay only in trace",
                "write agent_memory_proposal as your raw memory intent; the harness will normalize storage schema",
                "name conditions and avoid_when constraints",
            ],
            "do_not": [
                "change candidate ids, metrics, correctness, operator id, or accepted/improved facts",
                "claim cross-task generality from a single task-local observation",
                "invent benchmark evidence not present in objective facts",
                "write noisy one-off observations as reusable lessons unless the memory_write_decision explains when to rebenchmark",
            ],
        },
    }
    prompt = (
        "You are the reflection_lesson_agent for a kernel optimization harness.\n"
        "Return JSON only following the schema.\n"
        "Facts under objective_facts_do_not_modify are immutable. Your job is interpretation only: "
        "turn one evaluated optimization attempt into a conservative reusable lesson.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
    )
    try:
        raw = run_agent_schema(prompt, _reflection_lesson_schema(), cwd=cwd, role="reflection_lesson_agent")
        lesson = _coerce_agent_lesson(_as_dict(raw.get("agent_lesson")))
        agent_thought = agent_thought_from_reflection_lesson(lesson)
        payload = {
            "schema_version": REFLECTION_LESSON_AGENT_RESULT_SCHEMA_VERSION,
            "agent_lesson": lesson,
            "agent_runtime": get_last_runtime_metadata(),
        }
        if isinstance(agent_thought, dict):
            payload["agent_thought"] = agent_thought
        return _tool_result(
            True,
            "reflection_lesson_agent",
            payload,
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "reflection_lesson_agent",
            {"schema_version": REFLECTION_LESSON_AGENT_RESULT_SCHEMA_VERSION, "agent_runtime": dict(exc.metadata or {})},
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "reflection_lesson_agent", error=str(exc))
