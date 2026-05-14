from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime import AgentRuntimeError, get_last_runtime_metadata, run_agent_schema
from kernel_agent.agent_thought import coerce_agent_thought
from kernel_agent.evidence_packet import build_agent_context_view
from kernel_agent.schemas import ToolResult


SEARCH_HYPOTHESES_SCHEMA_VERSION = "search_hypotheses_v1"
OPTIMIZATION_EXPLORER_AGENT_RESULT_SCHEMA_VERSION = "optimization_explorer_agent_result_v1"

def _tool_result(ok: bool, stage: str, payload: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if str(item).strip()]


def _prior_outcome_used_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "hypothesis_id": {"type": "string"},
            "outcome": {"type": "string"},
            "influence": {"type": "string"},
        },
        "required": ["hypothesis_id", "outcome", "influence"],
    }


def _optimization_explorer_schema() -> dict[str, Any]:
    operator_candidate_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "operator_id": {"type": "string"},
            "is_new": {"type": "boolean"},
            "purpose": {"type": "string"},
            "implementation_sketch": {"type": "string"},
        },
        "required": ["operator_id", "is_new", "purpose", "implementation_sketch"],
    }
    hypothesis_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "hypothesis_id": {"type": "string"},
            "claim": {"type": "string"},
            "why": {"type": "string"},
            "evidence_used": {"type": "array", "items": {"type": "string"}},
            "proposed_experiments": {"type": "array", "items": {"type": "string"}},
            "expected_signal": {"type": "string"},
            "risks": {"type": "array", "items": {"type": "string"}},
            "prune_when": {"type": "array", "items": {"type": "string"}},
            "expand_when": {"type": "array", "items": {"type": "string"}},
            "new_operator_candidates": {"type": "array", "items": operator_candidate_schema},
        },
        "required": [
            "hypothesis_id",
            "claim",
            "why",
            "evidence_used",
            "proposed_experiments",
            "expected_signal",
            "risks",
            "prune_when",
            "expand_when",
            "new_operator_candidates",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "search_hypotheses": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "prior_outcomes_used": {"type": "array", "items": _prior_outcome_used_schema()},
                    "hypotheses": {"type": "array", "items": hypothesis_schema},
                    "search_policy": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "next_hypothesis_id": {"type": "string"},
                            "selection_reason": {"type": "string"},
                            "exploration_mode": {"type": "string"},
                            "when_to_expand": {"type": "string"},
                            "when_to_abandon": {"type": "string"},
                        },
                        "required": [
                            "next_hypothesis_id",
                            "selection_reason",
                            "exploration_mode",
                            "when_to_expand",
                            "when_to_abandon",
                        ],
                    },
                },
                "required": ["prior_outcomes_used", "hypotheses", "search_policy"],
            }
        },
        "required": ["search_hypotheses"],
    }


def _coerce_operator_candidate(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "operator_id": str(raw.get("operator_id") or ""),
        "is_new": bool(raw.get("is_new", False)),
        "purpose": str(raw.get("purpose") or ""),
        "implementation_sketch": str(raw.get("implementation_sketch") or ""),
    }


def _coerce_hypothesis(raw: dict[str, Any], index: int) -> dict[str, Any]:
    raw = _as_dict(raw)
    hypothesis_id = str(raw.get("hypothesis_id") or f"h{index + 1}")
    return {
        "hypothesis_id": hypothesis_id,
        "claim": str(raw.get("claim") or ""),
        "why": str(raw.get("why") or ""),
        "evidence_used": _string_list(raw.get("evidence_used")),
        "proposed_experiments": _string_list(raw.get("proposed_experiments")),
        "expected_signal": str(raw.get("expected_signal") or ""),
        "risks": _string_list(raw.get("risks")),
        "prune_when": _string_list(raw.get("prune_when")),
        "expand_when": _string_list(raw.get("expand_when")),
        "new_operator_candidates": [
            _coerce_operator_candidate(item) for item in _as_list(raw.get("new_operator_candidates")) if isinstance(item, dict)
        ],
    }


def _coerce_prior_outcome_used(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "hypothesis_id": str(raw.get("hypothesis_id") or ""),
        "outcome": str(raw.get("outcome") or ""),
        "influence": str(raw.get("influence") or ""),
    }


def _coerce_search_hypotheses(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    prior_outcomes_used = [
        _coerce_prior_outcome_used(item)
        for item in _as_list(raw.get("prior_outcomes_used"))
        if isinstance(item, dict)
    ]
    hypotheses = [
        _coerce_hypothesis(item, index)
        for index, item in enumerate(_as_list(raw.get("hypotheses")))
        if isinstance(item, dict)
    ]
    policy = _as_dict(raw.get("search_policy"))
    exploration_mode = str(policy.get("exploration_mode") or "agent_defined_search")
    next_hypothesis_id = str(policy.get("next_hypothesis_id") or "")
    if not next_hypothesis_id and hypotheses:
        next_hypothesis_id = hypotheses[0]["hypothesis_id"]
    return {
        "schema_version": SEARCH_HYPOTHESES_SCHEMA_VERSION,
        "prior_outcomes_used": prior_outcomes_used,
        "hypotheses": hypotheses,
        "search_policy": {
            "next_hypothesis_id": next_hypothesis_id,
            "selection_reason": str(policy.get("selection_reason") or ""),
            "exploration_mode": exploration_mode,
            "when_to_expand": str(policy.get("when_to_expand") or ""),
            "when_to_abandon": str(policy.get("when_to_abandon") or ""),
        },
    }


def search_hypotheses_from_result(agent_result: ToolResult | dict[str, Any] | None) -> dict[str, Any]:
    payload = agent_result.payload if isinstance(agent_result, ToolResult) else _as_dict(agent_result)
    return _coerce_search_hypotheses(_as_dict(payload.get("search_hypotheses")))


def agent_thought_from_search_hypotheses(search_hypotheses: dict[str, Any] | None) -> dict[str, Any] | None:
    search_hypotheses = _as_dict(search_hypotheses)
    policy = _as_dict(search_hypotheses.get("search_policy"))
    hypotheses = [item for item in _as_list(search_hypotheses.get("hypotheses")) if isinstance(item, dict)]
    selected_id = str(policy.get("next_hypothesis_id") or "")
    selected = next((item for item in hypotheses if item.get("hypothesis_id") == selected_id), hypotheses[0] if hypotheses else {})
    raw = {
        "observation": policy.get("selection_reason"),
        "hypothesis": _as_dict(selected).get("claim"),
        "decision_reason": _as_dict(selected).get("why") or policy.get("selection_reason"),
        "risk": "; ".join(_string_list(_as_dict(selected).get("risks"))),
        "recommended_next": policy.get("next_hypothesis_id") or policy.get("exploration_mode"),
        "confidence": 0.65,
    }
    return coerce_agent_thought(
        raw=raw,
        role="optimization_explorer",
        stage="before_generation",
        created_by="optimization_explorer_agent",
        input_refs=["evidence_packet", "prior_hypothesis_outcomes"],
        evidence_refs=["search_hypotheses", "search_policy"],
        metadata={
            "schema_version": SEARCH_HYPOTHESES_SCHEMA_VERSION,
            "next_hypothesis_id": policy.get("next_hypothesis_id"),
            "exploration_mode": policy.get("exploration_mode"),
        },
    )


def _compact_prior_hypothesis_outcome(outcome: dict[str, Any], *, source: str | None = None, lesson: str | None = None) -> dict[str, Any]:
    compact = {
        "hypothesis_id": str(outcome.get("hypothesis_id") or ""),
        "outcome": str(outcome.get("outcome") or ""),
        "reason": str(outcome.get("reason") or ""),
        "claim": str(outcome.get("claim") or ""),
        "prune_next": outcome.get("prune_next"),
        "expand_next": outcome.get("expand_next"),
        "implementation_failed": outcome.get("implementation_failed"),
        "candidate_metric": outcome.get("candidate_metric"),
        "baseline_metric": outcome.get("baseline_metric"),
        "relative_speedup": outcome.get("relative_speedup"),
    }
    if source:
        compact["source"] = source
    if lesson:
        compact["lesson"] = lesson
    return {key: value for key, value in compact.items() if value not in (None, "", [])}


def _append_prior_hypothesis_outcome(outcomes: list[dict[str, Any]], seen: set[tuple[str, str, str]], outcome: Any, *, source: str, lesson: str | None = None) -> None:
    if not isinstance(outcome, dict):
        return
    compact = _compact_prior_hypothesis_outcome(outcome, source=source, lesson=lesson)
    if not compact.get("hypothesis_id") and not compact.get("outcome"):
        return
    key = (str(compact.get("hypothesis_id") or ""), str(compact.get("outcome") or ""), str(compact.get("reason") or ""))
    if key in seen:
        return
    seen.add(key)
    outcomes.append(compact)


def _extract_prior_hypothesis_outcomes(evidence_packet: dict[str, Any], feedback: dict[str, Any]) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    experience = _as_dict(evidence_packet.get("experience"))
    retrieved = _as_dict(experience.get("retrieved"))
    for lesson in _as_list(retrieved.get("optimization_lessons")):
        if not isinstance(lesson, dict):
            continue
        _append_prior_hypothesis_outcome(
            outcomes,
            seen,
            lesson.get("search_hypothesis_outcome"),
            source="optimization_lesson",
            lesson=str(lesson.get("lesson") or ""),
        )
        reflection = _as_dict(lesson.get("optimization_reflection"))
        _append_prior_hypothesis_outcome(
            outcomes,
            seen,
            reflection.get("search_hypothesis_outcome"),
            source="optimization_reflection",
            lesson=str(lesson.get("lesson") or ""),
        )
    agent_trace = _as_dict(evidence_packet.get("agent_trace"))
    optimization_feedback = _as_dict(agent_trace.get("optimization_feedback"))
    _append_prior_hypothesis_outcome(
        outcomes,
        seen,
        optimization_feedback.get("search_hypothesis_outcome"),
        source="agent_trace.optimization_feedback",
    )
    _append_prior_hypothesis_outcome(
        outcomes,
        seen,
        agent_trace.get("search_hypothesis_outcome"),
        source="agent_trace",
    )
    for outcome in _as_list(agent_trace.get("prior_hypothesis_outcomes")):
        _append_prior_hypothesis_outcome(
            outcomes,
            seen,
            outcome,
            source="agent_trace.prior_hypothesis_outcomes",
        )
    for outcome in _as_list(feedback.get("prior_hypothesis_outcomes")):
        _append_prior_hypothesis_outcome(
            outcomes,
            seen,
            outcome,
            source="generation_feedback.prior_hypothesis_outcomes",
        )
    _append_prior_hypothesis_outcome(
        outcomes,
        seen,
        feedback.get("search_hypothesis_outcome"),
        source="generation_feedback",
    )
    return outcomes


def run_optimization_explorer_agent(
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
    prior_hypothesis_outcomes = _extract_prior_hypothesis_outcomes(evidence_packet, feedback)
    context_view = build_agent_context_view("planner", evidence_packet=evidence_packet)
    prompt_payload = {
        "schema_version": "optimization_explorer_agent_input_v1",
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "strategy": strategy,
        "candidate_plan": deepcopy(_as_dict(candidate_plan)),
        "agent_decision": deepcopy(_as_dict(agent_decision)),
        "prior_hypothesis_outcomes": deepcopy(prior_hypothesis_outcomes),
        "context_view": context_view,
        "current_operator_application": deepcopy(
            _as_dict(feedback.get("operator_application")) or _as_dict(agent_trace.get("operator_application"))
        ),
        "instructions": {
            "do": [
                "propose testable optimization-space hypotheses before code generation",
                "use evidence, failures, performance profile, operator lineage, and retrieved lessons",
                "read prior_hypothesis_outcomes before proposing a new search direction",
                "expand supported outcomes, prune rejected outcomes, diagnose inconclusive outcomes, and distinguish implementation_failed from a bad hypothesis",
                "when a prior outcome has requires_rebenchmark or provisional_support, prefer confirmation or measurement-hardening hypotheses before aggressive expansion",
                "write prior_outcomes_used to state exactly which prior outcomes influenced this decision",
                "choose one next hypothesis for the generator_plan_agent to implement",
                "you may propose new operator candidates when the current operator space is too narrow",
                "state prune and expand rules so later rounds can learn from evaluator results",
            ],
            "do_not": [
                "write code",
                "claim correctness or speed before evaluator runs",
                "choose final promotion or alter benchmark facts",
                "restrict yourself to predefined categories when evidence suggests a new search direction",
            ],
        },
    }
    prompt = (
        "You are the optimization_explorer_agent inside a kernel optimization harness.\n"
        "Return JSON only following the schema. Do not write code.\n"
        "Your job is to reason about the optimization search space, not merely restate the planner operator. "
        "Generate bounded, testable hypotheses that a later generator can implement and the evaluator can falsify. "
        "Treat new operator candidates as hypotheses until evaluated.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
    )
    try:
        raw = run_agent_schema(prompt, _optimization_explorer_schema(), cwd=cwd, role="optimization_explorer_agent")
        search_hypotheses = _coerce_search_hypotheses(_as_dict(raw.get("search_hypotheses")))
        agent_thought = agent_thought_from_search_hypotheses(search_hypotheses)
        payload = {
            "schema_version": OPTIMIZATION_EXPLORER_AGENT_RESULT_SCHEMA_VERSION,
            "search_hypotheses": search_hypotheses,
            "agent_runtime": get_last_runtime_metadata(),
        }
        if isinstance(agent_thought, dict):
            payload["agent_thought"] = agent_thought
        return _tool_result(
            True,
            "optimization_explorer_agent",
            payload,
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "optimization_explorer_agent",
            {
                "schema_version": OPTIMIZATION_EXPLORER_AGENT_RESULT_SCHEMA_VERSION,
                "agent_runtime": dict(exc.metadata or {}),
            },
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "optimization_explorer_agent", error=str(exc))
