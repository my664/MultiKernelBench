from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime import AgentRuntimeError, get_last_runtime_metadata, run_agent_schema
from kernel_agent.agent_thought import coerce_agent_thought
from kernel_agent.evidence_packet import build_agent_context_view
from kernel_agent.operator_action import coerce_agent_operator_proposal, normalize_operator_proposal
from kernel_agent.schemas import ToolResult


OPTIMIZATION_EPISODE_DECISION_SCHEMA_VERSION = "optimization_episode_decision_v1"
OPTIMIZATION_EPISODE_AGENT_RESULT_SCHEMA_VERSION = "optimization_episode_agent_result_v1"

ALLOWED_EPISODE_ACTIONS = (
    "read_memory",
    "read_knowledge",
    "inspect_benchmark",
    "inspect_performance",
    "form_hypothesis",
    "create_operator",
    "generate_candidate",
    "request_benchmark",
    "reflect_lesson",
    "promote",
    "rollback",
    "stop",
)
CONFIDENCE_LEVELS = ("low", "medium", "high")
_TEXT_LIMIT = 700
_LIST_LIMIT = 4


def _tool_result(ok: bool, stage: str, payload: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if str(item).strip()]


def _truncate_text(value: Any, limit: int = _TEXT_LIMIT) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "...<truncated>"


def _compact_for_episode(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return "<truncated>"
    if isinstance(value, str):
        return _truncate_text(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_compact_for_episode(item, depth=depth + 1) for item in value[:_LIST_LIMIT]]
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if str(key) in {"candidate_code", "raw_log", "raw_error_message", "body", "traceback"}:
                compact[str(key)] = "<omitted_heavy_text>"
            else:
                compact[str(key)] = _compact_for_episode(item, depth=depth + 1)
        return compact
    return _truncate_text(value)


def _evidence_section_summary(evidence_packet: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": evidence_packet.get("schema_version"),
        "available_sections": [
            key
            for key in ("task", "contracts", "knowledge", "experience", "state", "evaluation", "agent_trace")
            if key in evidence_packet
        ],
        "contracts": _compact_for_episode(_as_dict(evidence_packet.get("contracts"))),
        "evaluation": _compact_for_episode(_as_dict(evidence_packet.get("evaluation"))),
        "state": _compact_for_episode(_as_dict(evidence_packet.get("state"))),
    }


def _compact_agent_decision(agent_decision: dict[str, Any] | None) -> dict[str, Any]:
    decision = _as_dict(agent_decision)
    compact = {
        key: deepcopy(decision[key])
        for key in (
            "next_action",
            "strategy",
            "stop",
            "seed_candidate_ids",
            "rollback_candidate_id",
            "variation_operator_id",
            "operator_params",
            "resource_requests",
            "round_id",
            "use_episode_agent",
            "use_resource_action_loop",
            "excluded_candidate_ids",
        )
        if key in decision
    }
    for key in ("operator_application", "population_summary", "selection_summary", "optimization_plan"):
        if key in decision and isinstance(decision[key], dict):
            compact[key] = _compact_for_episode(decision[key])
    return compact


def _pick_compact(raw: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {key: _compact_for_episode(raw[key]) for key in keys if key in raw}


def _compact_episode_optimization_plan(raw: Any) -> dict[str, Any]:
    return _pick_compact(
        _as_dict(raw),
        (
            "objective",
            "primary_metric",
            "direction",
            "baseline_candidate_id",
            "rollback_candidate_id",
            "mutation_intent",
            "risk_level",
            "acceptance_criteria",
            "variation_operator_id",
            "continuation_policy",
            "excluded_candidate_ids",
            "latest_rebenchmark",
            "baseline_metrics",
            "workload_profile",
        ),
    )


def _compact_episode_performance_profile(raw: Any) -> dict[str, Any]:
    profile = _as_dict(raw)
    compact = _pick_compact(
        profile,
        (
            "schema_version",
            "candidate_id",
            "baseline_candidate_id",
            "status",
            "correctness_passed",
            "metrics",
            "agent_summary",
            "relative_to_safe_baseline",
            "paired_comparison",
            "workload_signal",
            "promotion_readiness",
            "optimization_change_summary",
            "bottleneck_profile",
            "hardware_scope",
        ),
    )
    if isinstance(compact.get("metrics"), dict):
        compact["metrics"] = _pick_compact(
            compact["metrics"],
            (
                "latency",
                "baseline_latency",
                "speedup",
                "latency_delta_vs_baseline",
                "latency_ratio_vs_baseline",
                "relative_to_parent_speedup",
                "relative_to_best_correct_speedup",
                "relative_to_reference_baseline_speedup",
            ),
        )
    return compact


def _compact_episode_thoughts(raw: Any) -> list[dict[str, Any]]:
    thoughts = []
    for thought in _as_list(raw)[-4:]:
        if not isinstance(thought, dict):
            continue
        thoughts.append(
            _pick_compact(
                thought,
                (
                    "role",
                    "stage",
                    "observation",
                    "hypothesis",
                    "decision_reason",
                    "risk",
                    "recommended_next",
                    "confidence",
                ),
            )
        )
    return thoughts


def _compact_episode_search_hypotheses(raw: Any) -> dict[str, Any]:
    hypotheses = _as_dict(raw)
    compact = _pick_compact(hypotheses, ("schema_version", "search_policy", "prior_outcomes_used"))
    compact["hypotheses"] = [
        _pick_compact(
            item,
            ("hypothesis_id", "claim", "expected_signal", "risks", "prune_when", "expand_when"),
        )
        for item in _as_list(hypotheses.get("hypotheses"))[:2]
        if isinstance(item, dict)
    ]
    return compact


def _compact_episode_state_summary(raw: Any) -> dict[str, Any]:
    state = _as_dict(raw)
    compact = _pick_compact(state, ("safe_baseline_candidate_id",))
    candidate_summary = _as_dict(state.get("candidate_summary"))
    if candidate_summary:
        compact["candidate_summary"] = _pick_compact(
            candidate_summary,
            (
                "total_candidates",
                "active_population_size",
                "active_candidate_ids",
                "has_correct_candidate",
                "correct_candidate_ids",
                "best_correct_candidate_id",
                "latest_generation_round",
            ),
        )
    selection_summary = _as_dict(state.get("selection_summary"))
    if selection_summary:
        compact["selection_summary"] = _pick_compact(
            selection_summary,
            ("best_candidate_id", "best_correct_candidate_id", "seed_candidate_ids", "top_k_candidate_ids"),
        )
    return compact


def _compact_episode_role_key(key: str, value: Any) -> Any:
    if key == "optimization_plan":
        return _compact_episode_optimization_plan(value)
    if key == "performance_profile":
        return _compact_episode_performance_profile(value)
    if key == "agent_thoughts":
        return _compact_episode_thoughts(value)
    if key == "search_hypotheses":
        return _compact_episode_search_hypotheses(value)
    if key == "state_summary":
        return _compact_episode_state_summary(value)
    return _compact_for_episode(value)


def _episode_context_view(context_view: dict[str, Any]) -> dict[str, Any]:
    view = _as_dict(context_view)
    role = str(view.get("role") or "generator")
    role_payload = _as_dict(_as_dict(view.get("role_view")).get(role))
    keep_role_keys = (
        "contract_summary",
        "evaluation_summary",
        "experience_summary",
        "knowledge_summary",
        "state_summary",
        "search_hypotheses",
        "optimization_hypothesis",
        "generator_plan",
        "operator_application",
        "optimization_plan",
            "performance_profile",
            "basic_perception",
            "recent_basic_perceptions",
            "performance_observations",
            "third_layer_observations",
            "agent_thoughts",
        )
    compact_role_payload = {
        key: _compact_episode_role_key(key, role_payload[key])
        for key in keep_role_keys
        if key in role_payload
    }
    return {
        "schema_version": view.get("schema_version"),
        "role": role,
        "must_read": _compact_for_episode(_as_dict(view.get("must_read"))),
        "role_view": {role: compact_role_payload},
        "evidence_refs": _compact_for_episode(_as_dict(view.get("evidence_refs"))),
        "context_budget": deepcopy(_as_dict(view.get("context_budget"))),
    }


def _language_boundary(language: str, objective: str) -> dict[str, Any]:
    normalized = str(language or "").strip().lower()
    boundary = {
        "language": normalized,
        "objective": objective,
        "hard_constraints": [
            "stay inside the requested task language and target contract",
            "do not change the required interface or reference semantics",
        ],
        "forbidden_escapes": [
            "do not replace optimization with a different semantic task",
            "do not claim benchmark success before evaluator evidence",
        ],
    }
    if normalized == "triton":
        boundary["hard_constraints"].extend(
            [
                "the generated candidate must optimize a custom Triton kernel hot path",
                "Triton may use torch only for module glue, allocation, or harmless fallback code",
            ]
        )
        boundary["forbidden_escapes"].extend(
            [
                "do not replace the hot path with torch builtin reduction/transpose as the final optimized candidate",
                "do not create an operator whose purpose is to avoid Triton execution for a Triton kernel task",
            ]
        )
    return boundary


def _operator_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "operator_id": {"type": "string"},
            "purpose": {"type": "string"},
            "implementation_sketch": {"type": "string"},
            "expected_hardware_effect": {"type": "string"},
            "risk_level": {"type": "string"},
            "operator_params": {"type": "object", "additionalProperties": True},
        },
        "required": [
            "operator_id",
            "purpose",
            "implementation_sketch",
            "expected_hardware_effect",
            "risk_level",
            "operator_params",
        ],
    }


def _agent_operator_proposal_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "agent_action_name": {"type": "string"},
            "action_rationale": {"type": "string"},
            "operator_id": {"type": "string"},
            "base_operator_refs": {"type": "array", "items": {"type": "string"}},
            "operator_params": {"type": "object", "additionalProperties": True},
            "operator_hypothesis": {"type": "string"},
            "new_operator_description": {"type": "string"},
            "implementation_constraints": {"type": "array", "items": {"type": "string"}},
            "expected_hardware_effect": {"type": "string"},
            "risk_analysis": {"type": "string"},
            "evidence_needed": {"type": "array", "items": {"type": "string"}},
            "avoid_repeating": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "agent_action_name",
            "action_rationale",
            "operator_id",
            "base_operator_refs",
            "operator_params",
            "operator_hypothesis",
            "new_operator_description",
            "implementation_constraints",
            "expected_hardware_effect",
            "risk_analysis",
            "evidence_needed",
            "avoid_repeating",
        ],
    }


def _hypothesis_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "hypothesis_id": {"type": "string"},
            "claim": {"type": "string"},
            "expected_signal": {"type": "string"},
            "prune_when": {"type": "array", "items": {"type": "string"}},
            "expand_when": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["hypothesis_id", "claim", "expected_signal", "prune_when", "expand_when"],
    }


def _generator_directive_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "parent_candidate_id": {"type": "string"},
            "safe_baseline_candidate_id": {"type": "string"},
            "implementation_intent": {"type": "string"},
            "contract_requirements": {"type": "array", "items": {"type": "string"}},
            "code_change_plan": {"type": "array", "items": {"type": "string"}},
            "performance_hypothesis": {"type": "string"},
            "correctness_risks": {"type": "array", "items": {"type": "string"}},
            "avoid_repeating": {"type": "array", "items": {"type": "string"}},
            "fusion_plan": {"type": "object"},
            "fusion_rationale": {"type": "string"},
            "handoff_to_generator": {"type": "string"},
        },
        "required": [
            "parent_candidate_id",
            "safe_baseline_candidate_id",
            "implementation_intent",
            "contract_requirements",
            "code_change_plan",
            "performance_hypothesis",
            "correctness_risks",
            "avoid_repeating",
            "fusion_plan",
            "fusion_rationale",
            "handoff_to_generator",
        ],
    }


def _resource_request_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "tool_name": {"type": "string"},
            "reason": {"type": "string"},
            "arguments": {"type": "object", "additionalProperties": True},
        },
        "required": ["tool_name", "reason", "arguments"],
    }


def _episode_reasoning_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "tool_query_reason": {"type": "string"},
            "observation_interpretation": {"type": "string"},
            "performance_bottleneck_hypothesis": {"type": "string"},
            "operator_improvement_rationale": {"type": "string"},
            "failure_disambiguation_plan": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "implementation_failure_signals": {"type": "array", "items": {"type": "string"}},
                    "hypothesis_failure_signals": {"type": "array", "items": {"type": "string"}},
                    "inconclusive_signals": {"type": "array", "items": {"type": "string"}},
                    "next_measurement_if_inconclusive": {"type": "string"},
                },
                "required": [
                    "implementation_failure_signals",
                    "hypothesis_failure_signals",
                    "inconclusive_signals",
                    "next_measurement_if_inconclusive",
                ],
            },
        },
        "required": [
            "tool_query_reason",
            "observation_interpretation",
            "performance_bottleneck_hypothesis",
            "operator_improvement_rationale",
            "failure_disambiguation_plan",
        ],
    }


def _episode_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "episode_decision": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "action": {"type": "string", "enum": list(ALLOWED_EPISODE_ACTIONS)},
                    "rationale": {"type": "string"},
                    "confidence": {"type": "string", "enum": list(CONFIDENCE_LEVELS)},
                    "agent_operator_proposal": _agent_operator_proposal_schema(),
                    "episode_reasoning": _episode_reasoning_schema(),
                    "created_operator": _operator_schema(),
                    "selected_hypothesis": _hypothesis_schema(),
                    "generator_directive": _generator_directive_schema(),
                    "resource_requests": {"type": "array", "items": _resource_request_schema()},
                    "stop_reason": {"type": "string"},
                },
                "required": [
                    "action",
                    "rationale",
                    "confidence",
                    "agent_operator_proposal",
                    "episode_reasoning",
                    "created_operator",
                    "selected_hypothesis",
                    "generator_directive",
                    "resource_requests",
                    "stop_reason",
                ],
            }
        },
        "required": ["episode_decision"],
    }


def _coerce_operator(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "operator_id": str(raw.get("operator_id") or ""),
        "purpose": str(raw.get("purpose") or ""),
        "implementation_sketch": str(raw.get("implementation_sketch") or ""),
        "expected_hardware_effect": str(raw.get("expected_hardware_effect") or ""),
        "risk_level": str(raw.get("risk_level") or "medium"),
        "operator_params": deepcopy(_as_dict(raw.get("operator_params"))),
    }


def _coerce_hypothesis(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "hypothesis_id": str(raw.get("hypothesis_id") or ""),
        "claim": str(raw.get("claim") or ""),
        "expected_signal": str(raw.get("expected_signal") or ""),
        "prune_when": _string_list(raw.get("prune_when")),
        "expand_when": _string_list(raw.get("expand_when")),
    }


def _coerce_generator_directive(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "parent_candidate_id": str(raw.get("parent_candidate_id") or ""),
        "safe_baseline_candidate_id": str(raw.get("safe_baseline_candidate_id") or ""),
        "implementation_intent": str(raw.get("implementation_intent") or ""),
        "contract_requirements": _string_list(raw.get("contract_requirements")),
        "code_change_plan": _string_list(raw.get("code_change_plan")),
        "performance_hypothesis": str(raw.get("performance_hypothesis") or ""),
        "correctness_risks": _string_list(raw.get("correctness_risks")),
        "avoid_repeating": _string_list(raw.get("avoid_repeating")),
        "fusion_plan": deepcopy(_as_dict(raw.get("fusion_plan"))),
        "fusion_rationale": str(raw.get("fusion_rationale") or ""),
        "handoff_to_generator": str(raw.get("handoff_to_generator") or ""),
    }


def _coerce_resource_request(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "tool_name": str(raw.get("tool_name") or ""),
        "reason": str(raw.get("reason") or ""),
        "arguments": deepcopy(_as_dict(raw.get("arguments"))),
    }


def _coerce_failure_disambiguation(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "implementation_failure_signals": _string_list(raw.get("implementation_failure_signals")),
        "hypothesis_failure_signals": _string_list(raw.get("hypothesis_failure_signals")),
        "inconclusive_signals": _string_list(raw.get("inconclusive_signals")),
        "next_measurement_if_inconclusive": str(raw.get("next_measurement_if_inconclusive") or ""),
    }


def _coerce_episode_reasoning(raw: dict[str, Any]) -> dict[str, Any]:
    raw = _as_dict(raw)
    return {
        "tool_query_reason": str(raw.get("tool_query_reason") or ""),
        "observation_interpretation": str(raw.get("observation_interpretation") or ""),
        "performance_bottleneck_hypothesis": str(raw.get("performance_bottleneck_hypothesis") or ""),
        "operator_improvement_rationale": str(raw.get("operator_improvement_rationale") or ""),
        "failure_disambiguation_plan": _coerce_failure_disambiguation(
            _as_dict(raw.get("failure_disambiguation_plan"))
        ),
    }


def _coerce_episode_decision(raw: dict[str, Any], *, language: str | None = None) -> dict[str, Any]:
    raw = _as_dict(raw)
    action = str(raw.get("action") or "generate_candidate")
    if action not in ALLOWED_EPISODE_ACTIONS:
        action = "generate_candidate"
    confidence = str(raw.get("confidence") or "low")
    if confidence not in CONFIDENCE_LEVELS:
        confidence = "low"
    agent_operator_proposal = coerce_agent_operator_proposal(
        _as_dict(raw.get("agent_operator_proposal") or raw.get("operator_action")),
        created_operator=_as_dict(raw.get("created_operator")),
    )
    return {
        "schema_version": OPTIMIZATION_EPISODE_DECISION_SCHEMA_VERSION,
        "action": action,
        "rationale": str(raw.get("rationale") or ""),
        "confidence": confidence,
        "agent_operator_proposal": agent_operator_proposal,
        "episode_reasoning": _coerce_episode_reasoning(_as_dict(raw.get("episode_reasoning"))),
        "operator_action": normalize_operator_proposal(agent_operator_proposal, language=language),
        "created_operator": _coerce_operator(_as_dict(raw.get("created_operator"))),
        "selected_hypothesis": _coerce_hypothesis(_as_dict(raw.get("selected_hypothesis"))),
        "generator_directive": _coerce_generator_directive(_as_dict(raw.get("generator_directive"))),
        "resource_requests": [
            _coerce_resource_request(item)
            for item in _as_list(raw.get("resource_requests"))
            if isinstance(item, dict)
        ],
        "stop_reason": str(raw.get("stop_reason") or ""),
    }


def episode_decision_from_result(agent_result: ToolResult | dict[str, Any] | None) -> dict[str, Any]:
    payload = agent_result.payload if isinstance(agent_result, ToolResult) else _as_dict(agent_result)
    return _coerce_episode_decision(_as_dict(payload.get("episode_decision")))


def agent_thought_from_episode_decision(decision: dict[str, Any] | None) -> dict[str, Any] | None:
    decision = _as_dict(decision)
    hypothesis = _as_dict(decision.get("selected_hypothesis"))
    directive = _as_dict(decision.get("generator_directive"))
    operator_action = _as_dict(decision.get("operator_action"))
    reasoning = _as_dict(decision.get("episode_reasoning"))
    failure_plan = _as_dict(reasoning.get("failure_disambiguation_plan"))
    raw = {
        "observation": reasoning.get("observation_interpretation") or decision.get("rationale"),
        "hypothesis": reasoning.get("performance_bottleneck_hypothesis")
        or hypothesis.get("claim")
        or operator_action.get("operator_hypothesis"),
        "decision_reason": reasoning.get("operator_improvement_rationale")
        or operator_action.get("why_this_action")
        or decision.get("rationale"),
        "risk": "; ".join(
            [
                *[str(item) for item in _as_list(directive.get("correctness_risks")) if str(item).strip()],
                *[str(item) for item in _as_list(failure_plan.get("implementation_failure_signals")) if str(item).strip()],
                *[str(item) for item in _as_list(failure_plan.get("hypothesis_failure_signals")) if str(item).strip()],
                str(operator_action.get("risk") or "").strip(),
            ]
        ).strip("; "),
        "recommended_next": directive.get("handoff_to_generator") or decision.get("action"),
        "confidence": {"low": 0.35, "medium": 0.65, "high": 0.85}.get(str(decision.get("confidence") or ""), 0.5),
    }
    return coerce_agent_thought(
        raw=raw,
        role="optimization_episode",
        stage="before_generation",
        created_by="optimization_episode_agent",
        input_refs=["evidence_packet", "hypothesis_ledger", "operator_ledger"],
        evidence_refs=["episode_decision", "selected_hypothesis", "operator_action"],
        metadata={
            "schema_version": OPTIMIZATION_EPISODE_DECISION_SCHEMA_VERSION,
            "action": decision.get("action"),
            "hypothesis_id": hypothesis.get("hypothesis_id"),
            "operator_id": operator_action.get("operator_id"),
            "tool_query_reason": reasoning.get("tool_query_reason"),
            "failure_disambiguation_plan": deepcopy(failure_plan),
        },
    )


def _prior_hypothesis_outcomes(feedback: dict[str, Any], evidence_packet: dict[str, Any]) -> list[dict[str, Any]]:
    outcomes = []
    for item in _as_list(feedback.get("prior_hypothesis_outcomes")):
        if isinstance(item, dict):
            outcomes.append(deepcopy(item))
    agent_trace = _as_dict(evidence_packet.get("agent_trace"))
    for item in _as_list(agent_trace.get("prior_hypothesis_outcomes")):
        if isinstance(item, dict):
            outcomes.append(deepcopy(item))
    return outcomes[:8]


def _episode_resource_state(evidence_packet: dict[str, Any]) -> dict[str, Any]:
    agent_trace = _as_dict(evidence_packet.get("agent_trace"))
    return {
        "observations": deepcopy(_as_list(agent_trace.get("optimization_episode_resource_observations"))[-8:]),
        "steps": deepcopy(_as_list(agent_trace.get("optimization_episode_resource_steps"))[-4:]),
    }


def _tile_fusion_state_from_feedback(generation_feedback: dict[str, Any] | None) -> dict[str, Any]:
    feedback = _as_dict(generation_feedback)
    evidence_packet = _as_dict(feedback.get("evidence_packet"))
    state = _as_dict(evidence_packet.get("state"))
    tile_fusion_state = _as_dict(state.get("tile_fusion_state"))
    if tile_fusion_state:
        return tile_fusion_state
    return _as_dict(evidence_packet.get("tile_fusion_state"))


def _requires_agent_fusion_directive(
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


def _validate_agent_fusion_directive(
    decision: dict[str, Any],
    *,
    task_family: str | None,
    language: str,
    generation_feedback: dict[str, Any] | None,
    agent_decision: dict[str, Any] | None,
) -> str | None:
    if not _requires_agent_fusion_directive(
        task_family=task_family,
        language=language,
        generation_feedback=generation_feedback,
        agent_decision=agent_decision,
    ):
        return None
    directive = _as_dict(decision.get("generator_directive"))
    fusion_plan = _as_dict(directive.get("fusion_plan"))
    fusion_rationale = str(directive.get("fusion_rationale") or "").strip()
    if not fusion_plan:
        return "optimization_episode_agent must provide generator_directive.fusion_plan in tile-fusion context"
    if not fusion_rationale:
        return "optimization_episode_agent must provide generator_directive.fusion_rationale in tile-fusion context"
    return None


def run_optimization_episode_agent(
    *,
    task_name: str,
    task_family: str | None,
    language: str,
    objective: str,
    strategy: str | None,
    candidate_plan: dict[str, Any] | None,
    generation_feedback: dict[str, Any] | None,
    agent_decision: dict[str, Any] | None = None,
    cwd: Path | None = None,
) -> ToolResult:
    feedback = _as_dict(generation_feedback)
    evidence_packet = _as_dict(feedback.get("evidence_packet"))
    context_view = _episode_context_view(build_agent_context_view("generator", evidence_packet=evidence_packet))
    prompt_payload = {
        "schema_version": "optimization_episode_agent_input_v1",
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "objective": objective,
        "strategy": strategy,
        "candidate_plan": deepcopy(_as_dict(candidate_plan)),
        "agent_decision": _compact_agent_decision(agent_decision),
        "allowed_actions": list(ALLOWED_EPISODE_ACTIONS),
        "prior_hypothesis_outcomes": _prior_hypothesis_outcomes(feedback, evidence_packet),
        "hypothesis_ledger": deepcopy(
            _as_dict(feedback.get("hypothesis_ledger"))
            or _as_dict(_as_dict(evidence_packet.get("agent_trace")).get("hypothesis_ledger"))
        ),
        "operator_ledger": deepcopy(
            _as_dict(feedback.get("operator_ledger"))
            or _as_dict(_as_dict(evidence_packet.get("agent_trace")).get("operator_ledger"))
        ),
        "episode_resource_state": _episode_resource_state(evidence_packet),
        "language_boundary": _language_boundary(language, objective),
        "context_view": context_view,
        "available_evidence_summary": _evidence_section_summary(evidence_packet),
        "available_episode_tools": {
            "inspect_kernel_performance": {
                "purpose": "Ask the harness for structured performance observations derived from basic_perception, recent_basic_perceptions, and performance_profile.",
                "when_to_use": "Use when latency/correctness alone is insufficient to decide whether to create, mutate, abandon, or rebenchmark an operator.",
                "arguments": {
                    "candidate_id": "optional candidate id to inspect",
                    "depth": "basic",
                    "question": "what you need to know before choosing the next optimization action",
                },
            },
            "inspect_runtime_environment": {
                "purpose": "Ask the harness for GPU/runtime context such as CUDA visibility, torch/triton versions, and device properties when available.",
                "when_to_use": "Use when the optimization choice depends on hardware generation, runtime availability, or device scope.",
                "arguments": {"depth": "basic", "question": "runtime fact needed by the agent"},
            },
            "inspect_tensor_workload": {
                "purpose": "Ask the harness for manifest-derived workload shape, dtype, estimated bytes, IO pattern, and target contract summary.",
                "when_to_use": "Use before choosing layout, tiling, vectorization, reduction, or launch-overhead hypotheses.",
                "arguments": {"task_name": "optional task name", "depth": "basic", "question": "workload fact needed by the agent"},
            },
            "inspect_candidate_source": {
                "purpose": "Ask the harness for a lightweight source-code structure summary of the current candidate or parent candidate when code is available.",
                "when_to_use": "Use when you need to check whether the implementation actually uses Triton, masks, tl.load/tl.store, constexpr params, or torch fallback paths.",
                "arguments": {"candidate_id": "optional candidate id", "depth": "basic", "question": "source fact needed by the agent"},
            },
            "inspect_benchmark_stability": {
                "purpose": "Ask the harness for measurement reliability signals such as latency, baseline relation, coefficient of variation, and rebenchmark need.",
                "when_to_use": "Use before promoting, rejecting, or mutating a hypothesis when the result may be noisy.",
                "arguments": {"candidate_id": "optional candidate id", "depth": "basic", "question": "stability fact needed by the agent"},
            },
        },
        "harness_contract": {
            "harness_owns": [
                "interface validation",
                "correctness evaluation",
                "benchmark execution",
                "artifact storage",
                "timeout and rollback mechanics",
            ],
            "agent_owns": [
                "optimization hypothesis",
                "whether to reuse or invent a variation operator",
                "what evidence matters",
                "generation directive",
                "tile-fusion plan and rationale when tile_fusion_state is present",
                "when to request more resources or stop",
            ],
        },
        "instructions": {
            "do": [
                "choose one next action for this optimization episode",
                "center the episode on selected_hypothesis and write episode_reasoning before choosing or creating an operator",
                "state why you need each requested tool, or why no tool query is needed for this round",
                "interpret the latest observations instead of merely copying them",
                "name the current performance bottleneck hypothesis, such as launch overhead, memory traffic, indexing overhead, occupancy pressure, reduction strategy, or measurement noise",
                "explain why the selected or invented operator could improve that bottleneck",
                "define how the evaluator result will distinguish implementation failure from hypothesis failure and inconclusive measurement",
                "write agent_operator_proposal in your own words; do not choose from a fixed operator-action enum",
                "freely propose whether to reuse, mutate, combine, retire, measure, or invent operators when useful",
                "write a falsifiable hypothesis and concrete generator directive",
                "use prior outcomes and avoid repeating rejected or noisy paths",
                "use hypothesis_ledger to choose expand, prune, branch, mutate, abandon, or rebenchmark",
                "use operator_ledger to avoid retired or repeatedly rejected operators and to mutate promising ones",
                "when the provided basic_perception is not enough, choose inspect_performance or inspect_benchmark and request the specific inspection tools you need",
                "preserve task contracts; evaluator will judge correctness and performance",
                "obey language_boundary; it is part of the task contract, not a suggestion",
                "when tile_fusion_state is present, author generator_directive.fusion_plan and generator_directive.fusion_rationale yourself",
                "use fusion_rationale to explain why this shape, tile cut, layout, overlap schedule, and communication strategy fit the current bottleneck",
            ],
            "do_not": [
                "write code in this response",
                "claim benchmark success before evaluator evidence",
                "treat the provided operator catalog as complete",
                "ask the harness to decide the optimization idea for you",
                "ask the harness to invent the fusion strategy; the harness only validates and executes",
            ],
        },
    }
    prompt = (
        "You are the KernelOptimizationEpisodeAgent, the optimization brain inside a kernel benchmark harness.\n"
        "Return JSON only following the schema. Do not write code.\n"
        "The harness handles engineering mechanics; you own the kernel optimization reasoning. "
        "You may invent a bounded variation operator when useful, but it remains a hypothesis until benchmarked.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
    )
    try:
        raw = run_agent_schema(prompt, _episode_schema(), cwd=cwd, role="optimization_episode_agent")
        decision = _coerce_episode_decision(_as_dict(raw.get("episode_decision")), language=language)
        fusion_error = _validate_agent_fusion_directive(
            decision,
            task_family=task_family,
            language=language,
            generation_feedback=generation_feedback,
            agent_decision=agent_decision,
        )
        if fusion_error:
            return _tool_result(
                False,
                "optimization_episode_agent",
                {
                    "schema_version": OPTIMIZATION_EPISODE_AGENT_RESULT_SCHEMA_VERSION,
                    "episode_decision": decision,
                    "agent_runtime": get_last_runtime_metadata(),
                },
                error=fusion_error,
            )
        agent_thought = agent_thought_from_episode_decision(decision)
        payload = {
            "schema_version": OPTIMIZATION_EPISODE_AGENT_RESULT_SCHEMA_VERSION,
            "episode_decision": decision,
            "agent_runtime": get_last_runtime_metadata(),
        }
        if isinstance(agent_thought, dict):
            payload["agent_thought"] = agent_thought
        return _tool_result(
            True,
            "optimization_episode_agent",
            payload,
        )
    except AgentRuntimeError as exc:
        return _tool_result(
            False,
            "optimization_episode_agent",
            {
                "schema_version": OPTIMIZATION_EPISODE_AGENT_RESULT_SCHEMA_VERSION,
                "agent_runtime": dict(exc.metadata or {}),
            },
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "optimization_episode_agent", error=str(exc))
