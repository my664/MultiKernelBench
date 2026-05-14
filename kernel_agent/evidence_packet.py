from __future__ import annotations

from typing import Any

from copy import deepcopy

from kernel_agent.prompt_sanitization import strip_legacy_prompt_fields


EVIDENCE_PACKET_SCHEMA_VERSION = "generation_evidence_v1"
AGENT_CONTEXT_VIEW_SCHEMA_VERSION = "agent_context_view_v1"
_DEFAULT_TEXT_LIMIT = 1200
_CODE_TEXT_LIMIT = 4000
_LIST_LIMIT = 3
_LINEAGE_CANDIDATE_LIMIT = 6
_THOUGHT_LIST_LIMIT = 8
_HARNESS_FAILURE_STAGES = {
    "record_result",
    "record_attempt_result",
    "record_performance_result",
    "record_optimization_result",
}
_HARNESS_FAILURE_STATUSES = {"record_failed"}
_HARNESS_ERROR_TYPES = {"tool_error", "external_service", "harness_error", "bookkeeping_error"}


def _resource_payload_available(resource: Any) -> bool:
    if resource is None:
        return False
    if isinstance(resource, dict) and set(resource.keys()) <= {"error"}:
        return False
    return True


def _snapshot_payload(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(snapshot, dict) and isinstance(snapshot.get("payload"), dict):
        return snapshot["payload"]
    return {}


def _failure_summary(repair_feedback: Any) -> dict[str, Any] | None:
    if not isinstance(repair_feedback, dict):
        return None
    payload = repair_feedback.get("payload") if isinstance(repair_feedback.get("payload"), dict) else {}
    source = payload.get("record") if isinstance(payload.get("record"), dict) else payload
    if isinstance(source.get("failure_summary"), dict):
        return deepcopy(source["failure_summary"])

    status = source.get("status") or repair_feedback.get("status")
    error_message = (
        source.get("error_message")
        or source.get("failure_summary_text")
        or source.get("compile_info")
        or source.get("correctness_info")
        or repair_feedback.get("error")
    )
    if status is None and error_message is None:
        return None
    summary = {"status": status, "stage": repair_feedback.get("stage"), "error_message": error_message}
    if source.get("error_type"):
        summary["error_type"] = source.get("error_type")
    return summary


def _truncate_text(value: Any, limit: int = _DEFAULT_TEXT_LIMIT) -> str | None:
    if value is None:
        return None
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"...[truncated {len(text) - limit} chars]"


def _compact_dict(value: dict[str, Any], *, keys: tuple[str, ...], text_limit: int = _DEFAULT_TEXT_LIMIT) -> dict[str, Any]:
    compact = {}
    for key in keys:
        if key not in value:
            continue
        item = value.get(key)
        if isinstance(item, str):
            compact[key] = _truncate_text(item, text_limit)
        elif isinstance(item, (dict, list)):
            compact[key] = _compact_value(item, text_limit=text_limit)
        else:
            compact[key] = deepcopy(item)
    return compact


def _compact_value(value: Any, *, text_limit: int = _DEFAULT_TEXT_LIMIT, list_limit: int = _LIST_LIMIT, depth: int = 0) -> Any:
    if depth > 6:
        return "<max_depth_reached>"
    if isinstance(value, str):
        return _truncate_text(value, text_limit)
    if isinstance(value, list):
        compact_list = [
            _compact_value(item, text_limit=text_limit, list_limit=list_limit, depth=depth + 1)
            for item in value[:list_limit]
        ]
        if len(value) > list_limit:
            compact_list.append({"omitted_count": len(value) - list_limit})
        return compact_list
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if key in {"code", "candidate_code", "parent_candidate_code", "prompt", "response_content", "raw_log", "large_log", "body"}:
                compact[key] = _truncate_text(item, _CODE_TEXT_LIMIT if "code" in key else text_limit)
            else:
                compact[key] = _compact_value(item, text_limit=text_limit, list_limit=list_limit, depth=depth + 1)
        return compact
    return deepcopy(value)


def _compact_failure_summary(failure_summary: Any) -> dict[str, Any] | None:
    if not isinstance(failure_summary, dict):
        return None
    return _compact_dict(
        failure_summary,
        keys=(
            "status",
            "stage",
            "stage_reached",
            "error_type",
            "error_message",
            "failure_stage",
            "broken_invariant",
            "violated_contract",
            "likely_fix_direction",
        ),
    )


def _current_failure(packet: dict[str, Any]) -> dict[str, Any] | None:
    evaluation = packet.get("evaluation") if isinstance(packet.get("evaluation"), dict) else {}
    for source in (
        evaluation.get("failure_summary"),
        (evaluation.get("evaluation_payload") or {}).get("failure_summary")
        if isinstance(evaluation.get("evaluation_payload"), dict)
        else None,
        ((evaluation.get("evaluation_snapshot") or {}).get("payload") or {}).get("failure_summary")
        if isinstance(evaluation.get("evaluation_snapshot"), dict)
        else None,
    ):
        compact = _compact_failure_summary(source)
        if compact:
            return compact
    return None


def _is_harness_only_failure(failure: dict[str, Any] | None) -> bool:
    if not isinstance(failure, dict):
        return False
    stage = str(failure.get("stage") or failure.get("failure_stage") or "").strip()
    status = str(failure.get("status") or "").strip()
    error_type = str(failure.get("error_type") or "").strip()
    return (
        stage in _HARNESS_FAILURE_STAGES
        or status in _HARNESS_FAILURE_STATUSES
        or error_type in _HARNESS_ERROR_TYPES
    )


def _kernel_current_failure(packet: dict[str, Any]) -> dict[str, Any] | None:
    failure = _current_failure(packet)
    if _is_harness_only_failure(failure):
        return None
    return failure


def _harness_diagnostics(packet: dict[str, Any], raw_failure: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any]] = set()

    def add_diagnostic(*, stage: Any = None, status: Any = None, error_type: Any = None, error: Any = None) -> None:
        key = (stage, status, error)
        if key in seen:
            return
        seen.add(key)
        diagnostics.append(
            {
                "stage": stage,
                "status": status,
                "error_type": error_type,
                "error": _truncate_text(error),
                "kernel_mutation_target": False,
            }
        )

    if _is_harness_only_failure(raw_failure):
        add_diagnostic(
            stage=raw_failure.get("stage") or raw_failure.get("failure_stage"),
            status=raw_failure.get("status"),
            error_type=raw_failure.get("error_type"),
            error=raw_failure.get("error_message"),
        )

    evaluation = packet.get("evaluation") if isinstance(packet.get("evaluation"), dict) else {}
    for snapshot_key in ("record_snapshot",):
        snapshot = evaluation.get(snapshot_key)
        if not isinstance(snapshot, dict) or snapshot.get("ok") is not False:
            continue
        payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
        stage = snapshot.get("stage")
        status = snapshot.get("status") or payload.get("status")
        error_type = payload.get("error_type")
        if stage in _HARNESS_FAILURE_STAGES or status in _HARNESS_FAILURE_STATUSES or error_type in _HARNESS_ERROR_TYPES:
            add_diagnostic(stage=stage, status=status, error_type=error_type, error=snapshot.get("error"))

    agent_trace = packet.get("agent_trace") if isinstance(packet.get("agent_trace"), dict) else {}
    resource_execution = agent_trace.get("resource_execution") if isinstance(agent_trace.get("resource_execution"), dict) else {}
    for entry in resource_execution.get("entries") or []:
        if not isinstance(entry, dict) or entry.get("ok") is True:
            continue
        add_diagnostic(
            stage="resource_request",
            status=entry.get("status"),
            error_type=entry.get("failure_reason"),
            error=entry.get("error"),
        )

    return diagnostics


def _agent_decision(packet: dict[str, Any]) -> dict[str, Any]:
    agent_trace = packet.get("agent_trace") if isinstance(packet.get("agent_trace"), dict) else {}
    decision = agent_trace.get("agent_decision")
    return decision if isinstance(decision, dict) else {}


def _optimization_plan(packet: dict[str, Any]) -> dict[str, Any]:
    agent_trace = packet.get("agent_trace") if isinstance(packet.get("agent_trace"), dict) else {}
    plan = agent_trace.get("optimization_plan")
    return plan if isinstance(plan, dict) else {}


def _operator_application(packet: dict[str, Any]) -> dict[str, Any]:
    agent_trace = packet.get("agent_trace") if isinstance(packet.get("agent_trace"), dict) else {}
    application = agent_trace.get("operator_application")
    return application if isinstance(application, dict) else {}


def _selection_summary(packet: dict[str, Any]) -> dict[str, Any]:
    state = packet.get("state") if isinstance(packet.get("state"), dict) else {}
    summary = state.get("selection_summary")
    if isinstance(summary, dict):
        return summary
    candidate_summary = state.get("candidate_summary")
    return candidate_summary if isinstance(candidate_summary, dict) else {}


def _planner_selection_summary(packet: dict[str, Any]) -> dict[str, Any]:
    summary = _selection_summary(packet)
    return _compact_dict(
        summary,
        keys=(
            "best_candidate_id",
            "best_correct_candidate_id",
            "seed_candidate_ids",
            "correct_candidate_ids",
            "discarded_candidate_ids",
            "selection_reason",
        ),
    )


def _population_summary(packet: dict[str, Any]) -> dict[str, Any]:
    state = packet.get("state") if isinstance(packet.get("state"), dict) else {}
    summary = state.get("population_summary")
    if isinstance(summary, dict):
        return summary
    candidate_summary = state.get("candidate_summary")
    return candidate_summary if isinstance(candidate_summary, dict) else {}


def _planner_population_summary(packet: dict[str, Any]) -> dict[str, Any]:
    summary = _population_summary(packet)
    compact = _compact_dict(
        summary,
        keys=(
            "task_name",
            "task_family",
            "total_candidates",
            "has_correct_candidate",
            "best_candidate_id",
            "best_correct_candidate_id",
            "active_candidate_ids",
            "correct_candidate_ids",
            "failed_candidate_ids",
        ),
    )
    checkpoints = []
    for checkpoint in list(summary.get("correct_checkpoints") or [])[:_LIST_LIMIT]:
        if not isinstance(checkpoint, dict):
            continue
        checkpoints.append(
            _compact_dict(
                checkpoint,
                keys=(
                    "candidate_id",
                    "status",
                    "latency",
                    "baseline_latency",
                    "speedup",
                    "effective_bandwidth_gbps",
                    "generation_round",
                ),
            )
        )
    if checkpoints:
        compact["correct_checkpoints"] = checkpoints
    if isinstance(summary.get("correct_checkpoints"), list) and len(summary["correct_checkpoints"]) > _LIST_LIMIT:
        compact["correct_checkpoints_omitted_count"] = len(summary["correct_checkpoints"]) - _LIST_LIMIT
    lineage_state = summary.get("lineage_state")
    if isinstance(lineage_state, dict):
        compact_lineage = {
            "schema_version": lineage_state.get("schema_version"),
            "best_to_continue_candidate_id": lineage_state.get("best_to_continue_candidate_id"),
            "transition_summary": _compact_value(lineage_state.get("transition_summary") or {}),
            "candidates": {},
        }
        candidates = lineage_state.get("candidates") if isinstance(lineage_state.get("candidates"), dict) else {}
        interesting_states = {
            "active_frontier",
            "excluded_branch_root",
            "excluded_descendant",
            "held_for_rebenchmark",
            "promoted",
            "rejected_branch_root",
        }
        for candidate_id, candidate_state in candidates.items():
            if not isinstance(candidate_state, dict):
                continue
            if candidate_state.get("lineage_state") not in interesting_states:
                continue
            compact_lineage["candidates"][candidate_id] = _compact_dict(
                candidate_state,
                keys=(
                    "candidate_id",
                    "parent_candidate_id",
                    "lineage_state",
                    "correctness_state",
                    "is_active",
                    "is_seed",
                    "blocked_by_candidate_id",
                    "promotion_evidence_state",
                    "promotion_ready",
                    "promotion_blockers",
                    "baseline_claim_ready",
                    "paired_stable_relative_measurement_ready",
                    "paired_stable_relative_improved",
                    "relative_speedup_mean",
                    "pairwise_win_rate",
                    "promotion_evidence_event_count",
                    "paired_improved_count",
                    "paired_rejected_count",
                    "paired_unconfirmed_count",
                    "baseline_claim_ready_count",
                    "promotion_contradiction_reasons",
                    "latest_rebenchmark_iteration",
                    "candidate_latency_mean",
                    "historical_parent_candidate_id",
                    "historical_parent_latency_mean",
                ),
            )
            if len(compact_lineage["candidates"]) >= _LINEAGE_CANDIDATE_LIMIT:
                break
        compact["lineage_state"] = compact_lineage
    optimization_state_machine = summary.get("optimization_state_machine")
    if isinstance(optimization_state_machine, dict):
        compact["optimization_state_machine"] = _compact_dict(
            optimization_state_machine,
            keys=(
                "schema_version",
                "state_domains",
                "population_state",
                "continuation_state",
                "benchmark_gate_state",
                "agent_loop_state",
                "resource_request_state",
                "best_to_continue_candidate_id",
                "unsafe_candidate_ids",
                "candidate_lineage_state_counts",
                "promotion_state_counts",
                "transition_guards",
            ),
        )
    return compact


def _tile_fusion_state(packet: dict[str, Any]) -> dict[str, Any]:
    state = packet.get("state") if isinstance(packet.get("state"), dict) else {}
    value = state.get("tile_fusion_state")
    if isinstance(value, dict):
        return _compact_value(value)
    summary = _population_summary(packet)
    value = summary.get("tile_fusion_state") if isinstance(summary, dict) else None
    if isinstance(value, dict):
        return _compact_value(value)
    return {}


def _safe_baseline_candidate_id(packet: dict[str, Any]) -> Any:
    operator_application = _operator_application(packet)
    optimization_plan = _optimization_plan(packet)
    selection_summary = _selection_summary(packet)
    population_summary = _population_summary(packet)
    return (
        operator_application.get("baseline_candidate_id")
        or optimization_plan.get("baseline_candidate_id")
        or optimization_plan.get("rollback_candidate_id")
        or selection_summary.get("best_correct_candidate_id")
        or population_summary.get("best_correct_candidate_id")
    )


def _target_candidate_ids(packet: dict[str, Any]) -> list[Any]:
    operator_application = _operator_application(packet)
    decision = _agent_decision(packet)
    for value in (
        operator_application.get("target_candidate_ids"),
        decision.get("target_candidate_ids"),
        decision.get("seed_candidate_ids"),
        _selection_summary(packet).get("seed_candidate_ids"),
    ):
        if isinstance(value, list):
            return list(value)
    return []


def _operator_id(packet: dict[str, Any]) -> Any:
    agent_trace = packet.get("agent_trace") if isinstance(packet.get("agent_trace"), dict) else {}
    operator_application = _operator_application(packet)
    optimization_plan = _optimization_plan(packet)
    decision = _agent_decision(packet)
    return (
        agent_trace.get("variation_operator_id")
        or operator_application.get("operator_id")
        or optimization_plan.get("variation_operator_id")
        or decision.get("variation_operator_id")
    )


def _required_interface(packet: dict[str, Any]) -> Any:
    contracts = packet.get("contracts") if isinstance(packet.get("contracts"), dict) else {}
    manifest = contracts.get("manifest") if isinstance(contracts.get("manifest"), dict) else {}
    return (
        contracts.get("required_interface")
        or manifest.get("required_interface")
        or manifest.get("candidate_eval_target")
        or manifest.get("candidate_interface")
        or "ModelNew"
    )


def _reference_interface(packet: dict[str, Any]) -> Any:
    contracts = packet.get("contracts") if isinstance(packet.get("contracts"), dict) else {}
    manifest = contracts.get("manifest") if isinstance(contracts.get("manifest"), dict) else {}
    baseline = manifest.get("baseline") if isinstance(manifest.get("baseline"), dict) else {}
    return contracts.get("reference_interface") or manifest.get("reference_interface") or baseline.get("eval_target")


def _target_contract(packet: dict[str, Any]) -> dict[str, Any]:
    contracts = packet.get("contracts") if isinstance(packet.get("contracts"), dict) else {}
    manifest = contracts.get("manifest") if isinstance(contracts.get("manifest"), dict) else {}
    for value in (
        contracts.get("target_contract"),
        manifest.get("target_contract"),
        (contracts.get("retrieved_manifest") or {}).get("target_contract")
        if isinstance(contracts.get("retrieved_manifest"), dict)
        else None,
    ):
        if isinstance(value, dict):
            return value
    return {}


def _contract_summary(packet: dict[str, Any]) -> dict[str, Any]:
    contracts = packet.get("contracts") if isinstance(packet.get("contracts"), dict) else {}
    manifest = contracts.get("manifest") if isinstance(contracts.get("manifest"), dict) else {}
    summary = _compact_dict(
        manifest,
        keys=(
            "task_name",
            "category",
            "tier",
            "input_shapes",
            "dtype",
            "init_args",
            "tolerance",
            "benchmark_protocol",
            "performance_hints",
            "allowed_libs",
            "disallowed_patterns",
        ),
    )
    required_interface = _required_interface(packet)
    if required_interface is not None:
        summary["required_interface"] = required_interface
    reference_interface = _reference_interface(packet)
    if reference_interface is not None:
        summary["reference_interface"] = reference_interface
    target_contract = _target_contract(packet)
    if target_contract:
        summary["target_contract"] = _compact_value(target_contract)
    if contracts.get("retrieved_manifest") is not None:
        summary["has_retrieved_manifest"] = True
    return summary


def _experience_summary(packet: dict[str, Any]) -> dict[str, Any]:
    experience = packet.get("experience") if isinstance(packet.get("experience"), dict) else {}
    retrieved = experience.get("retrieved") if isinstance(experience.get("retrieved"), dict) else {}
    summary = {}
    field_keys = {
        "raw_attempts": ("attempt_id", "candidate_id", "status", "error_type", "next_action", "strategy", "failure_summary"),
        "performance_records": ("candidate_id", "status", "latency", "baseline_latency", "speedup", "effective_bandwidth_gbps"),
        "failure_analyses": ("attempt_id", "candidate_id", "status", "error_type", "error_message", "failure_stage", "likely_fix_direction"),
        "successes": ("candidate_id", "status", "performance"),
        "failures": ("candidate_id", "status", "error_type", "error_message", "failure_summary"),
        "lessons": ("lesson", "applies_to", "avoid_when", "confidence"),
        "optimizations": ("candidate_id", "baseline_candidate_id", "primary_metric", "accepted", "improved", "rejection_reason"),
            "optimization_lessons": (
                "lesson",
                "applies_to",
                "avoid_when",
                "avoid_repeating",
                "confidence",
                "operator_id",
                "search_hypothesis_outcome",
                "rejection_reason",
                "recommended_next_operator",
                "suspected_bottleneck",
            ),
        "memory_reading_report": (
            "memory_question",
            "accepted_lessons",
            "rejected_lessons",
            "recommended_direction",
            "avoid_repeating",
            "open_questions",
            "next_action_hint",
        ),
        "memory_action_decision": ("action", "reason", "memory_question", "query"),
        "memory_resource_handoff": ("next_stage", "ready_for_generation", "reason", "required_context"),
        "generator_preflight_report": (
            "resource_question",
            "accepted_lessons",
            "rejected_lessons",
            "recommended_direction",
            "avoid_repeating",
            "open_questions",
            "next_action_hint",
            "handoff",
        ),
        "generator_preflight_action_decision": ("action", "reason", "resource_question", "query"),
        "generator_resource_handoff": ("next_stage", "ready_for_generation", "reason", "required_context"),
    }
    for field, keys in field_keys.items():
        values = retrieved.get(field)
        if isinstance(values, dict):
            summary[field] = _compact_dict(values, keys=keys)
            continue
        if not isinstance(values, list):
            continue
        summary[field] = [
            _compact_dict(item, keys=keys) if isinstance(item, dict) else _compact_value(item)
            for item in values[:_LIST_LIMIT]
        ]
        if len(values) > _LIST_LIMIT:
            summary[f"{field}_omitted_count"] = len(values) - _LIST_LIMIT
    if isinstance(retrieved.get("queries"), list):
        summary["queries"] = _compact_value(retrieved["queries"])
    return summary


def _knowledge_summary(packet: dict[str, Any]) -> dict[str, Any]:
    knowledge = packet.get("knowledge") if isinstance(packet.get("knowledge"), dict) else {}
    retrieved = knowledge.get("retrieved") if isinstance(knowledge.get("retrieved"), dict) else {}
    summary = {}
    if isinstance(retrieved.get("task_reference"), dict):
        summary["task_reference"] = _compact_dict(
            retrieved["task_reference"],
            keys=("task_name", "category", "language", "query"),
        )
    if isinstance(retrieved.get("entries"), list):
        summary["entries"] = [
            _compact_dict(entry, keys=("title", "summary", "source", "tags", "task_family", "language"))
            if isinstance(entry, dict)
            else _compact_value(entry)
            for entry in retrieved["entries"][:_LIST_LIMIT]
        ]
        if len(retrieved["entries"]) > _LIST_LIMIT:
            summary["entries_omitted_count"] = len(retrieved["entries"]) - _LIST_LIMIT
    if isinstance(retrieved.get("primitive_catalog"), dict):
        primitive_catalog = retrieved["primitive_catalog"]
        summary["primitive_catalog"] = {
            "queries": _compact_value(primitive_catalog.get("queries", [])),
            "primitives": [
                _compact_dict(
                    primitive,
                    keys=("primitive_id", "name", "summary", "semantics", "constraints", "optimization_notes"),
                )
                for primitive in list(primitive_catalog.get("primitives") or [])[:_LIST_LIMIT]
                if isinstance(primitive, dict)
            ],
        }
    if isinstance(retrieved.get("generator_preflight_report"), dict):
        summary["generator_preflight_report"] = _compact_dict(
            retrieved["generator_preflight_report"],
            keys=(
                "resource_question",
                "recommended_direction",
                "avoid_repeating",
                "open_questions",
                "next_action_hint",
                "handoff",
            ),
        )
    if isinstance(retrieved.get("generator_resource_handoff"), dict):
        summary["generator_resource_handoff"] = _compact_dict(
            retrieved["generator_resource_handoff"],
            keys=("next_stage", "ready_for_generation", "reason", "required_context"),
        )
    return summary


def _evaluation_summary(packet: dict[str, Any]) -> dict[str, Any]:
    evaluation = packet.get("evaluation") if isinstance(packet.get("evaluation"), dict) else {}
    summary = {}
    failure = _current_failure(packet)
    if failure:
        summary["failure_summary"] = failure
    evaluation_payload = evaluation.get("evaluation_payload") if isinstance(evaluation.get("evaluation_payload"), dict) else {}
    for key in ("status", "compiled", "precheck", "correctness", "benchmark", "performance"):
        if key in evaluation_payload:
            summary[key] = _compact_value(evaluation_payload[key])
    for snapshot_key in ("candidate_snapshot", "evaluation_snapshot", "record_snapshot"):
        snapshot = evaluation.get(snapshot_key)
        if not isinstance(snapshot, dict):
            continue
        payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
        summary[snapshot_key] = {
            "ok": snapshot.get("ok"),
            "stage": snapshot.get("stage"),
            "status": snapshot.get("status") or payload.get("status"),
            "error": _truncate_text(snapshot.get("error")),
        }
    return summary


def _agent_trace_summary(packet: dict[str, Any]) -> dict[str, Any]:
    agent_trace = packet.get("agent_trace") if isinstance(packet.get("agent_trace"), dict) else {}
    summary = {}
    for key in (
        "critic_feedback",
        "agent_decision",
        "optimization_plan",
        "optimization_feedback",
        "performance_profile",
        "basic_perception",
        "recent_basic_perceptions",
        "performance_observations",
        "third_layer_observations",
        "resource_execution",
        "operator_application",
        "variation_operator",
        "search_hypotheses",
        "optimization_hypothesis",
        "hypothesis_ledger",
        "operator_ledger",
        "critic_thought_action",
        "generator_plan",
        "generator_thought_action",
        "tile_fusion_state",
        "thoughts",
    ):
        if key in agent_trace:
            if key == "thoughts" and isinstance(agent_trace[key], list):
                summary[key] = _compact_value(agent_trace[key][-_THOUGHT_LIST_LIMIT:], list_limit=_THOUGHT_LIST_LIMIT)
            else:
                summary[key] = _compact_value(agent_trace[key])
    return summary


def build_agent_context_view(role: str, *, evidence_packet: dict[str, Any] | None = None) -> dict[str, Any]:
    packet = evidence_packet if isinstance(evidence_packet, dict) else {}
    task = packet.get("task") if isinstance(packet.get("task"), dict) else {}
    decision = _agent_decision(packet)
    optimization_plan = _optimization_plan(packet)
    action = decision.get("next_action") or optimization_plan.get("next_action") or (packet.get("agent_trace") or {}).get("critic_feedback", {}).get("next_action") if isinstance(packet.get("agent_trace"), dict) else None
    raw_current_failure = _current_failure(packet)
    current_failure = None if _is_harness_only_failure(raw_current_failure) else raw_current_failure
    harness_diagnostics = _harness_diagnostics(packet, raw_current_failure)
    state = packet.get("state") if isinstance(packet.get("state"), dict) else {}
    target_contract = _target_contract(packet)
    target = target_contract.get("target") if isinstance(target_contract.get("target"), dict) else {}
    reference = target_contract.get("reference") if isinstance(target_contract.get("reference"), dict) else {}
    boundary = target_contract.get("boundary") if isinstance(target_contract.get("boundary"), dict) else {}

    must_read = {
        "task_name": task.get("task_name"),
        "task_family": task.get("task_family"),
        "action": action,
        "objective": optimization_plan.get("objective") or optimization_plan.get("primary_metric"),
        "language": task.get("language"),
        "tier": task.get("tier"),
        "required_interface": _required_interface(packet),
        "current_failure": current_failure,
        "harness_diagnostics": harness_diagnostics,
        "target_candidate_ids": _target_candidate_ids(packet),
        "safe_baseline_candidate_id": _safe_baseline_candidate_id(packet),
        "operator_id": _operator_id(packet),
        "target_granularity": target.get("granularity"),
        "reference_expression": reference.get("expression"),
        "expected_outputs": _compact_value(boundary.get("outputs") or []),
    }
    tile_fusion_state = _tile_fusion_state(packet)
    if tile_fusion_state:
        focus_candidate = tile_fusion_state.get("focus_candidate") if isinstance(tile_fusion_state.get("focus_candidate"), dict) else {}
        must_read["tile_fusion_focus"] = {
            "focus_candidate_id": tile_fusion_state.get("focus_candidate_id"),
            "safe_baseline_candidate_id": tile_fusion_state.get("safe_baseline_candidate_id"),
            "target_candidate_ids": tile_fusion_state.get("target_candidate_ids"),
            "active_candidate_ids": tile_fusion_state.get("active_candidate_ids"),
            "focus_lifecycle_stage": focus_candidate.get("lifecycle_stage"),
        }

    role_key = str(role or "unknown").strip().lower() or "unknown"
    contract_summary = _contract_summary(packet)
    evaluation_summary = _evaluation_summary(packet)
    population_summary = _compact_value(_population_summary(packet))
    selection_summary = _compact_value(_selection_summary(packet))
    agent_trace_summary = _agent_trace_summary(packet)

    if role_key == "critic":
        role_payload = {
            "evaluation_summary": evaluation_summary,
            "candidate_summary": _compact_value(state.get("candidate_summary") or {}),
            "tile_fusion_state": tile_fusion_state,
            "agent_trace_summary": agent_trace_summary,
        }
    elif role_key == "planner":
        planner_selection_summary = _planner_selection_summary(packet)
        planner_population_summary = _planner_population_summary(packet)
        role_payload = {
            "critic_feedback": _compact_value((packet.get("agent_trace") or {}).get("critic_feedback", {}) if isinstance(packet.get("agent_trace"), dict) else {}),
            "selection_summary": planner_selection_summary,
            "population_summary": planner_population_summary,
            "tile_fusion_state": tile_fusion_state,
            "experience_summary": _experience_summary(packet),
            "agent_thoughts": agent_trace_summary.get("thoughts") or [],
            "hypothesis_ledger": agent_trace_summary.get("hypothesis_ledger"),
            "operator_ledger": agent_trace_summary.get("operator_ledger"),
            "optimization_state": {
                "safe_baseline_candidate_id": must_read.get("safe_baseline_candidate_id"),
                "target_candidate_ids": must_read.get("target_candidate_ids"),
                "operator_id": must_read.get("operator_id"),
            },
            "performance_profile": agent_trace_summary.get("performance_profile"),
            "basic_perception": agent_trace_summary.get("basic_perception"),
            "recent_basic_perceptions": agent_trace_summary.get("recent_basic_perceptions"),
            "performance_observations": agent_trace_summary.get("performance_observations"),
            "third_layer_observations": agent_trace_summary.get("third_layer_observations"),
            "resource_execution": agent_trace_summary.get("resource_execution"),
        }
    elif role_key == "generator":
        role_payload = {
            "contract_summary": contract_summary,
            "parent_candidate_code": _truncate_text(state.get("candidate_code"), _CODE_TEXT_LIMIT),
            "exact_failure": current_failure,
            "knowledge_summary": _knowledge_summary(packet),
            "experience_summary": _experience_summary(packet),
            "state_summary": {
                "candidate_summary": _compact_value(state.get("candidate_summary") or {}),
                "selection_summary": selection_summary,
                "safe_baseline_candidate_id": must_read.get("safe_baseline_candidate_id"),
            },
            "tile_fusion_state": tile_fusion_state,
            "evaluation_summary": evaluation_summary,
            "agent_thoughts": agent_trace_summary.get("thoughts") or [],
            "search_hypotheses": agent_trace_summary.get("search_hypotheses"),
            "optimization_hypothesis": agent_trace_summary.get("optimization_hypothesis"),
            "hypothesis_ledger": agent_trace_summary.get("hypothesis_ledger"),
            "operator_ledger": agent_trace_summary.get("operator_ledger"),
            "generator_plan": agent_trace_summary.get("generator_plan"),
            "generator_thought_action": agent_trace_summary.get("generator_thought_action"),
            "operator_application": _compact_value(_operator_application(packet)),
            "optimization_plan": _compact_value(optimization_plan),
            "performance_profile": agent_trace_summary.get("performance_profile"),
            "basic_perception": agent_trace_summary.get("basic_perception"),
            "recent_basic_perceptions": agent_trace_summary.get("recent_basic_perceptions"),
            "performance_observations": agent_trace_summary.get("performance_observations"),
            "third_layer_observations": agent_trace_summary.get("third_layer_observations"),
        }
    else:
        role_payload = {
            "contract_summary": contract_summary,
            "evaluation_summary": evaluation_summary,
            "state_summary": _compact_value(state),
            "agent_trace_summary": agent_trace_summary,
        }

    return {
        "schema_version": AGENT_CONTEXT_VIEW_SCHEMA_VERSION,
        "role": role_key,
        "must_read": must_read,
        "role_view": {role_key: role_payload},
        "evidence_refs": {
            "evidence_packet": {
                "schema_version": packet.get("schema_version"),
                "ref_type": "full_evidence_omitted_from_prompt",
                "available_sections": [
                    key
                    for key in ("task", "contracts", "knowledge", "experience", "state", "evaluation", "agent_trace")
                    if key in packet
                ],
            }
        },
        "context_budget": {
            "text_limit": _DEFAULT_TEXT_LIMIT,
            "code_text_limit": _CODE_TEXT_LIMIT,
            "list_limit": _LIST_LIMIT,
        },
    }


def build_evidence_packet(
    *,
    task_context: dict[str, Any] | None = None,
    repair_feedback: Any = None,
    repair_policy: dict[str, Any] | None = None,
    retrieved_knowledge: dict[str, Any] | None = None,
    retrieved_experience: dict[str, Any] | None = None,
    retrieved_primitive_catalog: dict[str, Any] | None = None,
    retrieved_manifest: dict[str, Any] | None = None,
    retrieval_plan: dict[str, Any] | None = None,
    agent_trajectory: dict[str, Any] | None = None,
    candidate_snapshot: dict[str, Any] | None = None,
    evaluation_snapshot: dict[str, Any] | None = None,
    record_snapshot: dict[str, Any] | None = None,
    candidate_summary: dict[str, Any] | None = None,
    critic_feedback: dict[str, Any] | None = None,
    agent_decision: dict[str, Any] | None = None,
    optimization_plan: dict[str, Any] | None = None,
    optimization_feedback: dict[str, Any] | None = None,
    hypothesis_ledger: dict[str, Any] | None = None,
    operator_ledger: dict[str, Any] | None = None,
    basic_perception: dict[str, Any] | None = None,
    recent_basic_perceptions: list[dict[str, Any]] | None = None,
    population_summary: dict[str, Any] | None = None,
    selection_summary: dict[str, Any] | None = None,
    tile_fusion_state: dict[str, Any] | None = None,
    thoughts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task_context = task_context if isinstance(task_context, dict) else {}
    repair_policy = strip_legacy_prompt_fields(repair_policy) if isinstance(repair_policy, dict) else {}
    context_resources = task_context.get("context_resources") or task_context.get("resource_manifest") or {}

    contracts = task_context.get("contracts") or task_context.get("contract") or {}
    if not contracts and _resource_payload_available(task_context.get("manifest")):
        contracts = {"manifest": task_context.get("manifest")}
    if retrieved_manifest is not None:
        contracts = dict(deepcopy(contracts))
        contracts["retrieved_manifest"] = deepcopy(retrieved_manifest)

    task = {
        key: deepcopy(task_context[key])
        for key in ("stage", "task_name", "task_family", "language", "tier", "fusion_goal", "fusion_profile")
        if key in task_context
    }

    knowledge_retrieved = deepcopy(retrieved_knowledge) if retrieved_knowledge is not None else {}
    if retrieved_primitive_catalog is not None:
        knowledge_retrieved["primitive_catalog"] = deepcopy(retrieved_primitive_catalog)

    evaluation = {}
    failure_summary = _failure_summary(repair_feedback) or task_context.get("failure_context")
    if failure_summary is not None:
        evaluation["failure_summary"] = deepcopy(failure_summary)
    if repair_feedback is not None:
        evaluation["last_feedback"] = deepcopy(repair_feedback)
    if candidate_snapshot is not None:
        evaluation["candidate_snapshot"] = deepcopy(candidate_snapshot)
    if evaluation_snapshot is not None:
        evaluation["evaluation_snapshot"] = deepcopy(evaluation_snapshot)
    if record_snapshot is not None:
        evaluation["record_snapshot"] = deepcopy(record_snapshot)
    if _snapshot_payload(evaluation_snapshot):
        evaluation["evaluation_payload"] = deepcopy(_snapshot_payload(evaluation_snapshot))

    state = {"available_resources": deepcopy((context_resources or {}).get("state") or {})}
    effective_candidate_summary = candidate_summary if candidate_summary is not None else task_context.get("candidate_summary")
    if effective_candidate_summary is not None:
        state["candidate_summary"] = deepcopy(effective_candidate_summary)
    if task_context.get("candidate_code") is not None:
        state["candidate_code"] = task_context.get("candidate_code")
    if population_summary is not None:
        state["population_summary"] = deepcopy(population_summary)
    if selection_summary is not None:
        state["selection_summary"] = deepcopy(selection_summary)
    effective_tile_fusion_state = tile_fusion_state
    if effective_tile_fusion_state is None and isinstance(population_summary, dict):
        candidate_tile_fusion_state = population_summary.get("tile_fusion_state")
        if isinstance(candidate_tile_fusion_state, dict):
            effective_tile_fusion_state = candidate_tile_fusion_state
    if effective_tile_fusion_state is not None:
        state["tile_fusion_state"] = deepcopy(effective_tile_fusion_state)

    agent_trace = {}
    if retrieval_plan and isinstance(retrieval_plan, dict) and retrieval_plan.get("payload"):
        agent_trace["retrieval_plan"] = deepcopy(retrieval_plan["payload"])
    if retrieval_plan and isinstance(retrieval_plan, dict) and isinstance(retrieval_plan.get("resource_execution"), dict):
        agent_trace["resource_execution"] = deepcopy(retrieval_plan["resource_execution"])
    if repair_policy:
        agent_trace["repair_policy"] = repair_policy
    if agent_trajectory:
        agent_trace["trajectory"] = deepcopy(agent_trajectory)
    if isinstance(thoughts, list) and thoughts:
        agent_trace["thoughts"] = _compact_value(thoughts[-_THOUGHT_LIST_LIMIT:], list_limit=_THOUGHT_LIST_LIMIT)
    if critic_feedback is not None:
        agent_trace["critic_feedback"] = deepcopy(critic_feedback)
    if agent_decision is not None:
        agent_trace["agent_decision"] = strip_legacy_prompt_fields(agent_decision)
        if isinstance(agent_decision.get("operator_application"), dict):
            agent_trace["operator_application"] = deepcopy(agent_decision["operator_application"])
        if isinstance(agent_decision.get("variation_operator"), dict):
            agent_trace["variation_operator"] = deepcopy(agent_decision["variation_operator"])
        if agent_decision.get("variation_operator_id") is not None:
            agent_trace["variation_operator_id"] = deepcopy(agent_decision.get("variation_operator_id"))
    effective_optimization_plan = optimization_plan
    if effective_optimization_plan is None and isinstance(agent_decision, dict):
        effective_optimization_plan = agent_decision.get("optimization_plan")
    if effective_optimization_plan is not None:
        agent_trace["optimization_plan"] = deepcopy(effective_optimization_plan)
        if isinstance(effective_optimization_plan.get("performance_profile"), dict):
            agent_trace["performance_profile"] = deepcopy(effective_optimization_plan["performance_profile"])
        if isinstance(effective_optimization_plan.get("operator_application"), dict):
            agent_trace["operator_application"] = deepcopy(effective_optimization_plan["operator_application"])
        if isinstance(effective_optimization_plan.get("variation_operator"), dict):
            agent_trace["variation_operator"] = deepcopy(effective_optimization_plan["variation_operator"])
        if effective_optimization_plan.get("variation_operator_id") is not None:
            agent_trace["variation_operator_id"] = deepcopy(effective_optimization_plan.get("variation_operator_id"))
    if optimization_feedback is not None:
        agent_trace["optimization_feedback"] = deepcopy(optimization_feedback)
        if isinstance(optimization_feedback, dict) and isinstance(optimization_feedback.get("performance_profile"), dict):
            agent_trace["performance_profile"] = deepcopy(optimization_feedback["performance_profile"])
        if isinstance(optimization_feedback, dict) and isinstance(optimization_feedback.get("basic_perception"), dict):
            agent_trace["basic_perception"] = deepcopy(optimization_feedback["basic_perception"])
    if basic_perception is not None:
        agent_trace["basic_perception"] = deepcopy(basic_perception)
    if recent_basic_perceptions:
        agent_trace["recent_basic_perceptions"] = _compact_value(
            list(recent_basic_perceptions)[-_LIST_LIMIT:],
            list_limit=_LIST_LIMIT,
        )
    if effective_tile_fusion_state is not None:
        agent_trace["tile_fusion_state"] = _compact_value(effective_tile_fusion_state)
    if hypothesis_ledger is not None:
        agent_trace["hypothesis_ledger"] = deepcopy(hypothesis_ledger)
    if operator_ledger is not None:
        agent_trace["operator_ledger"] = deepcopy(operator_ledger)

    return {
        "schema_version": EVIDENCE_PACKET_SCHEMA_VERSION,
        "task": task,
        "contracts": deepcopy(contracts),
        "knowledge": {
            "available_resources": deepcopy((context_resources or {}).get("knowledge") or {}),
            "retrieved": knowledge_retrieved,
        },
        "experience": {
            "available_resources": deepcopy((context_resources or {}).get("experience") or {}),
            "retrieved": deepcopy(retrieved_experience) if retrieved_experience is not None else {},
        },
        "state": state,
        "evaluation": evaluation,
        "agent_trace": agent_trace,
    }
