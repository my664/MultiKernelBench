from __future__ import annotations

import os
import platform
import re
import shutil
import signal
import subprocess
from copy import deepcopy
from typing import Any, Callable

from kernel_agent.agent_trajectory import build_agent_trajectory
from kernel_agent.candidate_export import build_bench_candidate_results, build_lineage_manifest
from kernel_agent.candidate_store import CandidateStore
from kernel_agent.basic_perception import build_basic_perception
from kernel_agent.llm_executor import is_llm_model
from kernel_agent.critic import analyze_round_outcome
from kernel_agent.critic_thought_agent import (
    critic_thought_action_from_result,
    run_critic_thought_agent,
)
from kernel_agent.evidence_packet import build_evidence_packet
from kernel_agent.evolution_policy import plan_population_step
from kernel_agent.generator_plan_agent import generator_plan_from_result, run_generator_plan_agent
from kernel_agent.generator_thought_agent import (
    generator_thought_action_from_result,
    run_generator_thought_agent,
)
from kernel_agent.knowledge_store import query_knowledge
from kernel_agent.memory_reader import run_memory_reading_session
from kernel_agent.optimization_reflection import build_optimization_reflection
from kernel_agent.optimization_explorer_agent import search_hypotheses_from_result, run_optimization_explorer_agent
from kernel_agent.optimization_episode_agent import episode_decision_from_result, run_optimization_episode_agent
from kernel_agent.optimization_hypothesis import attach_optimization_hypothesis_to_feedback, build_hypothesis_ledger
from kernel_agent.operator_action import operator_action_from_episode_decision
from kernel_agent.operator_ledger import build_operator_ledger
from kernel_agent.optimization_protocol import build_optimization_feedback
from kernel_agent.planner import plan_initial_round, plan_next_round
from kernel_agent.population_view import PopulationView
from kernel_agent.population_update_policy import update_population_state
from kernel_agent.prompt_sanitization import strip_legacy_prompt_fields
from kernel_agent.resource_search_session import resource_action_schema, run_resource_search_session
from kernel_agent.reflection_lesson_agent import merge_reflection_lesson, run_reflection_lesson_agent
from kernel_agent.run_state import clone_state_payload, load_run_state, save_run_state
from kernel_agent.selection_policy import select_best_candidate, select_best_correct_candidate, select_seed_candidates
from kernel_agent.search_hypothesis_outcome import build_search_hypothesis_outcome
from kernel_agent.schemas import PlanDecision, ToolResult
from kernel_agent.task_context import build_initial_context, build_repair_context
from kernel_agent.tools import evaluate_candidate, generate_candidate, query_experience, query_primitive_catalog, read_manifest, read_reference, record_attempt_result, record_failure_analysis_result, record_optimization_result, record_performance_result, record_result
from kernel_agent.variation_operators import normalize_operator_application, select_default_variation_operator_id
from dataset import dataset


def _task_family_for_op(task_name):
    category = dataset.get(task_name, {}).get("category")
    if category:
        return category
    if not task_name:
        return "unknown"
    return str(task_name).split("_", 1)[0] or "unknown"


def _unwrap_payload(tool_result):
    if hasattr(tool_result, "payload") and isinstance(tool_result.payload, dict):
        return tool_result.payload
    return {}


RESOURCE_EXECUTION_SCHEMA_VERSION = "resource_execution_v1"
TILE_FUSION_AGENT_STATE_SCHEMA_VERSION = "tile_fusion_agent_state_v1"
EXTERNAL_SERVICE_ERROR_MARKERS = (
    "403 forbidden",
    "401 unauthorized",
    "unexpected status 403",
    "unexpected status 401",
    "/v1/responses",
    "cf-ray",
    "cannot start a transaction within a transaction",
    "agent runtime timed out",
    "agent runtime completed but did not produce an output message",
)


def _sanitize_repair_policy(repair_policy):
    if not isinstance(repair_policy, dict):
        return {}
    return strip_legacy_prompt_fields(repair_policy)


def _normalize_agent_operator_fields(agent_decision):
    if not isinstance(agent_decision, dict):
        return agent_decision

    decision = strip_legacy_prompt_fields(agent_decision)
    next_action = str(decision.get("next_action") or "").strip()
    if not next_action:
        return decision
    if next_action in {"optimize", "rewrite"}:
        decision["use_episode_agent"] = True
        for key in ("variation_operator_id", "operator_params", "variation_operator", "operator_application"):
            decision.pop(key, None)
        optimization_plan = decision.get("optimization_plan")
        if isinstance(optimization_plan, dict):
            for key in ("variation_operator_id", "operator_params", "variation_operator", "operator_application"):
                optimization_plan.pop(key, None)
        return decision

    task_context = decision.get("task_context") if isinstance(decision.get("task_context"), dict) else {}
    optimization_plan = decision.get("optimization_plan") if isinstance(decision.get("optimization_plan"), dict) else {}
    task_name = decision.get("task_name") or task_context.get("task_name") or optimization_plan.get("task_name")
    task_family = decision.get("task_family") or task_context.get("task_family")
    language = decision.get("language") or task_context.get("language")
    strategy = decision.get("strategy")
    error_type = decision.get("error_type")
    target_candidate_ids = list(decision.get("seed_candidate_ids") or decision.get("target_candidate_ids") or [])
    parent_candidate_id = decision.get("parent_candidate_id") or (target_candidate_ids[0] if target_candidate_ids else None)
    baseline_candidate_id = (
        decision.get("rollback_candidate_id")
        or decision.get("baseline_candidate_id")
        or (decision.get("optimization_plan") or {}).get("baseline_candidate_id")
    )
    operator_application = decision.get("operator_application") if isinstance(decision.get("operator_application"), dict) else None

    if operator_application is None and next_action == "stop":
        return decision

    if operator_application is None:
        operator_application = normalize_operator_application(
            None,
            operator_id=decision.get("variation_operator_id")
            or select_default_variation_operator_id(
                next_action=next_action,
                task_name=task_name,
                task_family=task_family,
                language=language,
                strategy=strategy,
                error_type=error_type,
            ),
            next_action=next_action,
            task_family=task_family,
            language=language,
            strategy=strategy,
            error_type=error_type,
            target_candidate_ids=target_candidate_ids,
            parent_candidate_id=parent_candidate_id,
            baseline_candidate_id=baseline_candidate_id,
            operator_params=decision.get("operator_params") if isinstance(decision.get("operator_params"), dict) else None,
        )
    else:
        operator_application = normalize_operator_application(
            operator_application,
            operator_id=decision.get("variation_operator_id"),
            next_action=next_action,
            task_name=task_name,
            task_family=task_family,
            language=language,
            strategy=strategy,
            error_type=error_type,
            target_candidate_ids=target_candidate_ids or list(operator_application.get("target_candidate_ids") or []),
            parent_candidate_id=parent_candidate_id or operator_application.get("parent_candidate_id"),
            baseline_candidate_id=baseline_candidate_id or operator_application.get("baseline_candidate_id"),
            operator_params=decision.get("operator_params") if isinstance(decision.get("operator_params"), dict) else None,
        )

    decision["operator_application"] = operator_application
    decision["variation_operator_id"] = operator_application.get("operator_id")
    decision["operator_params"] = dict(operator_application.get("operator_params") or {})
    decision["variation_operator"] = operator_application.get("variation_operator")
    return decision


def _sanitize_agent_decision(agent_decision):
    if not isinstance(agent_decision, dict):
        return agent_decision
    return _normalize_agent_operator_fields(agent_decision)


def _continuation_policy_from_agent_decision(agent_decision):
    if not isinstance(agent_decision, dict):
        return None
    if isinstance(agent_decision.get("continuation_policy"), dict):
        return agent_decision["continuation_policy"]
    optimization_plan = agent_decision.get("optimization_plan")
    if isinstance(optimization_plan, dict) and isinstance(optimization_plan.get("continuation_policy"), dict):
        return optimization_plan["continuation_policy"]
    return None


def _explicit_excluded_candidate_ids(agent_decision):
    if not isinstance(agent_decision, dict):
        return []
    candidate_ids = []
    candidate_ids.extend(agent_decision.get("excluded_candidate_ids") or [])
    optimization_plan = agent_decision.get("optimization_plan")
    if isinstance(optimization_plan, dict):
        candidate_ids.extend(optimization_plan.get("excluded_candidate_ids") or [])
    return [str(candidate_id) for candidate_id in candidate_ids if candidate_id]


def _excluded_candidate_ids_from_continuation_policy(policy):
    if not isinstance(policy, dict):
        return []
    reason = str(policy.get("reason") or "")
    best_correct_candidate_id = policy.get("best_correct_candidate_id")
    continuation_candidate_id = policy.get("continuation_candidate_id")
    if (
        reason == "paired_relative_improvement_rejected"
        and best_correct_candidate_id
        and best_correct_candidate_id != continuation_candidate_id
    ):
        return [str(best_correct_candidate_id)]
    return []


def _population_excluded_candidate_ids(agent_decision, latest_population_update=None):
    explicit_ids = _explicit_excluded_candidate_ids(agent_decision)
    previous_ids = []
    promotion_guard_ids = []
    if isinstance(latest_population_update, dict):
        previous_ids = list(latest_population_update.get("excluded_candidate_ids") or [])
        promotion_guard_ids = _promotion_evidence_excluded_candidate_ids(latest_population_update)
    continuation_policy = _continuation_policy_from_agent_decision(agent_decision)
    if continuation_policy is not None:
        candidate_ids = (
            previous_ids
            + explicit_ids
            + promotion_guard_ids
            + _excluded_candidate_ids_from_continuation_policy(continuation_policy)
        )
        reason = str(continuation_policy.get("reason") or "")
        if reason in {"paired_relative_improvement_accepted", "baseline_performance_claim_ready"}:
            accepted_candidate_id = continuation_policy.get("continuation_candidate_id") or continuation_policy.get(
                "best_correct_candidate_id"
            )
            candidate_ids = [
                candidate_id
                for candidate_id in candidate_ids
                if str(candidate_id) != str(accepted_candidate_id)
            ]
        return sorted({candidate_id for candidate_id in candidate_ids if candidate_id})
    return sorted({str(candidate_id) for candidate_id in previous_ids + explicit_ids + promotion_guard_ids if candidate_id})


def _promotion_evidence_excluded_candidate_ids(latest_population_update):
    lineage_state = latest_population_update.get("lineage_state") if isinstance(latest_population_update, dict) else {}
    candidates = lineage_state.get("candidates") if isinstance(lineage_state, dict) else {}
    unsafe_states = {"paired_rejected", "contradicted_by_later_rebench"}
    excluded = []
    for candidate_id, candidate_state in candidates.items():
        if not isinstance(candidate_state, dict):
            continue
        if candidate_state.get("promotion_evidence_state") in unsafe_states:
            excluded.append(str(candidate_id))
    return excluded


def _promotion_evidence_excluded_candidate_states(latest_population_update):
    lineage_state = latest_population_update.get("lineage_state") if isinstance(latest_population_update, dict) else {}
    candidates = lineage_state.get("candidates") if isinstance(lineage_state, dict) else {}
    excluded_ids = set(_promotion_evidence_excluded_candidate_ids(latest_population_update))
    return {
        str(candidate_id): {
            "lineage_state": candidate_state.get("lineage_state"),
            "promotion_evidence_state": candidate_state.get("promotion_evidence_state"),
            "promotion_blockers": list(candidate_state.get("promotion_blockers") or []),
            "promotion_contradiction_reasons": list(candidate_state.get("promotion_contradiction_reasons") or []),
            "paired_improved_count": candidate_state.get("paired_improved_count"),
            "paired_rejected_count": candidate_state.get("paired_rejected_count"),
        }
        for candidate_id, candidate_state in candidates.items()
        if str(candidate_id) in excluded_ids and isinstance(candidate_state, dict)
    }


def _best_to_continue_candidate_id(latest_population_update, excluded_candidate_ids):
    if not isinstance(latest_population_update, dict):
        return None
    excluded = {str(candidate_id) for candidate_id in (excluded_candidate_ids or []) if candidate_id}
    lineage_state = latest_population_update.get("lineage_state") if isinstance(latest_population_update.get("lineage_state"), dict) else {}
    candidate_id = lineage_state.get("best_to_continue_candidate_id")
    if candidate_id and str(candidate_id) not in excluded:
        return str(candidate_id)
    for candidate_id in latest_population_update.get("seed_candidate_ids") or []:
        if candidate_id and str(candidate_id) not in excluded:
            return str(candidate_id)
    for candidate_id in latest_population_update.get("active_candidate_ids") or []:
        if candidate_id and str(candidate_id) not in excluded:
            return str(candidate_id)
    return None


def _record_guard_rewrite(rewrites, field, old_value, new_value):
    if old_value == new_value:
        return
    rewrites.append({"field": field, "from": old_value, "to": new_value})


def _guard_candidate_id_with_population_update(candidate_id, latest_population_update, excluded_candidate_ids):
    if not candidate_id:
        return candidate_id
    if str(candidate_id) not in {str(value) for value in (excluded_candidate_ids or []) if value}:
        return candidate_id
    return _best_to_continue_candidate_id(latest_population_update, excluded_candidate_ids)


def _without_excluded_candidate_ids(candidate_ids, excluded_candidate_ids):
    excluded = {str(candidate_id) for candidate_id in (excluded_candidate_ids or []) if candidate_id}
    return [candidate_id for candidate_id in (candidate_ids or []) if str(candidate_id) not in excluded]


def _apply_population_exclusions_to_agent_decision(agent_decision, latest_population_update=None):
    if not isinstance(agent_decision, dict):
        return agent_decision
    excluded_candidate_ids = _population_excluded_candidate_ids(agent_decision, latest_population_update)
    if not excluded_candidate_ids:
        return agent_decision

    decision = deepcopy(agent_decision)
    decision["excluded_candidate_ids"] = excluded_candidate_ids
    replacement_candidate_id = _best_to_continue_candidate_id(latest_population_update, excluded_candidate_ids)
    promotion_guard_ids = _promotion_evidence_excluded_candidate_ids(latest_population_update)
    rewrites = []
    if "seed_candidate_ids" in decision:
        original_seed_ids = list(decision.get("seed_candidate_ids") or [])
        filtered_seed_ids = _without_excluded_candidate_ids(decision.get("seed_candidate_ids"), excluded_candidate_ids)
        if not filtered_seed_ids and isinstance(latest_population_update, dict):
            filtered_seed_ids = _without_excluded_candidate_ids(
                latest_population_update.get("seed_candidate_ids"),
                excluded_candidate_ids,
            )
        if not filtered_seed_ids and replacement_candidate_id:
            filtered_seed_ids = [replacement_candidate_id]
        decision["seed_candidate_ids"] = filtered_seed_ids
        _record_guard_rewrite(rewrites, "seed_candidate_ids", original_seed_ids, filtered_seed_ids)
    if "target_candidate_ids" in decision:
        original_target_ids = list(decision.get("target_candidate_ids") or [])
        decision["target_candidate_ids"] = _without_excluded_candidate_ids(
            decision.get("target_candidate_ids"),
            excluded_candidate_ids,
        )
        _record_guard_rewrite(rewrites, "target_candidate_ids", original_target_ids, decision["target_candidate_ids"])

    repair_policy = decision.get("repair_policy")
    if isinstance(repair_policy, dict):
        repair_policy = deepcopy(repair_policy)
        if "target_candidate_ids" in repair_policy:
            repair_policy["target_candidate_ids"] = _without_excluded_candidate_ids(
                repair_policy.get("target_candidate_ids"),
                excluded_candidate_ids,
            )
        decision["repair_policy"] = repair_policy

    optimization_plan = decision.get("optimization_plan")
    if isinstance(optimization_plan, dict):
        optimization_plan = deepcopy(optimization_plan)
        optimization_plan["excluded_candidate_ids"] = excluded_candidate_ids
        if replacement_candidate_id:
            for key in ("baseline_candidate_id", "rollback_candidate_id", "parent_candidate_id"):
                if str(optimization_plan.get(key) or "") in set(excluded_candidate_ids):
                    old_value = optimization_plan.get(key)
                    optimization_plan[key] = replacement_candidate_id
                    _record_guard_rewrite(
                        rewrites,
                        f"optimization_plan.{key}",
                        old_value,
                        replacement_candidate_id,
                    )
        decision["optimization_plan"] = optimization_plan

    operator_application = decision.get("operator_application")
    if isinstance(operator_application, dict):
        operator_application = deepcopy(operator_application)
        original_operator_target_ids = list(operator_application.get("target_candidate_ids") or [])
        operator_application["target_candidate_ids"] = _without_excluded_candidate_ids(
            operator_application.get("target_candidate_ids"),
            excluded_candidate_ids,
        )
        _record_guard_rewrite(
            rewrites,
            "operator_application.target_candidate_ids",
            original_operator_target_ids,
            operator_application["target_candidate_ids"],
        )
        if operator_application.get("parent_candidate_id") in set(excluded_candidate_ids):
            old_value = operator_application.get("parent_candidate_id")
            operator_application["parent_candidate_id"] = replacement_candidate_id
            _record_guard_rewrite(
                rewrites,
                "operator_application.parent_candidate_id",
                old_value,
                replacement_candidate_id,
            )
        if operator_application.get("baseline_candidate_id") in set(excluded_candidate_ids):
            old_value = operator_application.get("baseline_candidate_id")
            operator_application["baseline_candidate_id"] = replacement_candidate_id
            _record_guard_rewrite(
                rewrites,
                "operator_application.baseline_candidate_id",
                old_value,
                replacement_candidate_id,
            )
        decision["operator_application"] = operator_application

    if promotion_guard_ids:
        notes = list(decision.get("notes") or [])
        if "promotion_evidence_guard" not in notes:
            notes.append("promotion_evidence_guard")
        decision["notes"] = notes
        decision["promotion_evidence_guard"] = {
            "schema_version": "promotion_evidence_guard_v1",
            "excluded_candidate_ids": sorted(promotion_guard_ids),
            "excluded_candidates": _promotion_evidence_excluded_candidate_states(latest_population_update),
            "replacement_candidate_id": replacement_candidate_id,
            "rewrites": rewrites,
        }

    return _sanitize_agent_decision(decision)


def _snapshot_tool_result(tool_result):
    payload = _unwrap_payload(tool_result)
    return {
        "ok": bool(getattr(tool_result, "ok", False)),
        "stage": getattr(tool_result, "stage", None),
        "payload": dict(payload),
        "error": getattr(tool_result, "error", None),
        "status": payload.get("status"),
    }


def _agent_call_timeout_sec(default: int = 180) -> int:
    for name in ("KERNEL_AGENT_AGENT_CALL_TIMEOUT_SEC", "KERNEL_AGENT_RUNTIME_TIMEOUT_SEC"):
        raw_value = os.environ.get(name)
        if raw_value in (None, ""):
            continue
        try:
            timeout = int(raw_value)
        except (TypeError, ValueError):
            continue
        if timeout > 0:
            return timeout
    return default


class _AgentCallTimedOut(TimeoutError):
    pass


def _timeout_tool_result(stage: str, timeout_sec: int) -> ToolResult:
    return ToolResult(
        ok=False,
        stage=stage,
        payload={
            "status": "external_service_failed",
            "error_category": "external_service",
            "failure_reason": "agent_call_timeout",
            "timeout_sec": timeout_sec,
        },
        error=f"{stage} timed out after {timeout_sec}s",
    )


def _run_agent_tool_call(stage: str, fn: Callable[..., Any], *args, **kwargs):
    timeout_sec = _agent_call_timeout_sec()
    if os.name != "posix" or not hasattr(signal, "SIGALRM") or timeout_sec <= 0:
        return fn(*args, **kwargs)

    previous_handler = signal.getsignal(signal.SIGALRM)

    def _handle_timeout(signum, frame):
        del signum, frame
        raise _AgentCallTimedOut()

    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_sec))
    try:
        return fn(*args, **kwargs)
    except _AgentCallTimedOut:
        return _timeout_tool_result(stage, timeout_sec)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _looks_like_external_service_error(error):
    text = str(error or "").lower()
    return bool(text) and any(marker in text for marker in EXTERNAL_SERVICE_ERROR_MARKERS)


def _is_external_service_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        return False
    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    if snapshot.get("error_category") == "external_service" or payload.get("error_category") == "external_service":
        return True
    if snapshot.get("status") == "external_service_failed" or payload.get("status") == "external_service_failed":
        return True
    agent_role = payload.get("agent_role") if isinstance(payload.get("agent_role"), dict) else {}
    runtime = agent_role.get("runtime") if isinstance(agent_role.get("runtime"), dict) else {}
    if runtime.get("error_category") == "external_service":
        return True
    return _looks_like_external_service_error(snapshot.get("error") or payload.get("error"))


def _annotate_external_service_failure(snapshot):
    if not isinstance(snapshot, dict) or snapshot.get("ok"):
        return snapshot
    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    error_text = snapshot.get("error") or payload.get("error")
    if not _is_external_service_snapshot(snapshot):
        return snapshot
    snapshot["status"] = "external_service_failed"
    snapshot["error_category"] = "external_service"
    if error_text and not snapshot.get("error"):
        snapshot["error"] = error_text
    if isinstance(snapshot.get("payload"), dict):
        snapshot["payload"]["status"] = "external_service_failed"
        snapshot["payload"]["error_category"] = "external_service"
    return snapshot


def _candidate_generation_status(candidate_snapshot):
    if candidate_snapshot.get("ok"):
        return "generated"
    if _is_external_service_snapshot(candidate_snapshot):
        return "external_service_failed"
    return "generate_failed"


def _agent_role_status(role, model, *, status="not_recorded", source="runner"):
    return {
        "role": role,
        "backend": "llm" if is_llm_model(model) else "unsupported",
        "status": status,
        "source": source,
    }


def _skipped_agent_role(role, model, *, reason):
    payload = _agent_role_status(role, model, status="skipped", source="runner")
    payload["reason"] = reason
    return payload


def _coerce_agent_role(value, role, model, *, default_status="not_recorded"):
    if isinstance(value, dict):
        payload = dict(value)
        payload.setdefault("role", role)
        payload.setdefault("backend", "llm" if is_llm_model(model) else "unsupported")
        payload.setdefault("status", default_status)
        payload.setdefault("source", "agent_payload")
        return payload
    return _agent_role_status(role, model, status=default_status)


def _first_failure_snapshot(candidate_snapshot, evaluation_snapshot, record_snapshot):
    for snapshot in (candidate_snapshot, evaluation_snapshot, record_snapshot):
        if snapshot is not None and not snapshot["ok"]:
            return snapshot
    return None


def _feedback_snapshot(candidate_snapshot=None, evaluation_snapshot=None, record_snapshot=None):
    for snapshot in (record_snapshot, evaluation_snapshot, candidate_snapshot):
        if snapshot is not None:
            return snapshot
    return None


def _latest_external_service_failure(history):
    for entry in reversed(history or []):
        if entry.get("status") != "external_service_failed":
            continue
        candidate_snapshot = entry.get("candidate")
        if isinstance(candidate_snapshot, dict):
            return entry
    return None


def _resource_payload_available(resource):
    if resource is None:
        return False
    if isinstance(resource, dict) and set(resource.keys()) <= {"error"}:
        return False
    return True


def _resource_tool_specs():
    return {
        "read_reference": {
            "callable": read_reference,
            "payload_kind": "knowledge",
            "source_kind": "task_reference",
        },
        "read_manifest": {
            "callable": read_manifest,
            "payload_kind": "manifest",
        },
        "query_knowledge": {
            "callable": query_knowledge,
            "payload_kind": "knowledge",
        },
        "query_experience": {
            "callable": query_experience,
            "payload_kind": "experience",
        },
        "query_primitive_catalog": {
            "callable": query_primitive_catalog,
            "payload_kind": "primitive_catalog",
        },
        "inspect_kernel_performance": {
            "callable": None,
            "payload_kind": "performance_observation",
        },
        "inspect_runtime_environment": {
            "callable": None,
            "payload_kind": "runtime_environment_observation",
        },
        "inspect_tensor_workload": {
            "callable": None,
            "payload_kind": "tensor_workload_observation",
        },
        "inspect_candidate_source": {
            "callable": None,
            "payload_kind": "candidate_source_observation",
        },
        "inspect_benchmark_stability": {
            "callable": None,
            "payload_kind": "benchmark_stability_observation",
        },
    }


def _is_nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _is_optional_str(value):
    return value is None or isinstance(value, str)


def _is_int_in_range(value, minimum=1, maximum=10):
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= maximum


def _validate_no_unknown_arguments(tool_name, arguments, allowed_keys):
    unknown_keys = sorted(set(arguments.keys()) - set(allowed_keys))
    if unknown_keys:
        return f"{tool_name} received unknown argument(s): {', '.join(unknown_keys)}"
    return None


def _validate_resource_arguments(tool_name, arguments):
    if tool_name == "read_reference":
        error = _validate_no_unknown_arguments(tool_name, arguments, {"task_name", "language"})
        if error:
            return error
        if not _is_nonempty_str(arguments.get("task_name")):
            return "read_reference requires non-empty string argument 'task_name'"
        if "language" in arguments and not _is_nonempty_str(arguments.get("language")):
            return "read_reference argument 'language' must be a non-empty string"
        return None

    if tool_name == "read_manifest":
        error = _validate_no_unknown_arguments(tool_name, arguments, {"task_name", "tier"})
        if error:
            return error
        if not _is_nonempty_str(arguments.get("task_name")):
            return "read_manifest requires non-empty string argument 'task_name'"
        if "tier" in arguments and not _is_nonempty_str(arguments.get("tier")):
            return "read_manifest argument 'tier' must be a non-empty string"
        return None

    if tool_name == "query_knowledge":
        error = _validate_no_unknown_arguments(
            tool_name,
            arguments,
            {"task_family", "language", "error_type", "limit", "tags", "store_path"},
        )
        if error:
            return error
        if not _is_nonempty_str(arguments.get("task_family")):
            return "query_knowledge requires non-empty string argument 'task_family'"
        if "language" in arguments and not _is_nonempty_str(arguments.get("language")):
            return "query_knowledge argument 'language' must be a non-empty string"
        if "error_type" in arguments and not _is_optional_str(arguments.get("error_type")):
            return "query_knowledge argument 'error_type' must be a string or null"
        if "limit" in arguments and not _is_int_in_range(arguments.get("limit")):
            return "query_knowledge argument 'limit' must be an integer from 1 to 10"
        tags = arguments.get("tags")
        if tags is not None and (
            not isinstance(tags, (list, tuple, set)) or not all(isinstance(tag, str) for tag in tags)
        ):
            return "query_knowledge argument 'tags' must be a list of strings"
        if "store_path" in arguments and not _is_optional_str(arguments.get("store_path")):
            return "query_knowledge argument 'store_path' must be a string or null"
        return None

    if tool_name == "query_experience":
        error = _validate_no_unknown_arguments(
            tool_name,
            arguments,
            {
                "task_family",
                "error_type",
                "limit",
                "store_path",
                "task_name",
                "operator_id",
                "outcome",
                "record_kinds",
                "bottleneck_type",
                "candidate_id",
                "baseline_candidate_id",
                "metric_context",
            },
        )
        if error:
            return error
        if not _is_nonempty_str(arguments.get("task_family")):
            return "query_experience requires non-empty string argument 'task_family'"
        if "error_type" in arguments and not _is_optional_str(arguments.get("error_type")):
            return "query_experience argument 'error_type' must be a string or null"
        if "limit" in arguments and not _is_int_in_range(arguments.get("limit")):
            return "query_experience argument 'limit' must be an integer from 1 to 10"
        if "store_path" in arguments and not _is_optional_str(arguments.get("store_path")):
            return "query_experience argument 'store_path' must be a string or null"
        for key in ("task_name", "operator_id", "outcome", "bottleneck_type", "candidate_id", "baseline_candidate_id"):
            if key in arguments and not _is_optional_str(arguments.get(key)):
                return f"query_experience argument '{key}' must be a string or null"
        record_kinds = arguments.get("record_kinds")
        if record_kinds is not None and (
            not isinstance(record_kinds, (list, tuple, set))
            or not all(isinstance(record_kind, str) for record_kind in record_kinds)
        ):
            return "query_experience argument 'record_kinds' must be a list of strings"
        if "metric_context" in arguments and not isinstance(arguments.get("metric_context"), dict):
            return "query_experience argument 'metric_context' must be an object"
        return None

    if tool_name == "query_primitive_catalog":
        error = _validate_no_unknown_arguments(
            tool_name,
            arguments,
            {"task_name", "language", "fusion_stage", "primitive_ids"},
        )
        if error:
            return error
        if "task_name" in arguments and not _is_optional_str(arguments.get("task_name")):
            return "query_primitive_catalog argument 'task_name' must be a string or null"
        if "language" in arguments and not _is_nonempty_str(arguments.get("language")):
            return "query_primitive_catalog argument 'language' must be a non-empty string"
        if "fusion_stage" in arguments and not _is_optional_str(arguments.get("fusion_stage")):
            return "query_primitive_catalog argument 'fusion_stage' must be a string or null"
        primitive_ids = arguments.get("primitive_ids")
        if primitive_ids is not None and (
            not isinstance(primitive_ids, (list, tuple, set))
            or not all(isinstance(primitive_id, str) for primitive_id in primitive_ids)
        ):
            return "query_primitive_catalog argument 'primitive_ids' must be a list of strings"
        return None

    if tool_name == "inspect_kernel_performance":
        error = _validate_no_unknown_arguments(tool_name, arguments, {"candidate_id", "depth", "question"})
        if error:
            return error
        if "candidate_id" in arguments and not _is_optional_str(arguments.get("candidate_id")):
            return "inspect_kernel_performance argument 'candidate_id' must be a string or null"
        if "depth" in arguments and not _is_optional_str(arguments.get("depth")):
            return "inspect_kernel_performance argument 'depth' must be a string or null"
        if "question" in arguments and not _is_optional_str(arguments.get("question")):
            return "inspect_kernel_performance argument 'question' must be a string or null"
        return None

    if tool_name in {
        "inspect_runtime_environment",
        "inspect_tensor_workload",
        "inspect_candidate_source",
        "inspect_benchmark_stability",
    }:
        allowed = {"candidate_id", "task_name", "depth", "question"}
        error = _validate_no_unknown_arguments(tool_name, arguments, allowed)
        if error:
            return error
        for key in allowed:
            if key in arguments and not _is_optional_str(arguments.get(key)):
                return f"{tool_name} argument '{key}' must be a string or null"
        return None

    return f"unknown resource tool '{tool_name}'"


def _resource_execution_entry(
    *,
    request_index,
    tool_name=None,
    arguments=None,
    ok=False,
    status,
    failure_reason=None,
    error=None,
    stage=None,
    payload_kind=None,
    payload_available=False,
    raw_request=None,
):
    entry = {
        "request_index": request_index,
        "tool_name": tool_name,
        "arguments": deepcopy(arguments) if isinstance(arguments, dict) else arguments,
        "ok": bool(ok),
        "status": status,
        "failure_reason": failure_reason,
        "error": error,
        "stage": stage,
        "payload_kind": payload_kind,
        "payload_available": bool(payload_available),
    }
    if raw_request is not None:
        entry["request"] = deepcopy(raw_request)
    return entry


def _execute_resource_request(tool_call, request_index):
    if not isinstance(tool_call, dict):
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                status="invalid_request",
                failure_reason="invalid_request",
                raw_request=tool_call,
            ),
        )

    tool_name = tool_call.get("tool_name")
    arguments = tool_call.get("arguments")
    if not isinstance(arguments, dict):
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                tool_name=tool_name,
                arguments=arguments,
                status="invalid_arguments",
                failure_reason="invalid_arguments",
                raw_request=tool_call,
            ),
        )

    spec = _resource_tool_specs().get(tool_name)
    if spec is None:
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                tool_name=tool_name,
                arguments=arguments,
                status="unknown_tool",
                failure_reason="unknown_tool",
                raw_request=tool_call,
            ),
        )

    payload_kind = spec.get("payload_kind")
    schema_error = _validate_resource_arguments(tool_name, arguments)
    if schema_error:
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                tool_name=tool_name,
                arguments=arguments,
                status="schema_invalid",
                failure_reason="schema_invalid",
                error=schema_error,
                stage=tool_name,
                payload_kind=payload_kind,
                raw_request=tool_call,
            ),
        )

    if not callable(spec.get("callable")):
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                tool_name=tool_name,
                arguments=arguments,
                status="missing_execution_context",
                failure_reason="missing_execution_context",
                error=f"{tool_name} requires episode feedback context",
                stage=tool_name,
                payload_kind=payload_kind,
                raw_request=tool_call,
            ),
        )

    try:
        result = spec["callable"](**arguments)
    except Exception as exc:
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                tool_name=tool_name,
                arguments=arguments,
                status="failed",
                failure_reason="tool_exception",
                error=str(exc),
                stage=tool_name,
                payload_kind=payload_kind,
            ),
        )

    stage = getattr(result, "stage", None) or tool_name
    if not getattr(result, "ok", False):
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                tool_name=tool_name,
                arguments=arguments,
                status="failed",
                failure_reason="tool_result_not_ok",
                error=getattr(result, "error", None),
                stage=stage,
                payload_kind=payload_kind,
            ),
        )

    payload = getattr(result, "payload", None)
    if not _resource_payload_available(payload):
        return (
            None,
            _resource_execution_entry(
                request_index=request_index,
                tool_name=tool_name,
                arguments=arguments,
                status="empty_payload",
                failure_reason="empty_payload",
                stage=stage,
                payload_kind=payload_kind,
            ),
        )

    payload_info = {"arguments": deepcopy(arguments), "payload": deepcopy(payload)}
    if spec.get("source_kind"):
        payload_info["source_kind"] = spec["source_kind"]
    return (
        payload_info,
        _resource_execution_entry(
            request_index=request_index,
            tool_name=tool_name,
            arguments=arguments,
            ok=True,
            status="success",
            stage=stage,
            payload_kind=payload_kind,
            payload_available=True,
        ),
    )


def _first_nonempty(*values):
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _deep_merge_dicts(base, overlay):
    if not isinstance(base, dict):
        base = {}
    if not isinstance(overlay, dict):
        return deepcopy(base)
    merged = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _signal_available(value):
    return value not in (None, "", [], {})


_CONTEXT_INSPECTION_TOOLS = {
    "inspect_kernel_performance",
    "inspect_runtime_environment",
    "inspect_tensor_workload",
    "inspect_candidate_source",
    "inspect_benchmark_stability",
}


def _agent_trace_from_feedback(candidate_feedback):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    evidence_packet = feedback.get("evidence_packet") if isinstance(feedback.get("evidence_packet"), dict) else {}
    return evidence_packet.get("agent_trace") if isinstance(evidence_packet.get("agent_trace"), dict) else {}


def _tile_fusion_state_from_feedback(candidate_feedback):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    evidence_packet = feedback.get("evidence_packet") if isinstance(feedback.get("evidence_packet"), dict) else {}
    state = evidence_packet.get("state") if isinstance(evidence_packet.get("state"), dict) else {}
    tile_fusion_state = state.get("tile_fusion_state")
    return tile_fusion_state if isinstance(tile_fusion_state, dict) else {}


def _effective_fusion_plan(candidate_feedback, agent_decision=None):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    agent_decision = agent_decision if isinstance(agent_decision, dict) else {}
    generator_thought_action = (
        feedback.get("generator_thought_action")
        if isinstance(feedback.get("generator_thought_action"), dict)
        else {}
    )
    generator_plan = feedback.get("generator_plan") if isinstance(feedback.get("generator_plan"), dict) else {}
    optimization_plan = (
        agent_decision.get("optimization_plan")
        if isinstance(agent_decision.get("optimization_plan"), dict)
        else {}
    )
    tile_fusion_state = _tile_fusion_state_from_feedback(feedback)
    focus_candidate = (
        tile_fusion_state.get("focus_candidate")
        if isinstance(tile_fusion_state.get("focus_candidate"), dict)
        else {}
    )
    merged = {}
    for source in (
        focus_candidate.get("fusion_plan"),
        optimization_plan.get("fusion_plan"),
        generator_plan.get("fusion_plan"),
        (generator_thought_action.get("action") or {}).get("fusion_plan")
        if isinstance(generator_thought_action.get("action"), dict)
        else None,
    ):
        if isinstance(source, dict):
            merged = _deep_merge_dicts(merged, source)
    return merged


def _effective_fusion_rationale(candidate_feedback):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    generator_thought_action = (
        feedback.get("generator_thought_action")
        if isinstance(feedback.get("generator_thought_action"), dict)
        else {}
    )
    generator_plan = feedback.get("generator_plan") if isinstance(feedback.get("generator_plan"), dict) else {}
    optimization_episode = (
        feedback.get("optimization_episode")
        if isinstance(feedback.get("optimization_episode"), dict)
        else {}
    )
    directive = (
        optimization_episode.get("generator_directive")
        if isinstance(optimization_episode.get("generator_directive"), dict)
        else {}
    )
    sources = (
        (generator_thought_action.get("action") or {}).get("fusion_rationale")
        if isinstance(generator_thought_action.get("action"), dict)
        else None,
        generator_plan.get("fusion_rationale"),
        directive.get("fusion_rationale"),
    )
    for source in sources:
        if isinstance(source, str) and source.strip():
            return source.strip()
    return ""


def _tile_fusion_payload_for_candidate(store, parent_candidate_id, candidate_feedback, agent_decision=None):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    parent_candidate = None
    if parent_candidate_id:
        try:
            parent_candidate = deepcopy(store.get_candidate(parent_candidate_id))
        except KeyError:
            parent_candidate = None
    tile_fusion_state = _tile_fusion_state_from_feedback(feedback)
    focus_candidate = (
        tile_fusion_state.get("focus_candidate")
        if isinstance(tile_fusion_state.get("focus_candidate"), dict)
        else {}
    )
    tile_graph = _first_nonempty(
        feedback.get("tile_graph"),
        (parent_candidate or {}).get("tile_graph"),
        focus_candidate.get("tile_graph"),
        {},
    )
    tile_community = _first_nonempty(
        feedback.get("tile_community"),
        (parent_candidate or {}).get("tile_community"),
        focus_candidate.get("tile_community"),
        {},
    )
    fusion_plan = _effective_fusion_plan(feedback, agent_decision=agent_decision)
    generated_comm_schedule = {}
    if isinstance(fusion_plan.get("overlap_schedule"), dict):
        generated_comm_schedule = deepcopy(fusion_plan.get("overlap_schedule"))
    return {
        "tile_graph": deepcopy(tile_graph) if isinstance(tile_graph, dict) else {},
        "tile_community": deepcopy(tile_community) if isinstance(tile_community, dict) else {},
        "fusion_plan": deepcopy(fusion_plan) if isinstance(fusion_plan, dict) else {},
        "generated_implementation": {
            "generated_comm_schedule": generated_comm_schedule,
        },
    }


def _manifest_from_feedback(candidate_feedback):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    evidence_packet = feedback.get("evidence_packet") if isinstance(feedback.get("evidence_packet"), dict) else {}
    fusion_context = feedback.get("fusion_context") if isinstance(feedback.get("fusion_context"), dict) else {}
    fusion_contracts = fusion_context.get("contracts") if isinstance(fusion_context.get("contracts"), dict) else {}
    evidence_contracts = evidence_packet.get("contracts") if isinstance(evidence_packet.get("contracts"), dict) else {}
    evidence_task = evidence_packet.get("task") if isinstance(evidence_packet.get("task"), dict) else {}
    sources = [
        feedback.get("retrieved_manifest"),
        fusion_contracts.get("manifest"),
        fusion_context.get("manifest"),
        evidence_contracts.get("manifest"),
        evidence_task.get("manifest"),
    ]
    for source in sources:
        if isinstance(source, dict) and source:
            return deepcopy(source)
    return {}


def _candidate_code_from_feedback(arguments, candidate_feedback):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    evidence_packet = feedback.get("evidence_packet") if isinstance(feedback.get("evidence_packet"), dict) else {}
    evaluation = evidence_packet.get("evaluation") if isinstance(evidence_packet.get("evaluation"), dict) else {}
    candidate_snapshot = evaluation.get("candidate_snapshot") if isinstance(evaluation.get("candidate_snapshot"), dict) else {}
    snapshot_payload = candidate_snapshot.get("payload") if isinstance(candidate_snapshot.get("payload"), dict) else {}
    for key in ("candidate_code", "parent_candidate_code", "code"):
        value = feedback.get(key)
        if isinstance(value, str) and value.strip():
            return value
    for key in ("code", "response_content"):
        value = snapshot_payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _dtype_nbytes(dtype):
    normalized = str(dtype or "").lower()
    return {
        "float64": 8,
        "torch.float64": 8,
        "double": 8,
        "float32": 4,
        "torch.float32": 4,
        "float": 4,
        "int32": 4,
        "torch.int32": 4,
        "bfloat16": 2,
        "torch.bfloat16": 2,
        "float16": 2,
        "torch.float16": 2,
        "half": 2,
        "int16": 2,
        "int8": 1,
        "torch.int8": 1,
        "uint8": 1,
        "bool": 1,
        "torch.bool": 1,
    }.get(normalized)


def _shape_numel(shape):
    if not isinstance(shape, list):
        return None
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            return None
        total *= dim
    return total


def _inspect_runtime_environment(arguments, candidate_feedback):
    payload = {
        "schema_version": "runtime_environment_observation_v1",
        "source": "harness_runtime_probe",
        "depth": arguments.get("depth") or "basic",
        "question": arguments.get("question") or "",
        "python": {
            "version": platform.python_version(),
            "platform": platform.platform(),
        },
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "torch": {"available": False},
        "triton": {"available": False},
        "nvidia_smi": {"available": False},
    }
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        torch_payload = {
            "available": True,
            "version": getattr(torch, "__version__", None),
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "cuda_available": cuda_available,
            "device_count": torch.cuda.device_count() if cuda_available else 0,
        }
        if cuda_available:
            device_index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device_index)
            torch_payload["current_device"] = device_index
            torch_payload["device_properties"] = {
                "name": getattr(props, "name", None),
                "major": getattr(props, "major", None),
                "minor": getattr(props, "minor", None),
                "multi_processor_count": getattr(props, "multi_processor_count", None),
                "total_memory": getattr(props, "total_memory", None),
            }
        payload["torch"] = torch_payload
    except Exception as exc:
        payload["torch"] = {"available": False, "error": str(exc)}

    try:
        import triton  # type: ignore

        payload["triton"] = {"available": True, "version": getattr(triton, "__version__", None)}
    except Exception as exc:
        payload["triton"] = {"available": False, "error": str(exc)}

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=3,
            )
            gpus = []
            for line in result.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) >= 3:
                    gpus.append({"name": parts[0], "driver_version": parts[1], "memory_total_mb": parts[2]})
            payload["nvidia_smi"] = {
                "available": result.returncode == 0,
                "returncode": result.returncode,
                "gpus": gpus,
                "stderr": result.stderr.strip()[:500],
            }
        except Exception as exc:
            payload["nvidia_smi"] = {"available": False, "path": nvidia_smi, "error": str(exc)}
    return ToolResult(ok=True, stage="inspect_runtime_environment", payload=payload)


def _inspect_tensor_workload(arguments, candidate_feedback):
    manifest = _manifest_from_feedback(candidate_feedback)
    input_shapes = manifest.get("input_shapes") if isinstance(manifest.get("input_shapes"), list) else []
    dtype = manifest.get("dtype")
    target_contract = manifest.get("target_contract") if isinstance(manifest.get("target_contract"), dict) else {}
    inputs = target_contract.get("inputs") if isinstance(target_contract.get("inputs"), list) else []
    outputs = target_contract.get("outputs") if isinstance(target_contract.get("outputs"), list) else []
    dtype_bytes = _dtype_nbytes(dtype)
    input_numels = [_shape_numel(shape) for shape in input_shapes if isinstance(shape, list)]
    concrete_input_numels = [value for value in input_numels if value is not None]
    total_input_elements = sum(concrete_input_numels) if concrete_input_numels else None
    estimated_input_bytes = total_input_elements * dtype_bytes if total_input_elements is not None and dtype_bytes else None
    reference_expression = str(target_contract.get("reference_expression") or manifest.get("reference_expression") or "")
    workload_summary = {
        "task_name": arguments.get("task_name") or manifest.get("task_name"),
        "dtype": dtype,
        "dtype_bytes": dtype_bytes,
        "input_shapes": deepcopy(input_shapes),
        "total_input_elements": total_input_elements,
        "estimated_input_bytes": estimated_input_bytes,
        "input_count": len(input_shapes) or len(inputs),
        "output_count": len(outputs),
        "has_reduction": "sum(" in reference_expression or "mean(" in reference_expression or "reduce" in reference_expression.lower(),
        "has_transpose": "transpose" in reference_expression or ".t(" in reference_expression,
        "io_pattern": (manifest.get("performance_hints") or {}).get("io_pattern")
        if isinstance(manifest.get("performance_hints"), dict)
        else None,
    }
    payload = {
        "schema_version": "tensor_workload_observation_v1",
        "source": "task_manifest",
        "depth": arguments.get("depth") or "basic",
        "question": arguments.get("question") or "",
        "workload_summary": workload_summary,
        "target_contract": {
            "inputs": deepcopy(inputs),
            "outputs": deepcopy(outputs),
            "semantic_invariants": deepcopy(target_contract.get("semantic_invariants") or []),
            "optimization": deepcopy(target_contract.get("optimization") or {}),
        },
        "benchmark_protocol": deepcopy(manifest.get("benchmark_protocol") or {}),
        "agent_responsibility": "Use workload size, dtype, IO, and contract signals to choose the next optimization hypothesis.",
    }
    return ToolResult(ok=True, stage="inspect_tensor_workload", payload=payload)


def _inspect_candidate_source(arguments, candidate_feedback):
    code = _candidate_code_from_feedback(arguments, candidate_feedback)
    triton_ops = [
        op
        for op in ("tl.load", "tl.store", "tl.arange", "tl.program_id", "tl.sum", "tl.dot", "tl.max", "tl.constexpr")
        if op in code
    ]
    constexpr_params = sorted(set(re.findall(r"\b([A-Z][A-Z0-9_]*)\s*:\s*tl\.constexpr", code)))
    source_summary = {
        "candidate_id": arguments.get("candidate_id"),
        "source_available": bool(code.strip()),
        "line_count": len(code.splitlines()) if code else 0,
        "char_count": len(code),
        "uses_triton": "triton" in code or "@triton.jit" in code,
        "uses_torch": "torch" in code,
        "triton_jit_kernel_count": code.count("@triton.jit"),
        "python_function_count": len(re.findall(r"^\s*def\s+\w+\s*\(", code, flags=re.MULTILINE)),
        "triton_ops": triton_ops,
        "constexpr_params": constexpr_params,
        "has_masked_load": "tl.load" in code and "mask=" in code,
        "has_masked_store": "tl.store" in code and "mask=" in code,
        "mentions_num_warps": "num_warps" in code,
        "mentions_num_stages": "num_stages" in code,
        "torch_fallback_risk": bool(re.search(r"torch\.(sum|matmul|mm|bmm|transpose|permute|relu|softmax)", code)),
    }
    payload = {
        "schema_version": "candidate_source_observation_v1",
        "source": "candidate_feedback",
        "depth": arguments.get("depth") or "basic",
        "question": arguments.get("question") or "",
        "source_summary": source_summary,
        "code_excerpt": code[:2000] if code else "",
        "agent_responsibility": "Use source structure to decide whether the implementation matches the optimization hypothesis.",
    }
    return ToolResult(ok=True, stage="inspect_candidate_source", payload=payload)


def _inspect_benchmark_stability(arguments, candidate_feedback):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    agent_trace = _agent_trace_from_feedback(feedback)
    basic_perception = agent_trace.get("basic_perception") if isinstance(agent_trace.get("basic_perception"), dict) else {}
    performance_profile = agent_trace.get("performance_profile") if isinstance(agent_trace.get("performance_profile"), dict) else {}
    optimization_feedback = agent_trace.get("optimization_feedback") if isinstance(agent_trace.get("optimization_feedback"), dict) else {}
    manifest = _manifest_from_feedback(feedback)
    metrics = basic_perception.get("metrics") if isinstance(basic_perception.get("metrics"), dict) else {}
    profile_metrics = performance_profile.get("metrics") if isinstance(performance_profile.get("metrics"), dict) else {}
    cv = _first_nonempty(
        profile_metrics.get("coefficient_of_variation"),
        performance_profile.get("coefficient_of_variation"),
        optimization_feedback.get("coefficient_of_variation"),
    )
    cv_value = float(cv) if isinstance(cv, (int, float)) and not isinstance(cv, bool) else None
    std_latency = _first_nonempty(profile_metrics.get("std_latency"), performance_profile.get("std_latency"))
    relative_to_baseline = basic_perception.get("relative_to_baseline") if isinstance(basic_perception.get("relative_to_baseline"), dict) else {}
    stability_summary = {
        "candidate_id": arguments.get("candidate_id") or basic_perception.get("candidate_id"),
        "latency": _first_nonempty(metrics.get("candidate_latency"), profile_metrics.get("latency")),
        "baseline_latency": _first_nonempty(metrics.get("baseline_latency"), profile_metrics.get("baseline_latency")),
        "speedup": _first_nonempty(metrics.get("speedup"), profile_metrics.get("speedup")),
        "std_latency": std_latency,
        "coefficient_of_variation": cv_value,
        "relative_to_baseline": relative_to_baseline.get("result"),
        "latency_ratio_vs_baseline": relative_to_baseline.get("latency_ratio"),
        "claim_readiness": _first_nonempty(performance_profile.get("claim_readiness"), performance_profile.get("promotion_readiness")),
        "measurement_reliability": "unknown" if cv_value is None else "noisy" if cv_value > 0.25 else "stable_enough",
        "needs_rebenchmark": cv_value is None or cv_value > 0.25,
    }
    payload = {
        "schema_version": "benchmark_stability_observation_v1",
        "source": "evaluation_and_benchmark_protocol",
        "depth": arguments.get("depth") or "basic",
        "question": arguments.get("question") or "",
        "stability_summary": stability_summary,
        "benchmark_protocol": deepcopy(manifest.get("benchmark_protocol") or {}),
        "basic_perception": deepcopy(basic_perception) if basic_perception else None,
        "performance_profile": deepcopy(performance_profile) if performance_profile else None,
        "agent_responsibility": "Use measurement reliability to decide whether to rebenchmark, accept, reject, or mutate the hypothesis.",
    }
    return ToolResult(ok=True, stage="inspect_benchmark_stability", payload=payload)


def _execute_context_inspection_tool(tool_name, arguments, candidate_feedback):
    if tool_name == "inspect_kernel_performance":
        return _inspect_kernel_performance_from_feedback(arguments, candidate_feedback)
    if tool_name == "inspect_runtime_environment":
        return _inspect_runtime_environment(arguments, candidate_feedback)
    if tool_name == "inspect_tensor_workload":
        return _inspect_tensor_workload(arguments, candidate_feedback)
    if tool_name == "inspect_candidate_source":
        return _inspect_candidate_source(arguments, candidate_feedback)
    if tool_name == "inspect_benchmark_stability":
        return _inspect_benchmark_stability(arguments, candidate_feedback)
    return ToolResult(ok=False, stage=tool_name, error=f"unknown context inspection tool: {tool_name}")


def _inspect_kernel_performance_from_feedback(arguments, candidate_feedback):
    feedback = candidate_feedback if isinstance(candidate_feedback, dict) else {}
    evidence_packet = feedback.get("evidence_packet") if isinstance(feedback.get("evidence_packet"), dict) else {}
    agent_trace = evidence_packet.get("agent_trace") if isinstance(evidence_packet.get("agent_trace"), dict) else {}
    optimization_feedback = _first_nonempty(
        agent_trace.get("optimization_feedback"),
        feedback.get("optimization_feedback"),
    )
    if not isinstance(optimization_feedback, dict):
        optimization_feedback = {}
    performance_profile = _first_nonempty(
        agent_trace.get("performance_profile"),
        feedback.get("performance_profile"),
        optimization_feedback.get("performance_profile"),
    )
    if not isinstance(performance_profile, dict):
        performance_profile = {}
    basic_perception = _first_nonempty(agent_trace.get("basic_perception"), feedback.get("basic_perception"))
    if not isinstance(basic_perception, dict):
        basic_perception = {}
    recent_basic_perceptions = _first_nonempty(
        agent_trace.get("recent_basic_perceptions"),
        feedback.get("recent_basic_perceptions"),
    )
    if not isinstance(recent_basic_perceptions, list):
        recent_basic_perceptions = []
    requested_candidate_id = arguments.get("candidate_id")
    if not basic_perception and recent_basic_perceptions:
        matching_perception = next(
            (
                perception
                for perception in reversed(recent_basic_perceptions)
                if isinstance(perception, dict)
                and (not requested_candidate_id or perception.get("candidate_id") == requested_candidate_id)
            ),
            None,
        )
        if isinstance(matching_perception, dict):
            basic_perception = matching_perception

    metrics = basic_perception.get("metrics") if isinstance(basic_perception.get("metrics"), dict) else {}
    profile_metrics = performance_profile.get("metrics") if isinstance(performance_profile.get("metrics"), dict) else {}
    observation_summary = {
        "status": _first_nonempty(basic_perception.get("status"), performance_profile.get("status"), optimization_feedback.get("status")),
        "correctness_passed": _first_nonempty(
            basic_perception.get("correctness_passed"),
            performance_profile.get("correctness_passed"),
            optimization_feedback.get("correctness_passed"),
        ),
        "candidate_latency": _first_nonempty(metrics.get("candidate_latency"), profile_metrics.get("latency")),
        "baseline_latency": _first_nonempty(metrics.get("baseline_latency"), profile_metrics.get("baseline_latency")),
        "parent_latency": metrics.get("parent_latency"),
        "speedup": _first_nonempty(metrics.get("speedup"), profile_metrics.get("speedup")),
        "effective_bandwidth_gbps": metrics.get("effective_bandwidth_gbps"),
        "relative_to_parent": deepcopy(basic_perception.get("relative_to_parent")),
        "relative_to_baseline": deepcopy(basic_perception.get("relative_to_baseline")),
        "bottleneck_guess": basic_perception.get("bottleneck_guess"),
        "hypothesis_result": basic_perception.get("hypothesis_result"),
        "next_hint": basic_perception.get("next_hint"),
    }
    payload = {
        "schema_version": "kernel_performance_observation_v1",
        "source": "harness_existing_signals",
        "candidate_id": _first_nonempty(
            requested_candidate_id,
            basic_perception.get("candidate_id"),
            performance_profile.get("candidate_id"),
            optimization_feedback.get("candidate_id"),
        ),
        "depth": arguments.get("depth") or "basic",
        "question": arguments.get("question") or "",
        "available_signals": [
            name
            for name, value in (
                ("basic_perception", basic_perception),
                ("recent_basic_perceptions", recent_basic_perceptions),
                ("performance_profile", performance_profile),
                ("optimization_feedback", optimization_feedback),
            )
            if _signal_available(value)
        ],
        "observation_summary": observation_summary,
        "basic_perception": deepcopy(basic_perception) if basic_perception else None,
        "recent_basic_perceptions": deepcopy(recent_basic_perceptions[-4:]),
        "performance_profile": deepcopy(performance_profile) if performance_profile else None,
        "optimization_feedback": deepcopy(optimization_feedback) if optimization_feedback else None,
        "agent_responsibility": "Use this observation to decide whether to inspect more, form or revise a hypothesis, create an operator, generate, or stop.",
    }
    return ToolResult(ok=True, stage="inspect_kernel_performance", payload=payload)


def _build_resource_execution(entries, requested_count):
    entries = list(entries or [])
    success_count = sum(1 for entry in entries if entry.get("ok") is True)
    return {
        "schema_version": RESOURCE_EXECUTION_SCHEMA_VERSION,
        "requested_count": requested_count,
        "executed_count": len(entries),
        "success_count": success_count,
        "failure_count": len(entries) - success_count,
        "entries": entries,
    }


def _merge_retrieved_knowledge(payloads):
    entries = []
    queries = []
    task_reference = None
    for payload_info in payloads:
        payload = payload_info.get("payload")
        arguments = payload_info.get("arguments")
        if not isinstance(payload, dict):
            continue
        source_kind = payload_info.get("source_kind")
        if source_kind == "task_reference":
            task_reference = deepcopy(payload)
            if isinstance(arguments, dict):
                task_reference["query"] = deepcopy(arguments)
        elif isinstance(payload.get("entries"), list):
            entries.extend(deepcopy(payload.get("entries")))
        if isinstance(arguments, dict):
            queries.append(deepcopy(arguments))
    if not entries and not queries and task_reference is None:
        return None
    merged = {"entries": entries, "queries": queries}
    if task_reference is not None:
        merged["task_reference"] = task_reference
    return merged


def _merge_retrieved_single_resource(payloads):
    if not payloads:
        return None
    latest = payloads[-1]
    payload = latest.get("payload")
    if not isinstance(payload, dict):
        return None
    merged = deepcopy(payload)
    arguments = latest.get("arguments")
    if isinstance(arguments, dict):
        merged["query"] = deepcopy(arguments)
    return merged


def _merge_retrieved_experience(payloads):
    merged = {
        "queries": [],
        "raw_attempts": [],
        "performance_records": [],
        "failure_analyses": [],
        "successes": [],
        "failures": [],
        "lessons": [],
        "optimizations": [],
        "optimization_lessons": [],
    }
    for payload_info in payloads:
        payload = payload_info.get("payload")
        arguments = payload_info.get("arguments")
        if not isinstance(payload, dict):
            continue
        if isinstance(arguments, dict):
            merged["queries"].append(deepcopy(arguments))
        for field in (
            "raw_attempts",
            "performance_records",
            "failure_analyses",
            "successes",
            "failures",
            "lessons",
            "optimizations",
            "optimization_lessons",
        ):
            if isinstance(payload.get(field), list):
                merged[field].extend(deepcopy(payload.get(field)))
        if isinstance(payload.get("experience_capabilities"), dict):
            merged["experience_capabilities"] = deepcopy(payload.get("experience_capabilities"))
    if not any(
        merged[field]
        for field in (
            "queries",
            "raw_attempts",
            "performance_records",
            "failure_analyses",
            "successes",
            "failures",
            "lessons",
            "optimizations",
            "optimization_lessons",
        )
    ) and "experience_capabilities" not in merged:
        return None
    return merged


def _merge_retrieved_primitive_catalog(payloads):
    merged = {"queries": [], "primitives": [], "profiles": []}
    seen_primitive_ids = set()
    for payload_info in payloads:
        payload = payload_info.get("payload")
        arguments = payload_info.get("arguments")
        if not isinstance(payload, dict):
            continue
        if isinstance(arguments, dict):
            merged["queries"].append(deepcopy(arguments))
        if isinstance(payload.get("fusion_profile"), dict):
            merged["profiles"].append(deepcopy(payload["fusion_profile"]))
        for primitive in payload.get("primitives") or []:
            if not isinstance(primitive, dict):
                continue
            primitive_id = primitive.get("primitive_id")
            if primitive_id in seen_primitive_ids:
                continue
            seen_primitive_ids.add(primitive_id)
            merged["primitives"].append(deepcopy(primitive))
    if not any(merged[field] for field in ("queries", "primitives", "profiles")):
        return None
    return merged


def _execute_retrieval_phase(retrieval_result, task_context=None):
    snapshot = _snapshot_tool_result(retrieval_result)
    payload = snapshot["payload"] if snapshot["ok"] else {}
    manifest_payloads = []
    knowledge_payloads = []
    experience_payloads = []
    primitive_catalog_payloads = []
    resource_execution_entries = []

    tool_calls = list(payload.get("tool_calls") or [])
    for request_index, tool_call in enumerate(tool_calls):
        payload_info, execution_entry = _execute_resource_request(tool_call, request_index)
        resource_execution_entries.append(execution_entry)
        if payload_info is None:
            continue

        payload_kind = execution_entry.get("payload_kind")
        if payload_kind == "manifest":
            manifest_payloads.append(payload_info)
        elif payload_kind == "knowledge":
            knowledge_payloads.append(payload_info)
        elif payload_kind == "experience":
            experience_payloads.append(payload_info)
        elif payload_kind == "primitive_catalog":
            primitive_catalog_payloads.append(payload_info)

    return {
        "stage": snapshot.get("stage"),
        "ok": snapshot.get("ok"),
        "payload": deepcopy(payload),
        "error": snapshot.get("error"),
        "resource_execution": _build_resource_execution(resource_execution_entries, len(tool_calls)),
        "retrieved_manifest": _merge_retrieved_single_resource(manifest_payloads),
        "retrieved_knowledge": _merge_retrieved_knowledge(knowledge_payloads),
        "retrieved_experience": _merge_retrieved_experience(experience_payloads),
        "retrieved_primitive_catalog": _merge_retrieved_primitive_catalog(primitive_catalog_payloads),
    }


def _build_generation_evidence_packet(
    *,
    repair_feedback,
    task_context,
    repair_policy,
    retrieved_knowledge,
    retrieved_experience,
    retrieved_primitive_catalog,
    retrieved_manifest,
    retrieval_plan,
    agent_trajectory=None,
    agent_decision=None,
    optimization_plan=None,
    optimization_feedback=None,
    hypothesis_ledger=None,
    operator_ledger=None,
    basic_perception=None,
    recent_basic_perceptions=None,
    thoughts=None,
):
    return build_evidence_packet(
        repair_feedback=repair_feedback,
        task_context=task_context,
        repair_policy=repair_policy,
        retrieved_knowledge=retrieved_knowledge,
        retrieved_experience=retrieved_experience,
        retrieved_primitive_catalog=retrieved_primitive_catalog,
        retrieved_manifest=retrieved_manifest,
        retrieval_plan=retrieval_plan,
        agent_trajectory=agent_trajectory,
        agent_decision=_sanitize_agent_decision(agent_decision),
        optimization_plan=optimization_plan,
        optimization_feedback=optimization_feedback,
        hypothesis_ledger=hypothesis_ledger,
        operator_ledger=operator_ledger,
        basic_perception=basic_perception,
        recent_basic_perceptions=recent_basic_perceptions,
        thoughts=thoughts,
    )


def _materialize_generation_feedback(
    repair_feedback,
    task_context=None,
    repair_policy=None,
    retrieved_knowledge=None,
    retrieved_experience=None,
    retrieved_primitive_catalog=None,
    retrieved_manifest=None,
    retrieval_plan=None,
    agent_trajectory=None,
    agent_decision=None,
    optimization_plan=None,
    optimization_feedback=None,
    hypothesis_ledger=None,
    operator_ledger=None,
    basic_perception=None,
    recent_basic_perceptions=None,
    thoughts=None,
):
    repair_policy = _sanitize_repair_policy(repair_policy)
    if repair_policy.get("feedback_mode") == "clear_feedback":
        feedback = {}
    elif repair_feedback is None:
        feedback = {}
    elif isinstance(repair_feedback, dict):
        feedback = deepcopy(repair_feedback)
    else:
        feedback = {"value": deepcopy(repair_feedback)}

    if retrieval_plan and isinstance(retrieval_plan, dict) and retrieval_plan.get("payload"):
        feedback["retrieval_plan"] = deepcopy(retrieval_plan["payload"])
    if retrieval_plan and isinstance(retrieval_plan, dict) and isinstance(retrieval_plan.get("resource_execution"), dict):
        feedback["resource_execution"] = deepcopy(retrieval_plan["resource_execution"])

    if isinstance(task_context, dict):
        fusion_context = {
            key: deepcopy(task_context[key])
            for key in ("fusion_goal", "fusion_profile")
            if key in task_context
        }
        context_resources = task_context.get("context_resources") or task_context.get("resource_manifest")
        if isinstance(context_resources, dict):
            fusion_context["context_resources"] = deepcopy(context_resources)
        contracts = task_context.get("contracts") or task_context.get("contract")
        if isinstance(contracts, dict):
            fusion_context["contracts"] = deepcopy(contracts)
        if fusion_context:
            feedback["fusion_context"] = fusion_context

    effective_retrieved_experience = retrieved_experience
    if retrieved_experience is not None:
        feedback["retrieved_experience"] = deepcopy(retrieved_experience)
    elif (
        repair_policy.get("retrieve_experience")
        and isinstance(task_context, dict)
        and _resource_payload_available(task_context.get("experience"))
    ):
        effective_retrieved_experience = deepcopy(task_context.get("experience"))
        feedback["retrieved_experience"] = deepcopy(effective_retrieved_experience)

    if retrieved_knowledge is not None:
        feedback["retrieved_knowledge"] = deepcopy(retrieved_knowledge)

    if retrieved_primitive_catalog is not None:
        feedback["retrieved_primitive_catalog"] = deepcopy(retrieved_primitive_catalog)

    if retrieved_manifest is not None:
        feedback["retrieved_manifest"] = deepcopy(retrieved_manifest)

    normalized_agent_decision = _sanitize_agent_decision(agent_decision)
    planner_decision_experience = (
        normalized_agent_decision.get("planner_retrieved_experience")
        if isinstance(normalized_agent_decision.get("planner_retrieved_experience"), dict)
        else None
    )
    if planner_decision_experience:
        effective_retrieved_experience = _merge_planner_lesson_experience(
            effective_retrieved_experience,
            planner_decision_experience,
        )
        feedback["retrieved_experience"] = deepcopy(effective_retrieved_experience)
    if isinstance(normalized_agent_decision, dict):
        if isinstance(normalized_agent_decision.get("variation_operator"), dict):
            feedback["variation_operator"] = deepcopy(normalized_agent_decision["variation_operator"])
        if isinstance(normalized_agent_decision.get("operator_application"), dict):
            feedback["operator_application"] = deepcopy(normalized_agent_decision["operator_application"])
        if normalized_agent_decision.get("variation_operator_id") is not None:
            feedback["variation_operator_id"] = deepcopy(normalized_agent_decision.get("variation_operator_id"))

    feedback["evidence_packet"] = _build_generation_evidence_packet(
        repair_feedback=repair_feedback,
        task_context=task_context,
        repair_policy=repair_policy,
        retrieved_knowledge=retrieved_knowledge,
        retrieved_experience=effective_retrieved_experience,
        retrieved_primitive_catalog=retrieved_primitive_catalog,
        retrieved_manifest=retrieved_manifest,
        retrieval_plan=retrieval_plan,
        agent_trajectory=agent_trajectory,
        agent_decision=normalized_agent_decision,
        optimization_plan=optimization_plan,
        optimization_feedback=optimization_feedback,
        hypothesis_ledger=hypothesis_ledger,
        operator_ledger=operator_ledger,
        basic_perception=basic_perception,
        recent_basic_perceptions=recent_basic_perceptions,
        thoughts=thoughts,
    )

    return feedback or None


def _recent_agent_thoughts(history, *, limit=12):
    thoughts = []
    for entry in list(history or [])[-limit:]:
        if not isinstance(entry, dict):
            continue
        for thought in entry.get("agent_thoughts") or []:
            if isinstance(thought, dict):
                thoughts.append(deepcopy(thought))
    return thoughts[-limit:]


def _recent_search_hypothesis_outcomes(history, *, limit=6):
    outcomes = []
    seen = set()
    for entry in list(history or [])[-limit:]:
        if not isinstance(entry, dict):
            continue
        outcome = entry.get("search_hypothesis_outcome")
        if not isinstance(outcome, dict):
            continue
        key = (
            str(outcome.get("hypothesis_id") or ""),
            str(outcome.get("candidate_id") or ""),
            str(outcome.get("outcome") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        outcomes.append(deepcopy(outcome))
    return outcomes[-limit:]


def _feedback_hypothesis_id(feedback):
    if not isinstance(feedback, dict):
        return ""
    optimization_hypothesis = feedback.get("optimization_hypothesis") if isinstance(feedback.get("optimization_hypothesis"), dict) else {}
    selected = optimization_hypothesis.get("selected_hypothesis") if isinstance(optimization_hypothesis.get("selected_hypothesis"), dict) else {}
    hypothesis_id = (
        optimization_hypothesis.get("selected_hypothesis_id")
        or selected.get("hypothesis_id")
    )
    if hypothesis_id:
        return str(hypothesis_id)
    search_hypotheses = feedback.get("search_hypotheses") if isinstance(feedback.get("search_hypotheses"), dict) else {}
    policy = search_hypotheses.get("search_policy") if isinstance(search_hypotheses.get("search_policy"), dict) else {}
    return str(policy.get("next_hypothesis_id") or "")


def _history_entry_hypothesis_id(entry):
    if not isinstance(entry, dict):
        return ""
    outcome = entry.get("search_hypothesis_outcome") if isinstance(entry.get("search_hypothesis_outcome"), dict) else {}
    if outcome.get("hypothesis_id"):
        return str(outcome["hypothesis_id"])
    optimization_hypothesis = entry.get("optimization_hypothesis") if isinstance(entry.get("optimization_hypothesis"), dict) else {}
    selected = optimization_hypothesis.get("selected_hypothesis") if isinstance(optimization_hypothesis.get("selected_hypothesis"), dict) else {}
    return str(optimization_hypothesis.get("selected_hypothesis_id") or selected.get("hypothesis_id") or "")


def _generator_iteration_state(history, candidate_feedback, *, limit=4):
    hypothesis_id = _feedback_hypothesis_id(candidate_feedback)
    if not hypothesis_id:
        return None
    attempts = []
    for entry in list(history or []):
        if _history_entry_hypothesis_id(entry) != hypothesis_id:
            continue
        outcome = entry.get("search_hypothesis_outcome") if isinstance(entry.get("search_hypothesis_outcome"), dict) else {}
        optimization_feedback = entry.get("optimization_feedback") if isinstance(entry.get("optimization_feedback"), dict) else {}
        basic_perception = entry.get("basic_perception") if isinstance(entry.get("basic_perception"), dict) else {}
        input_feedback = entry.get("input_feedback") if isinstance(entry.get("input_feedback"), dict) else {}
        generator_action = input_feedback.get("generator_thought_action") if isinstance(input_feedback.get("generator_thought_action"), dict) else {}
        generator_plan = input_feedback.get("generator_plan") if isinstance(input_feedback.get("generator_plan"), dict) else {}
        attempts.append(
            {
                "candidate_id": entry.get("candidate_id"),
                "parent_candidate_id": entry.get("parent_candidate_id"),
                "status": entry.get("status"),
                "outcome": outcome.get("outcome"),
                "reason": outcome.get("reason") or optimization_feedback.get("rejection_reason"),
                "correctness_passed": optimization_feedback.get("correctness_passed"),
                "accepted": optimization_feedback.get("accepted"),
                "improved": optimization_feedback.get("improved"),
                "candidate_metric": optimization_feedback.get("candidate_metric"),
                "baseline_metric": optimization_feedback.get("baseline_metric"),
                "relative_speedup": outcome.get("relative_speedup"),
                "generator_intent": (generator_action.get("action") or {}).get("implementation_intent")
                if isinstance(generator_action.get("action"), dict)
                else "",
                "generator_local_iteration_decision": deepcopy(
                    (generator_action.get("action") or {}).get("local_iteration_decision")
                )
                if isinstance(generator_action.get("action"), dict)
                else {},
                "generator_plan_intent": generator_plan.get("implementation_intent"),
                "basic_perception": {
                    key: deepcopy(basic_perception[key])
                    for key in (
                        "status",
                        "agent_summary",
                        "bottleneck_hints",
                        "performance_summary",
                        "correctness_summary",
                    )
                    if key in basic_perception
                },
            }
        )
    attempts = attempts[-limit:]
    latest = attempts[-1] if attempts else {}
    return {
        "schema_version": "generator_iteration_state_v1",
        "hypothesis_id": hypothesis_id,
        "attempt_index": len(attempts) + 1,
        "previous_attempt_count": len(attempts),
        "previous_attempts": attempts,
        "latest_attempt": latest,
        "agent_instruction": {
            "purpose": "Use same-hypothesis history for local code revision.",
            "must_decide": [
                "first_attempt",
                "local_patch_same_hypothesis",
                "local_performance_revision",
                "rebenchmark_or_minimal_revision",
                "expand_supported_hypothesis",
                "abandon_or_escalate",
            ],
            "do_not_restart_when": "previous_attempt_count > 0 unless local_iteration_decision.continuation_mode is abandon_or_escalate",
        },
    }


def _attach_generator_iteration_state(feedback, history):
    updated = deepcopy(feedback) if isinstance(feedback, dict) else {}
    state = _generator_iteration_state(history, updated)
    if not isinstance(state, dict):
        return updated
    updated["generator_iteration_state"] = deepcopy(state)
    evidence_packet = updated.get("evidence_packet")
    if isinstance(evidence_packet, dict):
        evidence_packet.setdefault("agent_trace", {})["generator_iteration_state"] = deepcopy(state)
    return updated


def _recent_basic_perceptions(history, *, limit=3):
    perceptions = []
    for entry in list(history or [])[-limit:]:
        if not isinstance(entry, dict):
            continue
        perception = entry.get("basic_perception")
        if isinstance(perception, dict):
            perceptions.append(deepcopy(perception))
    return perceptions[-limit:]


def _decision_agent_thoughts(agent_decision, *, limit=6):
    if not isinstance(agent_decision, dict):
        return []
    thoughts = []
    for thought in agent_decision.get("agent_thoughts") or []:
        if isinstance(thought, dict):
            thoughts.append(deepcopy(thought))
    return thoughts[-limit:]


def _append_agent_thought(entry, thought):
    if not isinstance(entry, dict) or not isinstance(thought, dict):
        return
    entry.setdefault("agent_thoughts", []).append(deepcopy(thought))


def _append_agent_thoughts(entry, thoughts):
    if not isinstance(entry, dict):
        return
    for thought in thoughts or []:
        _append_agent_thought(entry, thought)


def _append_agent_thought_to_feedback(feedback, thought):
    updated = deepcopy(feedback) if isinstance(feedback, dict) else {}
    if not isinstance(thought, dict):
        return updated
    evidence_packet = updated.setdefault("evidence_packet", {})
    if isinstance(evidence_packet, dict):
        agent_trace = evidence_packet.setdefault("agent_trace", {})
        agent_trace.setdefault("thoughts", [])
        agent_trace["thoughts"].append(deepcopy(thought))
    return updated


def _merge_planner_lesson_experience(existing, planner_lessons):
    merged = deepcopy(existing) if isinstance(existing, dict) else {}
    if not isinstance(planner_lessons, dict):
        return merged
    for key, value in planner_lessons.items():
        if isinstance(value, list):
            merged.setdefault(key, [])
            seen = {repr(item) for item in merged[key] if isinstance(merged[key], list)}
            for item in value:
                if repr(item) in seen:
                    continue
                merged[key].append(deepcopy(item))
                seen.add(repr(item))
        elif key not in merged:
            merged[key] = deepcopy(value)
    return merged


def _planner_memory_experience(memory_reading_result):
    payload = _unwrap_payload(memory_reading_result)
    retrieved_experience = payload.get("retrieved_experience")
    if not isinstance(retrieved_experience, dict):
        retrieved_experience = {}
    report = payload.get("memory_reading_report")
    if isinstance(report, dict):
        retrieved_experience = deepcopy(retrieved_experience)
        retrieved_experience["memory_reading_report"] = deepcopy(report)
    action_decision = payload.get("action_decision")
    if isinstance(action_decision, dict):
        retrieved_experience = deepcopy(retrieved_experience)
        retrieved_experience["memory_action_decision"] = deepcopy(action_decision)
    handoff = payload.get("handoff")
    if isinstance(handoff, dict):
        retrieved_experience = deepcopy(retrieved_experience)
        retrieved_experience["memory_resource_handoff"] = deepcopy(handoff)
    return retrieved_experience


def _generator_preflight_experience(generator_preflight_result):
    payload = _unwrap_payload(generator_preflight_result)
    retrieved_experience = payload.get("retrieved_resources")
    if not isinstance(retrieved_experience, dict):
        retrieved_experience = {}
    report = payload.get("resource_reading_report")
    if isinstance(report, dict):
        retrieved_experience = deepcopy(retrieved_experience)
        retrieved_experience["generator_preflight_report"] = deepcopy(report)
    action_decision = payload.get("action_decision")
    if isinstance(action_decision, dict):
        retrieved_experience = deepcopy(retrieved_experience)
        retrieved_experience["generator_preflight_action_decision"] = deepcopy(action_decision)
    handoff = payload.get("handoff")
    if isinstance(handoff, dict):
        retrieved_experience = deepcopy(retrieved_experience)
        retrieved_experience["generator_resource_handoff"] = deepcopy(handoff)
    return retrieved_experience


def _generator_preflight_knowledge(generator_preflight_result):
    payload = _unwrap_payload(generator_preflight_result)
    retrieved_resources = payload.get("retrieved_resources")
    if not isinstance(retrieved_resources, dict):
        retrieved_resources = {}
    retrieved_knowledge = {}
    if isinstance(retrieved_resources.get("entries"), list):
        retrieved_knowledge["entries"] = deepcopy(retrieved_resources["entries"])
    queries = []
    for observation in payload.get("tool_observations") or []:
        if not isinstance(observation, dict):
            continue
        if observation.get("tool") == "query_knowledge" and isinstance(observation.get("query"), dict):
            queries.append(deepcopy(observation["query"]))
    if queries:
        retrieved_knowledge["queries"] = queries
    report = payload.get("resource_reading_report")
    if isinstance(report, dict):
        retrieved_knowledge["generator_preflight_report"] = deepcopy(report)
    handoff = payload.get("handoff")
    if isinstance(handoff, dict):
        retrieved_knowledge["generator_resource_handoff"] = deepcopy(handoff)
    return retrieved_knowledge or None


def _should_run_generator_preflight(model, agent_decision, *, memory_guidance=True):
    if not memory_guidance or not is_llm_model(model):
        return False
    if not isinstance(agent_decision, dict):
        return False
    if str(agent_decision.get("next_action") or "").strip() in {"optimize", "rewrite"}:
        return False
    return str(agent_decision.get("next_action") or "").strip() in {"optimize", "rewrite"}


def _should_run_generator_plan_agent(model, agent_decision, *, memory_guidance=True):
    if not memory_guidance or not is_llm_model(model):
        return False
    if not isinstance(agent_decision, dict):
        return False
    return str(agent_decision.get("next_action") or "").strip() in {"optimize", "rewrite", "repair"}


def _should_run_generator_thought_agent(model, agent_decision, *, memory_guidance=True):
    if not memory_guidance or not is_llm_model(model):
        return False
    if isinstance(agent_decision, dict) and agent_decision.get("disable_generator_thought_agent") is True:
        return False
    return True


def _should_run_optimization_explorer_agent(model, agent_decision, *, memory_guidance=True):
    if not memory_guidance or not is_llm_model(model):
        return False
    if not isinstance(agent_decision, dict):
        return False
    return str(agent_decision.get("next_action") or "").strip() in {"optimize", "rewrite"}


def _should_run_optimization_episode_agent(model, agent_decision, *, memory_guidance=True):
    if not memory_guidance or not is_llm_model(model):
        return False
    if not isinstance(agent_decision, dict):
        return False
    if str(agent_decision.get("next_action") or "").strip() not in {"optimize", "rewrite"}:
        return False
    return agent_decision.get("disable_episode_agent") is not True


def _episode_operator_application(decision, candidate_plan, agent_decision, *, task_name, task_family, language, strategy):
    created_operator = decision.get("created_operator") if isinstance(decision.get("created_operator"), dict) else {}
    operator_action = operator_action_from_episode_decision(decision, language=language)
    operator_id = str(operator_action.get("operator_id") or created_operator.get("operator_id") or "").strip()
    if not operator_id:
        return None
    directive = decision.get("generator_directive") if isinstance(decision.get("generator_directive"), dict) else {}
    parent_candidate_id = (
        directive.get("parent_candidate_id")
        or candidate_plan.get("parent_candidate_id")
        or (agent_decision or {}).get("rollback_candidate_id")
    )
    baseline_candidate_id = (
        directive.get("safe_baseline_candidate_id")
        or candidate_plan.get("baseline_candidate_id")
        or (agent_decision or {}).get("rollback_candidate_id")
    )
    return {
        "schema_version": "variation_operator_application_v1",
        "operator_id": operator_id,
        "operator_type": "agent_created",
        "variation_operator": {
            "schema_version": "agent_created_variation_operator_v1",
            "operator_id": operator_id,
            "operator_type": "agent_operator_proposal",
            "display_name": operator_id,
            "purpose": str(created_operator.get("purpose") or operator_action.get("operator_hypothesis") or ""),
            "summary": str(created_operator.get("implementation_sketch") or operator_action.get("why_this_action") or ""),
            "expected_effect": str(created_operator.get("expected_hardware_effect") or operator_action.get("expected_hardware_effect") or ""),
            "risk_level": str(created_operator.get("risk_level") or operator_action.get("risk") or "medium"),
            "allowed_actions": ["optimize", "rewrite"],
        },
        "allowed_actions": ["optimize", "rewrite"],
        "operator_action": deepcopy(operator_action),
        "operator_params": deepcopy(
            operator_action.get("operator_params")
            if isinstance(operator_action.get("operator_params"), dict)
            else created_operator.get("operator_params")
            if isinstance(created_operator.get("operator_params"), dict)
            else {}
        ),
        "target_candidate_ids": [parent_candidate_id] if parent_candidate_id else [],
        "parent_candidate_id": parent_candidate_id,
        "baseline_candidate_id": baseline_candidate_id,
        "next_action": "optimize",
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "strategy": strategy,
        "expected_effect": str(created_operator.get("expected_hardware_effect") or operator_action.get("expected_hardware_effect") or ""),
        "risk_level": str(created_operator.get("risk_level") or operator_action.get("risk") or "medium"),
        "status": "planned",
        "operator_lineage": {
            "source": "optimization_episode_agent",
            "episode_action": decision.get("action"),
            "operator_action_name": operator_action.get("raw_agent_action_name"),
            "canonical_tags": list(operator_action.get("canonical_tags") or []),
            "operator_ledger_effect": operator_action.get("operator_ledger_effect"),
            "base_operator_ids": list(operator_action.get("base_operator_ids") or []),
            "hypothesis_id": (decision.get("selected_hypothesis") or {}).get("hypothesis_id")
            if isinstance(decision.get("selected_hypothesis"), dict)
            else None,
        },
    }


def _episode_search_hypotheses(decision):
    hypothesis = decision.get("selected_hypothesis") if isinstance(decision.get("selected_hypothesis"), dict) else {}
    hypothesis_id = str(hypothesis.get("hypothesis_id") or "").strip()
    if not hypothesis_id:
        return None
    return {
        "schema_version": "search_hypotheses_v1",
        "prior_outcomes_used": [],
        "hypotheses": [
            {
                "hypothesis_id": hypothesis_id,
                "claim": str(hypothesis.get("claim") or ""),
                "why": str(decision.get("rationale") or ""),
                "evidence_used": ["optimization_episode_agent"],
                "proposed_experiments": [str(decision.get("action") or "")],
                "expected_signal": str(hypothesis.get("expected_signal") or ""),
                "risks": list((decision.get("generator_directive") or {}).get("correctness_risks") or [])
                if isinstance(decision.get("generator_directive"), dict)
                else [],
                "prune_when": list(hypothesis.get("prune_when") or []),
                "expand_when": list(hypothesis.get("expand_when") or []),
                "new_operator_candidates": [],
            }
        ],
        "search_policy": {
            "next_hypothesis_id": hypothesis_id,
            "selection_reason": str(decision.get("rationale") or ""),
            "exploration_mode": "agent_owned_episode",
            "when_to_expand": "; ".join(list(hypothesis.get("expand_when") or [])),
            "when_to_abandon": "; ".join(list(hypothesis.get("prune_when") or [])),
        },
    }


def _episode_generator_plan(decision, operator_application):
    directive = decision.get("generator_directive") if isinstance(decision.get("generator_directive"), dict) else {}
    return {
        "schema_version": "generator_plan_v1",
        "parent_candidate_id": str(directive.get("parent_candidate_id") or operator_application.get("parent_candidate_id") or ""),
        "safe_baseline_candidate_id": str(directive.get("safe_baseline_candidate_id") or operator_application.get("baseline_candidate_id") or ""),
        "operator_id": str(operator_application.get("operator_id") or ""),
        "implementation_intent": str(directive.get("implementation_intent") or ""),
        "contract_requirements": list(directive.get("contract_requirements") or []),
        "evidence_used": ["optimization_episode_agent"],
        "code_change_plan": list(directive.get("code_change_plan") or []),
        "performance_hypothesis": str(directive.get("performance_hypothesis") or ""),
        "correctness_risks": list(directive.get("correctness_risks") or []),
        "avoid_repeating": list(directive.get("avoid_repeating") or []),
        "fusion_plan": deepcopy(directive.get("fusion_plan") or {}),
        "fusion_rationale": str(directive.get("fusion_rationale") or ""),
        "expected_effect": str(operator_application.get("expected_effect") or ""),
        "handoff_to_generator": str(directive.get("handoff_to_generator") or ""),
        "confidence": str(decision.get("confidence") or "low"),
    }


def _apply_episode_decision_to_feedback(candidate_feedback, decision, candidate_plan, agent_decision, *, task_name, task_family, language):
    feedback = deepcopy(candidate_feedback) if isinstance(candidate_feedback, dict) else {}
    strategy = candidate_plan.get("strategy") if isinstance(candidate_plan, dict) else None
    operator_application = _episode_operator_application(
        decision,
        candidate_plan if isinstance(candidate_plan, dict) else {},
        agent_decision if isinstance(agent_decision, dict) else {},
        task_name=task_name,
        task_family=task_family,
        language=language,
        strategy=strategy,
    )
    feedback["optimization_episode"] = deepcopy(decision)
    feedback["operator_action"] = operator_action_from_episode_decision(decision, language=language)
    if operator_application:
        feedback["operator_application"] = deepcopy(operator_application)
        feedback["variation_operator_id"] = operator_application.get("operator_id")
        feedback["variation_operator"] = deepcopy(operator_application.get("variation_operator"))
        feedback["generator_plan"] = _episode_generator_plan(decision, operator_application)
    search_hypotheses = _episode_search_hypotheses(decision)
    if search_hypotheses:
        feedback["search_hypotheses"] = search_hypotheses
        feedback = attach_optimization_hypothesis_to_feedback(
            feedback,
            search_hypotheses=search_hypotheses,
            prior_outcomes=feedback.get("prior_hypothesis_outcomes") if isinstance(feedback.get("prior_hypothesis_outcomes"), list) else None,
            source="optimization_episode_agent",
        )
    evidence_packet = feedback.get("evidence_packet")
    if isinstance(evidence_packet, dict):
        agent_trace = evidence_packet.setdefault("agent_trace", {})
        agent_trace["optimization_episode"] = deepcopy(decision)
        if operator_application:
            agent_trace["operator_application"] = deepcopy(operator_application)
            agent_trace["operator_action"] = deepcopy(feedback["operator_action"])
            agent_trace["generator_plan"] = deepcopy(feedback["generator_plan"])
        if search_hypotheses:
            agent_trace["search_hypotheses"] = deepcopy(search_hypotheses)
    return feedback


def _execute_episode_resource_requests(decision, candidate_feedback=None):
    requests = [request for request in (decision.get("resource_requests") or []) if isinstance(request, dict)]
    resource_execution_entries = []
    payloads_by_kind = {
        "manifest": [],
        "knowledge": [],
        "experience": [],
        "primitive_catalog": [],
        "performance_observation": [],
        "runtime_environment_observation": [],
        "tensor_workload_observation": [],
        "candidate_source_observation": [],
        "benchmark_stability_observation": [],
    }
    observations = []
    for request_index, request in enumerate(requests):
        tool_name = request.get("tool_name")
        if tool_name in _CONTEXT_INSPECTION_TOOLS:
            arguments = request.get("arguments") if isinstance(request.get("arguments"), dict) else {}
            schema_error = _validate_resource_arguments(tool_name, arguments)
            payload_kind = (_resource_tool_specs().get(tool_name) or {}).get("payload_kind")
            if schema_error:
                payload_info = None
                execution_entry = _resource_execution_entry(
                    request_index=request_index,
                    tool_name=tool_name,
                    arguments=arguments,
                    status="schema_invalid",
                    failure_reason="schema_invalid",
                    error=schema_error,
                    stage=tool_name,
                    payload_kind=payload_kind,
                    raw_request=request,
                )
            else:
                try:
                    result = _execute_context_inspection_tool(tool_name, arguments, candidate_feedback)
                except Exception as exc:
                    result = ToolResult(ok=False, stage=tool_name, error=str(exc))
                payload = getattr(result, "payload", None)
                if not getattr(result, "ok", False):
                    payload_info = None
                    execution_entry = _resource_execution_entry(
                        request_index=request_index,
                        tool_name=tool_name,
                        arguments=arguments,
                        status="failed",
                        failure_reason="tool_exception",
                        error=getattr(result, "error", None),
                        stage=tool_name,
                        payload_kind=payload_kind,
                        raw_request=request,
                    )
                else:
                    payload_info = {"arguments": deepcopy(arguments), "payload": deepcopy(payload)}
                    execution_entry = _resource_execution_entry(
                        request_index=request_index,
                        tool_name=tool_name,
                        arguments=arguments,
                        ok=True,
                        status="success",
                        stage=tool_name,
                        payload_kind=payload_kind,
                        payload_available=True,
                        raw_request=request,
                    )
        else:
            payload_info, execution_entry = _execute_resource_request(request, request_index)
        execution_entry = deepcopy(execution_entry)
        execution_entry["reason"] = str(request.get("reason") or "")
        resource_execution_entries.append(execution_entry)
        observation = deepcopy(execution_entry)
        if payload_info is not None:
            payload_kind = execution_entry.get("payload_kind")
            if payload_kind in payloads_by_kind:
                payloads_by_kind[payload_kind].append(payload_info)
            observation["payload"] = deepcopy(payload_info.get("payload"))
        observations.append(observation)
    return {
        "schema_version": "optimization_episode_resource_observations_v1",
        "resource_execution": _build_resource_execution(resource_execution_entries, len(requests)),
        "observations": observations,
        "retrieved_manifest": _merge_retrieved_single_resource(payloads_by_kind["manifest"]),
        "retrieved_knowledge": _merge_retrieved_knowledge(payloads_by_kind["knowledge"]),
        "retrieved_experience": _merge_retrieved_experience(payloads_by_kind["experience"]),
        "retrieved_primitive_catalog": _merge_retrieved_primitive_catalog(payloads_by_kind["primitive_catalog"]),
        "retrieved_performance_observations": deepcopy(payloads_by_kind["performance_observation"]),
        "retrieved_third_layer_observations": deepcopy(
            payloads_by_kind["runtime_environment_observation"]
            + payloads_by_kind["tensor_workload_observation"]
            + payloads_by_kind["candidate_source_observation"]
            + payloads_by_kind["benchmark_stability_observation"]
        ),
    }


def _merge_episode_resource_into_feedback(candidate_feedback, decision, resource_result):
    feedback = deepcopy(candidate_feedback) if isinstance(candidate_feedback, dict) else {}
    evidence_packet = feedback.setdefault("evidence_packet", {})
    agent_trace = evidence_packet.setdefault("agent_trace", {})
    step = {
        "decision": deepcopy(decision),
        "resource_execution": deepcopy(resource_result.get("resource_execution") or {}),
        "observations": deepcopy(resource_result.get("observations") or []),
    }
    agent_trace.setdefault("optimization_episode_resource_steps", []).append(step)
    agent_trace["optimization_episode_resource_observations"] = deepcopy(
        agent_trace.get("optimization_episode_resource_observations") or []
    )
    agent_trace["optimization_episode_resource_observations"].extend(deepcopy(resource_result.get("observations") or []))
    performance_observations = resource_result.get("retrieved_performance_observations") or []
    if performance_observations:
        feedback["performance_observations"] = deepcopy(performance_observations)
        agent_trace["performance_observations"] = deepcopy(performance_observations)
    third_layer_observations = resource_result.get("retrieved_third_layer_observations") or []
    if third_layer_observations:
        feedback["third_layer_observations"] = deepcopy(third_layer_observations)
        agent_trace["third_layer_observations"] = deepcopy(third_layer_observations)

    merge_targets = [
        ("retrieved_manifest", "manifest"),
        ("retrieved_knowledge", "knowledge"),
        ("retrieved_experience", "experience"),
        ("retrieved_primitive_catalog", "primitive_catalog"),
    ]
    for source_key, packet_key in merge_targets:
        value = resource_result.get(source_key)
        if value is None:
            continue
        feedback[source_key] = deepcopy(value)
        evidence_packet[packet_key] = deepcopy(value)
    return feedback


def _merge_generator_thought_into_feedback(candidate_feedback, generator_thought_result):
    feedback = deepcopy(candidate_feedback) if isinstance(candidate_feedback, dict) else {}
    if not getattr(generator_thought_result, "ok", False):
        return feedback, None
    generator_thought_action = generator_thought_action_from_result(generator_thought_result)
    existing_generator_plan = feedback.get("generator_plan") if isinstance(feedback.get("generator_plan"), dict) else {}
    if (
        isinstance(generator_thought_action.get("action"), dict)
        and not isinstance(generator_thought_action["action"].get("fusion_plan"), dict)
    ):
        generator_thought_action["action"]["fusion_plan"] = deepcopy(existing_generator_plan.get("fusion_plan") or {})
    if isinstance(generator_thought_action.get("action"), dict) and not str(
        generator_thought_action["action"].get("fusion_rationale") or ""
    ).strip():
        generator_thought_action["action"]["fusion_rationale"] = str(existing_generator_plan.get("fusion_rationale") or "")
    agent_thought = (generator_thought_result.payload or {}).get("agent_thought")
    feedback["generator_thought_action"] = deepcopy(generator_thought_action)
    evidence_packet = feedback.setdefault("evidence_packet", {})
    agent_trace = evidence_packet.setdefault("agent_trace", {})
    agent_trace["generator_thought_action"] = deepcopy(generator_thought_action)
    if isinstance(agent_thought, dict):
        agent_trace.setdefault("thoughts", [])
        agent_trace["thoughts"].append(deepcopy(agent_thought))
    return feedback, agent_thought


def _merge_critic_thought_into_history_entry(entry, critic_thought_result):
    if not isinstance(entry, dict):
        return None
    if critic_thought_result is not None:
        entry["critic_thought"] = _snapshot_tool_result(critic_thought_result)
    if not getattr(critic_thought_result, "ok", False):
        return None
    critic_thought_action = critic_thought_action_from_result(critic_thought_result)
    agent_thought = (critic_thought_result.payload or {}).get("agent_thought")
    entry["critic_thought_action"] = deepcopy(critic_thought_action)
    _append_agent_thought(entry, agent_thought)
    evidence_packet = entry.get("evidence_packet")
    if isinstance(evidence_packet, dict):
        agent_trace = evidence_packet.setdefault("agent_trace", {})
        agent_trace["critic_thought_action"] = deepcopy(critic_thought_action)
        if isinstance(agent_thought, dict):
            agent_trace.setdefault("thoughts", [])
            agent_trace["thoughts"].append(deepcopy(agent_thought))
    return agent_thought


def _episode_decision_needs_resource_loop(decision):
    if not isinstance(decision, dict):
        return False
    if str(decision.get("action") or "") in {"read_memory", "read_knowledge", "inspect_benchmark", "inspect_performance"}:
        return bool(decision.get("resource_requests"))
    return False


def _run_optimization_episode_loop(
    *,
    task_name,
    task_family,
    language,
    objective,
    model,
    candidate_plan,
    candidate_feedback,
    active_agent_decision,
    memory_guidance=True,
    max_steps=2,
):
    if not _should_run_optimization_episode_agent(model, active_agent_decision, memory_guidance=memory_guidance):
        return None, candidate_feedback
    current_feedback = candidate_feedback
    final_result = None
    for _step_index in range(max(1, max_steps)):
        final_result = _run_agent_tool_call(
            "optimization_episode_agent",
            run_optimization_episode_agent,
            task_name=task_name,
            task_family=task_family,
            language=language,
            objective=objective,
            strategy=candidate_plan.get("strategy"),
            candidate_plan=candidate_plan,
            generation_feedback=current_feedback,
            agent_decision=active_agent_decision,
        )
        if not getattr(final_result, "ok", False):
            return final_result, current_feedback
        episode_decision = episode_decision_from_result(final_result)
        current_feedback = _append_agent_thought_to_feedback(
            current_feedback,
            (final_result.payload or {}).get("agent_thought"),
        )
        if not _episode_decision_needs_resource_loop(episode_decision):
            return final_result, _apply_episode_decision_to_feedback(
                current_feedback,
                episode_decision,
                candidate_plan,
                active_agent_decision,
                task_name=task_name,
                task_family=task_family,
                language=language,
            )
        resource_result = _execute_episode_resource_requests(episode_decision, current_feedback)
        current_feedback = _merge_episode_resource_into_feedback(current_feedback, episode_decision, resource_result)
    return final_result, current_feedback


def _should_run_reflection_lesson_agent(model, *, memory_guidance=True):
    return bool(memory_guidance and is_llm_model(model))


def _planner_resource_tool_contract():
    return {
        "query_experience": {
            "tool": "query_experience",
            "required_query_fields": ["task_family"],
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
        },
        "query_knowledge": {
            "tool": "query_knowledge",
            "required_query_fields": ["task_family"],
            "semantic_query_fields_for_agent_reasoning": ["task_family", "language", "error_type", "tags", "limit"],
        },
        "read_reference": {
            "tool": "read_reference",
            "required_query_fields": ["task_name"],
            "semantic_query_fields_for_agent_reasoning": ["task_name", "language"],
        },
        "read_manifest": {
            "tool": "read_manifest",
            "required_query_fields": ["task_name"],
            "semantic_query_fields_for_agent_reasoning": ["task_name", "tier"],
        },
        "query_primitive_catalog": {
            "tool": "query_primitive_catalog",
            "required_query_fields": [],
            "semantic_query_fields_for_agent_reasoning": ["task_name", "language", "fusion_stage", "primitive_ids"],
        },
    }


def _planner_resource_allowed_query_keys(tool_name):
    return {
        "read_reference": {"task_name", "language"},
        "read_manifest": {"task_name", "tier"},
        "query_knowledge": {"task_family", "language", "error_type", "limit", "tags", "store_path"},
        "query_experience": {
            "task_family",
            "error_type",
            "limit",
            "store_path",
            "task_name",
            "operator_id",
            "outcome",
            "record_kinds",
            "bottleneck_type",
            "candidate_id",
            "baseline_candidate_id",
            "metric_context",
        },
        "query_primitive_catalog": {"task_name", "language", "fusion_stage", "primitive_ids"},
    }.get(tool_name, set())


def _execute_planner_resource_action(action):
    tool_name = str(action.get("tool_name") or "query_experience")
    raw_arguments = deepcopy(action.get("query") if isinstance(action.get("query"), dict) else {})
    allowed_keys = _planner_resource_allowed_query_keys(tool_name)
    arguments = {key: value for key, value in raw_arguments.items() if key in allowed_keys}
    payload_info, execution_entry = _execute_resource_request(
        {"tool_name": tool_name, "arguments": arguments},
        request_index=0,
    )
    payload = deepcopy(payload_info.get("payload")) if isinstance(payload_info, dict) else {}
    observation = {
        "tool": tool_name,
        "ok": bool(execution_entry.get("ok")),
        "status": execution_entry.get("status"),
        "error": execution_entry.get("error"),
        "payload_kind": execution_entry.get("payload_kind"),
        "query_intent": action.get("query_intent"),
        "query_text": action.get("query_text"),
        "target_record_kinds": list(action.get("target_record_kinds") or []),
        "expected_signal": action.get("expected_signal"),
        "how_result_will_be_used": action.get("how_result_will_be_used"),
        "follow_up_if_insufficient": action.get("follow_up_if_insufficient"),
        "query": arguments,
        "payload": payload,
        "raw_payload": payload,
        "execution": deepcopy(execution_entry),
    }
    if isinstance(payload_info, dict) and payload_info.get("source_kind"):
        observation["source_kind"] = payload_info["source_kind"]
    return observation


def run_planner_resource_action_loop(
    *,
    task_name,
    task_family,
    language,
    task_context=None,
    agent_decision=None,
    critic_feedback=None,
    population_summary=None,
    selection_summary=None,
    action_backend=None,
    max_steps=3,
):
    role_context = {
        "task_context": deepcopy(task_context) if isinstance(task_context, dict) else {},
        "agent_decision": deepcopy(agent_decision) if isinstance(agent_decision, dict) else {},
        "critic_feedback": deepcopy(critic_feedback) if isinstance(critic_feedback, dict) else {},
        "population_summary": deepcopy(population_summary) if isinstance(population_summary, dict) else {},
        "selection_summary": deepcopy(selection_summary) if isinstance(selection_summary, dict) else {},
        "planner_resource_requests": deepcopy((agent_decision or {}).get("resource_requests") or [])
        if isinstance(agent_decision, dict)
        else [],
    }
    default_query = {
        "task_family": task_family,
        "task_name": task_name,
        "language": language,
        "error_type": (critic_feedback or {}).get("error_type") if isinstance(critic_feedback, dict) else None,
        "limit": 2,
    }
    kwargs = {
        "resource_kind": "planner_resource",
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "stage": "before_planner_decision",
        "role_context": role_context,
        "tool_contract": _planner_resource_tool_contract(),
        "execute_search_action": _execute_planner_resource_action,
        "action_schema": resource_action_schema(tool_names=list(_planner_resource_tool_contract().keys())),
        "role_name": "planner_resource_agent",
        "default_tool_name": "query_experience",
        "default_query": default_query,
        "max_steps": max_steps,
    }
    if action_backend is not None:
        kwargs["action_backend"] = action_backend
    result = run_resource_search_session(**kwargs)
    return ToolResult(
        ok=result.ok,
        stage="planner_resource_action_loop",
        payload=deepcopy(result.payload),
        error=result.error,
    )


def _planner_resource_payloads(observations, payload_kind):
    payloads = []
    for observation in observations or []:
        if not isinstance(observation, dict) or observation.get("payload_kind") != payload_kind:
            continue
        payload = observation.get("payload")
        if not isinstance(payload, dict):
            continue
        payload_info = {"arguments": deepcopy(observation.get("query") or {}), "payload": deepcopy(payload)}
        if observation.get("source_kind"):
            payload_info["source_kind"] = observation.get("source_kind")
        payloads.append(payload_info)
    return payloads


def _retrieval_phase_from_planner_resource_loop(loop_result):
    snapshot = _snapshot_tool_result(loop_result)
    payload = snapshot["payload"] if snapshot["ok"] else {}
    observations = list(payload.get("tool_observations") or [])
    execution_entries = []
    for index, observation in enumerate(observations):
        execution_entry = deepcopy(observation.get("execution") or {})
        if execution_entry:
            execution_entry["request_index"] = index
            execution_entries.append(execution_entry)
    return {
        "stage": snapshot.get("stage"),
        "ok": snapshot.get("ok"),
        "payload": {
            "task_name": payload.get("task_name"),
            "resource_kind": payload.get("resource_kind"),
            "status": payload.get("status"),
            "source": "planner.resource_action_loop",
            "action_decision": deepcopy(payload.get("action_decision") or {}),
            "resource_actions": deepcopy(payload.get("resource_actions") or []),
            "resource_reading_report": deepcopy(payload.get("resource_reading_report") or {}),
            "handoff": deepcopy(payload.get("handoff") or {}),
        },
        "error": snapshot.get("error"),
        "resource_execution": _build_resource_execution(execution_entries, len(execution_entries)),
        "retrieved_manifest": _merge_retrieved_single_resource(_planner_resource_payloads(observations, "manifest")),
        "retrieved_knowledge": _merge_retrieved_knowledge(_planner_resource_payloads(observations, "knowledge")),
        "retrieved_experience": _merge_retrieved_experience(_planner_resource_payloads(observations, "experience")),
        "retrieved_primitive_catalog": _merge_retrieved_primitive_catalog(
            _planner_resource_payloads(observations, "primitive_catalog")
        ),
        "planner_resource_report": deepcopy(payload.get("resource_reading_report") or {}),
        "planner_resource_handoff": deepcopy(payload.get("handoff") or {}),
        "planner_resource_actions": deepcopy(payload.get("resource_actions") or []),
    }


def _should_run_planner_resource_action_loop(model, *, memory_guidance=True, action_backend=None):
    return bool(memory_guidance and action_backend is not None)


def _agent_decision_requests_planner_resource_loop(agent_decision):
    if not isinstance(agent_decision, dict):
        return False
    return bool(
        agent_decision.get("use_resource_action_loop")
        or agent_decision.get("planner_resource_action_loop")
        or agent_decision.get("resource_action_loop")
    )


def _execute_generator_preflight_action(action, *, task_family, language):
    tool_name = str(action.get("tool_name") or "")
    query = action.get("query") if isinstance(action.get("query"), dict) else {}
    if tool_name == "query_knowledge":
        query_result = query_knowledge(
            task_family=query.get("task_family") or task_family,
            language=query.get("language") or language,
            error_type=query.get("error_type"),
            limit=query.get("limit") or 2,
            tags=query.get("tags"),
        )
        observation_payload = deepcopy(query_result.payload) if getattr(query_result, "ok", False) else {}
        return {
            "tool": "query_knowledge",
            "ok": bool(getattr(query_result, "ok", False)),
            "error": getattr(query_result, "error", None),
            "query_intent": action.get("query_intent"),
            "query_text": action.get("query_text"),
            "target_record_kinds": list(action.get("target_record_kinds") or []),
            "expected_signal": action.get("expected_signal"),
            "how_result_will_be_used": action.get("how_result_will_be_used"),
            "follow_up_if_insufficient": action.get("follow_up_if_insufficient"),
            "query": deepcopy(query),
            "payload": deepcopy(observation_payload),
            "raw_payload": observation_payload,
        }
    if tool_name != "query_experience":
        return {
            "tool": action.get("tool_name"),
            "ok": False,
            "error": "unsupported_generator_preflight_tool",
            "query": deepcopy(action.get("query") or {}),
            "payload": {},
            "raw_payload": {},
        }
    query_result = query_experience(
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
    compact_payload = {}
    for key, value in observation_payload.items():
        if isinstance(value, list):
            compact_payload[key] = deepcopy(value[:3])
        else:
            compact_payload[key] = deepcopy(value)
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
        "payload": compact_payload,
        "raw_payload": observation_payload,
    }


def run_generator_preflight_resource_session(
    *,
    task_name,
    task_family,
    language,
    task_context=None,
    critic_feedback=None,
    population_summary=None,
    selection_summary=None,
    agent_decision=None,
    retrieval_phase=None,
    agent_trajectory=None,
    max_steps=2,
):
    role_context = {
        "task_context": deepcopy(task_context) if isinstance(task_context, dict) else {},
        "critic_feedback": deepcopy(critic_feedback) if isinstance(critic_feedback, dict) else {},
        "population_summary": deepcopy(population_summary) if isinstance(population_summary, dict) else {},
        "selection_summary": deepcopy(selection_summary) if isinstance(selection_summary, dict) else {},
        "agent_decision": deepcopy(agent_decision) if isinstance(agent_decision, dict) else {},
        "retrieval_phase": deepcopy(retrieval_phase) if isinstance(retrieval_phase, dict) else {},
        "agent_trajectory": deepcopy(agent_trajectory) if isinstance(agent_trajectory, dict) else {},
    }
    default_query = {
        "task_family": task_family,
        "task_name": task_name,
        "language": language,
        "error_type": (critic_feedback or {}).get("error_type") if isinstance(critic_feedback, dict) else None,
        "operator_id": (agent_decision or {}).get("variation_operator_id") if isinstance(agent_decision, dict) else None,
        "limit": 2,
    }
    result = run_resource_search_session(
        resource_kind="generator_preflight",
        task_name=task_name,
        task_family=task_family,
        language=language,
        stage="before_generator",
        role_context=role_context,
        tool_contract={
            "query_experience": {
                "tool": "query_experience",
                "required_query_fields": ["task_family"],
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
            },
            "query_knowledge": {
                "tool": "query_knowledge",
                "required_query_fields": ["task_family", "language"],
                "semantic_query_fields_for_agent_reasoning": [
                    "task_family",
                    "language",
                    "error_type",
                    "tags",
                    "limit",
                ],
            },
        },
        execute_search_action=lambda action: _execute_generator_preflight_action(action, task_family=task_family, language=language),
        action_schema=resource_action_schema(tool_names=["query_experience", "query_knowledge"]),
        role_name="generator_preflight_resource_agent",
        default_tool_name="query_experience",
        default_query=default_query,
        max_steps=max_steps,
    )
    return ToolResult(
        ok=result.ok,
        stage="generator_preflight_resource_session",
        payload=deepcopy(result.payload),
        error=result.error,
    )


def _plan_and_execute_retrieval_phase(
    *,
    task_name,
    model,
    language,
    task_context,
    agent_decision,
    critic_feedback,
    population_summary,
    selection_summary,
    action_backend=None,
    memory_guidance=True,
):
    task_family = (
        (task_context or {}).get("task_family")
        or (agent_decision or {}).get("task_family")
        or _task_family_for_op(task_name)
    )
    if (
        _should_run_planner_resource_action_loop(model, memory_guidance=memory_guidance, action_backend=action_backend)
        or (memory_guidance and is_llm_model(model) and _agent_decision_requests_planner_resource_loop(agent_decision))
    ):
        loop_result = _run_agent_tool_call(
            "planner_resource_action_loop",
            run_planner_resource_action_loop,
            task_name=task_name,
            task_family=task_family,
            language=language,
            task_context=task_context,
            agent_decision=agent_decision,
            critic_feedback=critic_feedback,
            population_summary=population_summary,
            selection_summary=selection_summary,
            action_backend=action_backend,
        )
        if getattr(loop_result, "ok", False):
            retrieval_phase = _retrieval_phase_from_planner_resource_loop(loop_result)
            retrieval_phase["executed"] = True
            return retrieval_phase

    resource_requests = list((agent_decision or {}).get("resource_requests") or [])
    notes = list((agent_decision or {}).get("resource_request_notes") or [])
    if not notes:
        seen_notes = set()
        for request in resource_requests:
            if not isinstance(request, dict):
                continue
            reason = request.get("reason")
            if reason and reason not in seen_notes:
                seen_notes.add(reason)
                notes.append(str(reason))
    retrieval_result = ToolResult(
        ok=True,
        stage="planner_resource_requests",
        payload={
            "task_name": task_name,
            "language": language,
            "tool_calls": resource_requests,
            "notes": notes,
            "source": "planner.resource_requests",
        },
    )
    retrieval_phase = _execute_retrieval_phase(retrieval_result, task_context=task_context)
    retrieval_phase["executed"] = True
    return retrieval_phase


def _planner_failure_summary(snapshot):
    if snapshot is None:
        return None

    payload = snapshot.get("payload") if isinstance(snapshot, dict) else None
    if not isinstance(payload, dict):
        payload = {}

    source = payload.get("record") if isinstance(payload.get("record"), dict) else payload

    failure_summary = source.get("failure_summary") if isinstance(source, dict) else None
    if isinstance(failure_summary, dict):
        return deepcopy(failure_summary)

    status = (source.get("status") if isinstance(source, dict) else None) or snapshot.get("status")
    error_message = (
        (source.get("error_message") if isinstance(source, dict) else None)
        or (source.get("failure_summary_text") if isinstance(source, dict) else None)
        or (source.get("compile_info") if isinstance(source, dict) else None)
        or (source.get("correctness_info") if isinstance(source, dict) else None)
        or snapshot.get("error")
    )

    summary = {
        "status": status,
        "stage": snapshot.get("stage"),
        "error_message": error_message,
    }

    error_type = source.get("error_type") if isinstance(source, dict) else None
    if error_type is None:
        if status == "compile_failed":
            error_type = "compile_error"
        elif status == "correctness_failed":
            error_type = "correctness_error"
        elif snapshot.get("ok") is False:
            error_type = "tool_error"

    if error_type is not None:
        summary["error_type"] = error_type

    return summary


def _candidate_store_payload(store, *, active_candidate_ids=None, population_update=None):
    def _candidate_tile_fusion_summary(candidate_id):
        if not candidate_id:
            return None
        try:
            candidate = deepcopy(store.get_candidate(candidate_id))
        except KeyError:
            return None
        return {
            "candidate_id": candidate.get("candidate_id"),
            "parent_candidate_id": candidate.get("parent_candidate_id"),
            "candidate_kind": candidate.get("candidate_kind"),
            "lifecycle_stage": candidate.get("lifecycle_stage"),
            "tile_graph": deepcopy(candidate.get("tile_graph") or {}),
            "tile_community": deepcopy(candidate.get("tile_community") or {}),
            "fusion_plan": deepcopy(candidate.get("fusion_plan") or {}),
            "generated_implementation": deepcopy(candidate.get("generated_implementation") or {}),
            "measurement": deepcopy(candidate.get("measurement") or {}),
            "lesson": deepcopy(candidate.get("lesson") or {}),
        }

    global_population = PopulationView.from_store(store, label="global")
    active_population = (
        PopulationView(store, candidate_ids=active_candidate_ids, label="active")
        if active_candidate_ids is not None
        else global_population
    )
    global_population_summary = global_population.to_summary()
    best_candidate = select_best_candidate(active_population)
    best_correct_candidate = select_best_correct_candidate(active_population)
    seed_candidates = select_seed_candidates(active_population, limit=3)
    seed_candidate_ids = [candidate["candidate_id"] for candidate in seed_candidates]
    correct_candidate_ids = [
        candidate["candidate_id"]
        for candidate in active_population.list_candidates()
        if (candidate.get("evaluation_summary") or {}).get("correctness_passed") is True
    ]
    correct_checkpoints = store.list_correct_checkpoints()
    islands = {}
    island_selections = {}
    for island_id in store.list_islands():
        island_population = PopulationView.from_store(store, island_id=island_id, label=island_id)
        island_best = select_best_candidate(island_population)
        island_best_correct = select_best_correct_candidate(island_population)
        island_seeds = select_seed_candidates(island_population, limit=3)
        island_seed_candidate_ids = [candidate["candidate_id"] for candidate in island_seeds]
        islands[island_id] = island_population.to_summary()
        island_selections[island_id] = {
            "best_candidate_id": island_best["candidate_id"] if island_best else None,
            "best_correct_candidate_id": island_best_correct["candidate_id"] if island_best_correct else None,
            "seed_candidate_ids": island_seed_candidate_ids,
            "top_k_candidate_ids": island_seed_candidate_ids,
        }

    population_summary = {
        "task_name": store.task_name,
        "language": store.language,
        "task_family": store.task_family,
        "total_candidates": global_population.size(),
        "active_population_size": active_population.size(),
        "active_candidate_ids": active_population.candidate_ids,
        "archived_candidate_ids": list((population_update or {}).get("archived_candidate_ids") or []),
        "has_correct_candidate": bool(correct_candidate_ids),
        "correct_candidate_ids": correct_candidate_ids,
        "correct_checkpoints": correct_checkpoints,
        "best_correct_candidate_id": best_correct_candidate["candidate_id"] if best_correct_candidate else None,
        "island_count": len(islands),
        "latest_generation_round": global_population.latest_generation_round(),
        "lineage_roots": active_population.lineage_root_ids(),
        "islands": islands,
        "candidate_kinds": deepcopy(global_population_summary.get("candidate_kinds") or {}),
        "lifecycle_stage_counts": deepcopy(global_population_summary.get("lifecycle_stage_counts") or {}),
    }
    if isinstance((population_update or {}).get("lineage_state"), dict):
        population_summary["lineage_state"] = deepcopy(population_update["lineage_state"])
    if isinstance((population_update or {}).get("optimization_state_machine"), dict):
        population_summary["optimization_state_machine"] = deepcopy(population_update["optimization_state_machine"])
    selection_summary = {
        "best_candidate_id": best_candidate["candidate_id"] if best_candidate else None,
        "best_correct_candidate_id": best_correct_candidate["candidate_id"] if best_correct_candidate else None,
        "seed_candidate_ids": seed_candidate_ids,
        "top_k_candidate_ids": seed_candidate_ids,
        "island_selections": island_selections,
    }
    if isinstance((population_update or {}).get("lineage_state"), dict):
        selection_summary["best_to_continue_candidate_id"] = population_update["lineage_state"].get(
            "best_to_continue_candidate_id"
        )
    focus_candidate_id = (
        selection_summary.get("best_candidate_id")
        or (active_population.candidate_ids[-1] if active_population.candidate_ids else None)
        or (global_population.candidate_ids[-1] if global_population.candidate_ids else None)
    )
    focus_candidate_parent_id = None
    if focus_candidate_id:
        focus_candidate_summary = _candidate_tile_fusion_summary(focus_candidate_id) or {}
        parent_candidate_id = focus_candidate_summary.get("parent_candidate_id")
        parent_candidate = _candidate_tile_fusion_summary(parent_candidate_id) if parent_candidate_id else None
        if isinstance(parent_candidate, dict) and (parent_candidate.get("measurement") or {}).get("correctness_passed") is True:
            focus_candidate_parent_id = parent_candidate_id
    safe_baseline_candidate_id = (
        focus_candidate_parent_id
        or selection_summary.get("best_correct_candidate_id")
        or selection_summary.get("best_candidate_id")
        or focus_candidate_id
    )
    target_candidate_ids = list(selection_summary.get("seed_candidate_ids") or [])
    if not target_candidate_ids and focus_candidate_id:
        target_candidate_ids = [focus_candidate_id]
    population_summary["tile_fusion_state"] = {
        "schema_version": TILE_FUSION_AGENT_STATE_SCHEMA_VERSION,
        "focus_candidate_id": focus_candidate_id,
        "safe_baseline_candidate_id": safe_baseline_candidate_id,
        "target_candidate_ids": target_candidate_ids,
        "active_candidate_ids": list(active_population.candidate_ids),
        "candidate_kinds": deepcopy(population_summary.get("candidate_kinds") or {}),
        "lifecycle_stage_counts": deepcopy(population_summary.get("lifecycle_stage_counts") or {}),
        "focus_candidate": _candidate_tile_fusion_summary(focus_candidate_id) or {},
        "safe_baseline_candidate": _candidate_tile_fusion_summary(safe_baseline_candidate_id) or {},
        "target_candidates": [
            candidate_summary
            for candidate_summary in (
                _candidate_tile_fusion_summary(candidate_id) for candidate_id in target_candidate_ids[:3]
            )
            if isinstance(candidate_summary, dict)
        ],
    }
    candidate_summary = dict(population_summary)
    candidate_summary.update(selection_summary)
    return {
        "candidate_results": build_bench_candidate_results(global_population),
        "population_summary": population_summary,
        "selection_summary": selection_summary,
        "candidate_summary": candidate_summary,
        "best_candidate_id": selection_summary.get("best_candidate_id"),
        "best_correct_candidate_id": selection_summary.get("best_correct_candidate_id"),
        "seed_candidate_ids": selection_summary.get("seed_candidate_ids", []),
        "top_k_candidate_ids": selection_summary.get("top_k_candidate_ids", []),
        "lineage": build_lineage_manifest(global_population).get("lineage", {}),
    }


def _optimization_state_payload(store_payload, objective, latest_rollback_candidate_id=None):
    population_summary = (store_payload or {}).get("population_summary") or {}
    has_correct_candidate = bool(population_summary.get("has_correct_candidate"))
    phase = "optimizing" if objective != "train_until_correct" and has_correct_candidate else "training"
    return {
        "phase": phase,
        "safe_baseline_candidate_id": population_summary.get("best_correct_candidate_id"),
        "correct_candidate_ids": list(population_summary.get("correct_candidate_ids") or []),
        "rollback_available": has_correct_candidate,
        "last_rollback_candidate_id": latest_rollback_candidate_id,
    }


def _optimization_experience_scope(optimization_plan, task_context):
    plan = optimization_plan if isinstance(optimization_plan, dict) else {}
    context = task_context if isinstance(task_context, dict) else {}
    fusion_profile = context.get("fusion_profile") if isinstance(context.get("fusion_profile"), dict) else {}
    return {
        "optimization_knobs": deepcopy(plan.get("optimization_knobs")) if isinstance(plan.get("optimization_knobs"), dict) else None,
        "resource_profile": deepcopy(plan.get("resource_profile")) if isinstance(plan.get("resource_profile"), dict) else None,
        "bottleneck_profile": deepcopy(plan.get("bottleneck_profile")) if isinstance(plan.get("bottleneck_profile"), dict) else None,
        "hardware_scope": deepcopy(plan.get("hardware_scope")) if isinstance(plan.get("hardware_scope"), dict) else None,
        "fusion_stage": plan.get("fusion_stage") or fusion_profile.get("fusion_stage"),
        "primitive_ids": list(plan.get("primitive_ids") or fusion_profile.get("primitive_ids") or []),
    }


def _attempt_experience_scope(agent_decision, task_context, candidate_plan):
    decision = agent_decision if isinstance(agent_decision, dict) else {}
    context = task_context if isinstance(task_context, dict) else {}
    plan = candidate_plan if isinstance(candidate_plan, dict) else {}
    fusion_profile = context.get("fusion_profile") if isinstance(context.get("fusion_profile"), dict) else {}
    optimization_plan = decision.get("optimization_plan") if isinstance(decision.get("optimization_plan"), dict) else {}
    return {
        "next_action": decision.get("next_action") or plan.get("origin"),
        "mutation_intent": optimization_plan.get("mutation_intent") or decision.get("mutation_intent"),
        "baseline_candidate_id": optimization_plan.get("baseline_candidate_id") or decision.get("baseline_candidate_id"),
        "fusion_stage": optimization_plan.get("fusion_stage") or fusion_profile.get("fusion_stage"),
    }


def _attempt_id_from_history_entry(entry):
    snapshot = entry.get("raw_attempt_record") if isinstance(entry, dict) else None
    payload = snapshot.get("payload") if isinstance(snapshot, dict) else None
    record = payload.get("record") if isinstance(payload, dict) else None
    if isinstance(record, dict):
        return record.get("attempt_id")
    return None


def _round_count(history):
    return len({entry["round"] for entry in history})


def _unsupported_task_language_result(task_context):
    preflight = task_context.get("language_preflight") if isinstance(task_context, dict) else {}
    errors = task_context.get("errors") if isinstance(task_context, dict) else []
    matching_error = next(
        (
            error
            for error in errors
            if isinstance(error, dict) and error.get("error_type") == "unsupported_task_language"
        ),
        {},
    )
    return {
        "status": "unsupported_task_language",
        "error_type": "unsupported_task_language",
        "language": (task_context or {}).get("language"),
        "allowed_libs": list((preflight or {}).get("allowed_libs") or matching_error.get("allowed_libs") or []),
        "required_libs": list((preflight or {}).get("required_libs") or matching_error.get("required_libs") or []),
        "message": "Task manifest does not support the requested generation language.",
    }


def _build_runtime_state_payload(
    *,
    task_name,
    model,
    tier,
    language,
    evolution_mode,
    objective,
    candidate_store,
    history,
    final_status,
    final_result,
    final_critic,
    final_agent_decision,
    current_plan,
    active_task_context,
    active_agent_decision,
    active_critic_feedback,
    active_population_summary,
    active_selection_summary,
    active_feedback_base,
    active_repair_policy,
    active_candidate_ids,
    latest_population_update,
    pending_parent_candidate_id,
    pending_origin,
    latest_rollback_candidate_id,
    next_round_index,
    terminal,
    hypothesis_ledger=None,
    operator_ledger=None,
    rebenchmark_history=None,
):
    return {
        "task_name": task_name,
        "model": model,
        "tier": tier,
        "language": language,
        "evolution_mode": evolution_mode,
        "objective": objective,
        "candidate_store": candidate_store.to_state(),
        "history": deepcopy(history),
        "final_status": final_status,
        "final_result": deepcopy(final_result),
        "critic_feedback": deepcopy(final_critic),
        "agent_decision": _sanitize_agent_decision(final_agent_decision),
        "current_plan": current_plan.to_dict(),
        "active_task_context": clone_state_payload(active_task_context),
        "active_agent_decision": clone_state_payload(_sanitize_agent_decision(active_agent_decision)),
        "active_critic_feedback": clone_state_payload(active_critic_feedback),
        "active_population_summary": clone_state_payload(active_population_summary),
        "active_selection_summary": clone_state_payload(active_selection_summary),
        "active_feedback_base": deepcopy(active_feedback_base),
        "active_repair_policy": clone_state_payload(_sanitize_repair_policy(active_repair_policy)),
        "active_candidate_ids": list(active_candidate_ids or []),
        "population_update": deepcopy(latest_population_update),
        "pending_parent_candidate_id": pending_parent_candidate_id,
        "pending_origin": pending_origin,
        "latest_rollback_candidate_id": latest_rollback_candidate_id,
        "hypothesis_ledger": deepcopy(hypothesis_ledger or {}),
        "operator_ledger": deepcopy(operator_ledger or {}),
        "rebenchmark_history": deepcopy(rebenchmark_history or []),
        "next_round_index": next_round_index,
        "terminal": bool(terminal),
    }


def _write_runtime_state(path, **kwargs):
    if not path:
        return None
    payload = _build_runtime_state_payload(**kwargs)
    save_run_state(path, payload)
    return payload


def _feedback_for_candidate_plan(feedback, candidate_plan, *, multi_candidate):
    if not multi_candidate:
        return feedback
    base = deepcopy(feedback) if isinstance(feedback, dict) else ({"value": deepcopy(feedback)} if feedback is not None else {})
    base["candidate_plan"] = {
        "candidate_slot": candidate_plan.get("candidate_slot"),
        "strategy": candidate_plan.get("strategy"),
        "parent_candidate_id": candidate_plan.get("parent_candidate_id"),
        "origin": candidate_plan.get("origin"),
        "island_id": candidate_plan.get("island_id"),
    }
    return base


def _resolve_effective_evolution_mode(requested_mode, population_summary):
    mode = str(requested_mode or "auto").strip().lower()
    if mode == "serial_train":
        return "serial_train"
    if mode == "island_optimize":
        return "island_optimize"
    if isinstance(population_summary, dict) and population_summary.get("has_correct_candidate"):
        return "island_optimize"
    return "serial_train"


def _candidate_entry_from_store(store, candidate_id):
    if not candidate_id:
        return None
    try:
        candidate = deepcopy(store.get_candidate(candidate_id))
    except KeyError:
        return None

    candidate_snapshot = deepcopy((candidate.get("metadata") or {}).get("tool_snapshot")) or {
        "ok": True,
        "stage": "candidate_store",
        "payload": {
            "task_name": candidate.get("task_name"),
            "strategy": candidate.get("strategy"),
            "code": candidate.get("code"),
        },
        "error": None,
        "status": candidate.get("status"),
    }
    evaluation = deepcopy(candidate.get("evaluation"))
    evaluation_snapshot = None
    if evaluation is not None:
        evaluation_snapshot = {
            "ok": True,
            "stage": "evaluate_candidate",
            "payload": evaluation,
            "error": None,
            "status": evaluation.get("status"),
        }
    record = deepcopy(candidate.get("record_summary"))
    record_snapshot = None
    if record is not None:
        record_status = record.get("status") or (record.get("record") or {}).get("status")
        record_snapshot = {
            "ok": True,
            "stage": "record_result",
            "payload": record,
            "error": None,
            "status": record_status,
        }
    return {
        "candidate_snapshot": candidate_snapshot,
        "evaluation_snapshot": evaluation_snapshot,
        "record_snapshot": record_snapshot,
        "failure_snapshot": _first_failure_snapshot(candidate_snapshot, evaluation_snapshot, record_snapshot),
        "status": candidate.get("status"),
        "critic_feedback": None,
        "code": candidate.get("code") or "",
        "candidate_id": candidate.get("candidate_id"),
    }


def run_task(
    task_name,
    model,
    max_rounds=2,
    tier="smoke",
    language="cuda",
    evolution_mode="auto",
    objective="train_until_correct",
    run_state_path=None,
    resume=False,
    memory_guidance=True,
):
    if tier != "smoke":
        raise ValueError("run_task only supports tier='smoke' in the minimal kernel_agent runner")
    task_family = _task_family_for_op(task_name)
    candidate_store = CandidateStore(task_name=task_name, language=language, task_family=task_family)
    if max_rounds <= 0:
        summary = {
            "task_name": task_name,
            "model": model,
            "tier": tier,
            "language": language,
            "evolution_mode": evolution_mode,
            "objective": objective,
            "final_status": "failed",
            "round_count": 0,
            "history": [],
        }
        summary.update(_candidate_store_payload(candidate_store))
        return summary

    resume_state = None
    start_round_index = 0
    if resume and run_state_path:
        resume_state = load_run_state(run_state_path)
        candidate_store = CandidateStore.from_state(resume_state.get("candidate_store") or {})
        history = deepcopy(resume_state.get("history") or [])
        final_status = resume_state.get("final_status") or "failed"
        final_result = deepcopy(resume_state.get("final_result"))
        final_critic = deepcopy(resume_state.get("critic_feedback"))
        final_agent_decision = _sanitize_agent_decision(deepcopy(resume_state.get("agent_decision") or {}))
        current_plan = PlanDecision(**deepcopy(resume_state.get("current_plan") or {}))
        pending_parent_candidate_id = resume_state.get("pending_parent_candidate_id")
        pending_origin = resume_state.get("pending_origin") or "initial"
        active_task_context = clone_state_payload(resume_state.get("active_task_context"))
        active_agent_decision = _sanitize_agent_decision(clone_state_payload(resume_state.get("active_agent_decision")))
        active_critic_feedback = clone_state_payload(resume_state.get("active_critic_feedback"))
        active_population_summary = clone_state_payload(resume_state.get("active_population_summary"))
        active_selection_summary = clone_state_payload(resume_state.get("active_selection_summary"))
        active_feedback_base = deepcopy(resume_state.get("active_feedback_base"))
        active_repair_policy = _sanitize_repair_policy(clone_state_payload(resume_state.get("active_repair_policy")))
        active_candidate_ids = list(resume_state.get("active_candidate_ids") or [])
        latest_population_update = deepcopy(resume_state.get("population_update"))
        hypothesis_ledger = deepcopy(resume_state.get("hypothesis_ledger") or {})
        operator_ledger = deepcopy(resume_state.get("operator_ledger") or {})
        active_rebenchmark_history = deepcopy(resume_state.get("rebenchmark_history") or [])
        if isinstance(latest_population_update, dict):
            active_agent_decision = _apply_population_exclusions_to_agent_decision(
                active_agent_decision,
                latest_population_update,
            )
            excluded_candidate_ids = _population_excluded_candidate_ids(active_agent_decision, latest_population_update)
            pending_parent_candidate_id = _guard_candidate_id_with_population_update(
                pending_parent_candidate_id,
                latest_population_update,
                excluded_candidate_ids,
            )
        latest_rollback_candidate_id = resume_state.get("latest_rollback_candidate_id")
        if isinstance(latest_population_update, dict):
            latest_rollback_candidate_id = _guard_candidate_id_with_population_update(
                latest_rollback_candidate_id,
                latest_population_update,
                _population_excluded_candidate_ids(active_agent_decision, latest_population_update),
            )
        start_round_index = int(resume_state.get("next_round_index") or _round_count(history))
    else:
        active_rebenchmark_history = []
        initial_task_context = build_initial_context(task_name=task_name, language=language, tier=tier)
        language_preflight = (
            initial_task_context.get("language_preflight")
            if isinstance(initial_task_context.get("language_preflight"), dict)
            else {}
        )
        if language_preflight.get("supported") is False:
            final_result = _unsupported_task_language_result(initial_task_context)
            initial_decision = {
                "next_action": "stop",
                "stop": True,
                "strategy": "",
                "resource_requests": [],
                "notes": ["unsupported_task_language"],
                "task_context": initial_task_context,
            }
            current_plan = PlanDecision(
                task_name=str(task_name),
                round_id=0,
                strategy="",
                must_use_native_kernel=True,
                stop=True,
                notes=["unsupported_task_language"],
            )
            summary = {
                "task_name": task_name,
                "model": model,
                "tier": tier,
                "language": language,
                "evolution_mode": evolution_mode,
                "objective": objective,
                "run_state_path": run_state_path,
                "resumed": False,
                "final_status": "unsupported_task_language",
                "round_count": 0,
                "history": [],
                "final_result": final_result,
                "critic_feedback": None,
                "agent_decision": initial_decision,
                "task_context": initial_task_context,
                "error": final_result["message"],
            }
            summary.update(_candidate_store_payload(candidate_store))
            summary["optimization_state"] = _optimization_state_payload(
                _candidate_store_payload(candidate_store),
                objective,
                latest_rollback_candidate_id=None,
            )
            _write_runtime_state(
                run_state_path,
                task_name=task_name,
                model=model,
                tier=tier,
                language=language,
                evolution_mode=evolution_mode,
                objective=objective,
                candidate_store=candidate_store,
                history=[],
                final_status="unsupported_task_language",
                final_result=final_result,
                final_critic=None,
                final_agent_decision=initial_decision,
                current_plan=current_plan,
                active_task_context=initial_task_context,
                active_agent_decision=initial_decision,
                active_critic_feedback=None,
                active_population_summary={},
                active_selection_summary={},
                active_feedback_base=None,
                active_repair_policy={},
                active_candidate_ids=[],
                latest_population_update=None,
                pending_parent_candidate_id=None,
                pending_origin="initial",
                latest_rollback_candidate_id=None,
                hypothesis_ledger={},
                operator_ledger={},
                rebenchmark_history=[],
                next_round_index=0,
                terminal=True,
            )
            return summary
        initial_decision = plan_initial_round(
            task_name=task_name,
            task_family=task_family,
            language=language,
            task_context=initial_task_context,
        )
        current_plan = PlanDecision(
            task_name=str(task_name),
            round_id=0,
            strategy=str(initial_decision.get("strategy")),
            must_use_native_kernel=True,
            stop=bool(initial_decision.get("stop", False)),
            notes=list(initial_decision.get("notes") or []),
        )
        if current_plan.stop:
            summary = {
                "task_name": task_name,
                "model": model,
                "tier": tier,
                "language": language,
                "evolution_mode": evolution_mode,
                "objective": objective,
                "final_status": "stopped",
                "round_count": 0,
                "history": [],
                "final_result": None,
                "agent_decision": initial_decision,
            }
            summary.update(_candidate_store_payload(candidate_store))
            return summary

        history = []
        final_status = "failed"
        final_result = None
        final_critic = None
        final_agent_decision = initial_decision
        pending_parent_candidate_id = None
        pending_origin = "initial"
        active_task_context = initial_task_context
        active_agent_decision = initial_decision
        active_critic_feedback = None
        active_population_summary = {}
        active_selection_summary = {}
        active_feedback_base = None
        active_repair_policy = {}
        active_candidate_ids = []
        latest_population_update = None
        latest_rollback_candidate_id = None
        hypothesis_ledger = {}
        operator_ledger = {}

    for round_index in range(start_round_index, max_rounds):
        retrieval_phase = _plan_and_execute_retrieval_phase(
            task_name=task_name,
            model=model,
            language=language,
            task_context=active_task_context,
            agent_decision=active_agent_decision,
            critic_feedback=active_critic_feedback,
            population_summary=active_population_summary,
            selection_summary=active_selection_summary,
            memory_guidance=memory_guidance,
        )
        generator_trajectory = build_agent_trajectory(
            task_name=task_name,
            task_family=task_family,
            language=language,
            objective=objective,
            round_id=round_index,
            loop_stage="generator",
            task_context=active_task_context,
            population_summary=active_population_summary,
            selection_summary=active_selection_summary,
            critic_feedback=active_critic_feedback,
            agent_decision=active_agent_decision,
            retrieval_phase=retrieval_phase,
            latest_rollback_candidate_id=latest_rollback_candidate_id,
            history=history,
        )
        generation_thoughts = (
            _recent_agent_thoughts(history)
            + _decision_agent_thoughts(active_agent_decision)
        )
        recent_basic_perceptions = _recent_basic_perceptions(history)
        generator_preflight_result = None
        generator_thought_result = None
        generator_thought = None
        generator_preflight_experience = {}
        generator_preflight_knowledge = None
        if _should_run_generator_preflight(model, active_agent_decision, memory_guidance=memory_guidance):
            generator_preflight_result = _run_agent_tool_call(
                "generator_preflight_resource_session",
                run_generator_preflight_resource_session,
                task_name=task_name,
                task_family=task_family,
                language=language,
                task_context=active_task_context,
                critic_feedback=active_critic_feedback,
                population_summary=active_population_summary,
                selection_summary=active_selection_summary,
                agent_decision=active_agent_decision,
                retrieval_phase=retrieval_phase,
                agent_trajectory=generator_trajectory,
            )
            if getattr(generator_preflight_result, "ok", False):
                generator_preflight_experience = _generator_preflight_experience(generator_preflight_result)
                generator_preflight_knowledge = _generator_preflight_knowledge(generator_preflight_result)
        generator_retrieved_experience = retrieval_phase.get("retrieved_experience")
        if generator_preflight_experience:
            generator_retrieved_experience = _merge_planner_lesson_experience(
                generator_retrieved_experience,
                generator_preflight_experience,
            )
        generator_retrieved_knowledge = retrieval_phase.get("retrieved_knowledge")
        if generator_preflight_knowledge:
            if isinstance(generator_retrieved_knowledge, dict):
                generator_retrieved_knowledge = deepcopy(generator_retrieved_knowledge)
                generator_retrieved_knowledge.setdefault("entries", [])
                generator_retrieved_knowledge["entries"].extend(deepcopy(generator_preflight_knowledge.get("entries") or []))
                generator_retrieved_knowledge.setdefault("queries", [])
                generator_retrieved_knowledge["queries"].extend(deepcopy(generator_preflight_knowledge.get("queries") or []))
                for key in ("generator_preflight_report", "generator_resource_handoff"):
                    if key in generator_preflight_knowledge:
                        generator_retrieved_knowledge[key] = deepcopy(generator_preflight_knowledge[key])
            else:
                generator_retrieved_knowledge = deepcopy(generator_preflight_knowledge)
        feedback = _materialize_generation_feedback(
            active_feedback_base,
            task_context=active_task_context,
            repair_policy=active_repair_policy,
            retrieved_knowledge=generator_retrieved_knowledge,
            retrieved_experience=generator_retrieved_experience,
            retrieved_primitive_catalog=retrieval_phase.get("retrieved_primitive_catalog"),
            retrieved_manifest=retrieval_phase.get("retrieved_manifest"),
            retrieval_plan=retrieval_phase,
            agent_trajectory=generator_trajectory,
            agent_decision=active_agent_decision,
            optimization_plan=(active_agent_decision or {}).get("optimization_plan"),
            hypothesis_ledger=hypothesis_ledger,
            operator_ledger=operator_ledger,
            recent_basic_perceptions=recent_basic_perceptions,
            thoughts=generation_thoughts,
        )
        if recent_basic_perceptions:
            feedback = deepcopy(feedback) if isinstance(feedback, dict) else {}
            feedback["recent_basic_perceptions"] = deepcopy(recent_basic_perceptions)
        prior_hypothesis_outcomes = _recent_search_hypothesis_outcomes(history)
        if prior_hypothesis_outcomes:
            feedback = deepcopy(feedback) if isinstance(feedback, dict) else {}
            feedback["prior_hypothesis_outcomes"] = deepcopy(prior_hypothesis_outcomes)
            evidence_packet = feedback.get("evidence_packet")
            if isinstance(evidence_packet, dict):
                evidence_packet.setdefault("agent_trace", {})["prior_hypothesis_outcomes"] = deepcopy(prior_hypothesis_outcomes)
        if hypothesis_ledger:
            feedback = deepcopy(feedback) if isinstance(feedback, dict) else {}
            feedback["hypothesis_ledger"] = deepcopy(hypothesis_ledger)
            evidence_packet = feedback.get("evidence_packet")
            if isinstance(evidence_packet, dict):
                evidence_packet.setdefault("agent_trace", {})["hypothesis_ledger"] = deepcopy(hypothesis_ledger)
        if operator_ledger:
            feedback = deepcopy(feedback) if isinstance(feedback, dict) else {}
            feedback["operator_ledger"] = deepcopy(operator_ledger)
            evidence_packet = feedback.get("evidence_packet")
            if isinstance(evidence_packet, dict):
                evidence_packet.setdefault("agent_trace", {})["operator_ledger"] = deepcopy(operator_ledger)
        effective_evolution_mode = _resolve_effective_evolution_mode(evolution_mode, active_population_summary)
        evolution_step = plan_population_step(
            current_plan=current_plan,
            agent_decision=active_agent_decision,
            pending_parent_candidate_id=pending_parent_candidate_id,
            pending_origin=pending_origin,
            island_id="default",
            evolution_mode=effective_evolution_mode,
        )
        batch_candidate_ids = []
        batch_entry_by_id = {}
        multi_candidate = len(evolution_step.get("candidate_plans") or []) > 1

        for candidate_plan in evolution_step.get("candidate_plans") or []:
            candidate_feedback = _feedback_for_candidate_plan(feedback, candidate_plan, multi_candidate=multi_candidate)
            candidate_agent_thoughts = []
            optimization_episode_result = None
            episode_agent_controls_generation = False
            episode_agent_attempted = _should_run_optimization_episode_agent(
                model,
                active_agent_decision,
                memory_guidance=memory_guidance,
            )
            optimization_episode_result, candidate_feedback = _run_optimization_episode_loop(
                task_name=task_name,
                task_family=task_family,
                language=language,
                objective=objective,
                model=model,
                candidate_plan=candidate_plan,
                candidate_feedback=candidate_feedback,
                active_agent_decision=active_agent_decision,
                memory_guidance=memory_guidance,
            )
            if getattr(optimization_episode_result, "ok", False):
                episode_thought = (optimization_episode_result.payload or {}).get("agent_thought")
                if isinstance(episode_thought, dict):
                    candidate_agent_thoughts.append(deepcopy(episode_thought))
            if getattr(optimization_episode_result, "ok", False):
                episode_agent_controls_generation = bool(candidate_feedback.get("generator_plan"))
            optimization_explorer_result = None
            if (
                not episode_agent_attempted
                and
                not episode_agent_controls_generation
                and _should_run_optimization_explorer_agent(model, active_agent_decision, memory_guidance=memory_guidance)
            ):
                optimization_explorer_result = _run_agent_tool_call(
                    "optimization_explorer_agent",
                    run_optimization_explorer_agent,
                    task_name=task_name,
                    task_family=task_family,
                    language=language,
                    strategy=candidate_plan.get("strategy"),
                    candidate_plan=candidate_plan,
                    generation_feedback=candidate_feedback,
                    agent_decision=active_agent_decision,
                )
                if getattr(optimization_explorer_result, "ok", False):
                    search_hypotheses = search_hypotheses_from_result(optimization_explorer_result)
                    explorer_thought = (optimization_explorer_result.payload or {}).get("agent_thought")
                    candidate_feedback = deepcopy(candidate_feedback) if isinstance(candidate_feedback, dict) else {}
                    candidate_feedback["search_hypotheses"] = deepcopy(search_hypotheses)
                    candidate_feedback = attach_optimization_hypothesis_to_feedback(
                        candidate_feedback,
                        search_hypotheses=search_hypotheses,
                        prior_outcomes=candidate_feedback.get("prior_hypothesis_outcomes")
                        if isinstance(candidate_feedback.get("prior_hypothesis_outcomes"), list)
                        else None,
                        source="optimization_explorer_agent",
                    )
                    evidence_packet = candidate_feedback.get("evidence_packet")
                    if isinstance(evidence_packet, dict):
                        evidence_packet.setdefault("agent_trace", {})["search_hypotheses"] = deepcopy(search_hypotheses)
                    candidate_feedback = _append_agent_thought_to_feedback(candidate_feedback, explorer_thought)
                    if isinstance(explorer_thought, dict):
                        candidate_agent_thoughts.append(deepcopy(explorer_thought))
            candidate_feedback = _attach_generator_iteration_state(candidate_feedback, history)
            generator_plan_result = None
            if (
                not episode_agent_attempted
                and
                not episode_agent_controls_generation
                and _should_run_generator_plan_agent(model, active_agent_decision, memory_guidance=memory_guidance)
            ):
                generator_plan_result = _run_agent_tool_call(
                    "generator_plan_agent",
                    run_generator_plan_agent,
                    task_name=task_name,
                    task_family=task_family,
                    language=language,
                    strategy=candidate_plan.get("strategy"),
                    candidate_plan=candidate_plan,
                    generation_feedback=candidate_feedback,
                    agent_decision=active_agent_decision,
                )
                if getattr(generator_plan_result, "ok", False):
                    generator_plan = generator_plan_from_result(generator_plan_result)
                    if not isinstance(generator_plan.get("fusion_plan"), dict) or not generator_plan.get("fusion_plan"):
                        fallback_fusion_plan = _effective_fusion_plan(
                            candidate_feedback,
                            agent_decision=active_agent_decision,
                        )
                        if fallback_fusion_plan:
                            generator_plan["fusion_plan"] = deepcopy(fallback_fusion_plan)
                    if not str(generator_plan.get("fusion_rationale") or "").strip():
                        fallback_fusion_rationale = _effective_fusion_rationale(candidate_feedback)
                        if fallback_fusion_rationale:
                            generator_plan["fusion_rationale"] = fallback_fusion_rationale
                    plan_thought = (generator_plan_result.payload or {}).get("agent_thought")
                    candidate_feedback = deepcopy(candidate_feedback) if isinstance(candidate_feedback, dict) else {}
                    candidate_feedback["generator_plan"] = deepcopy(generator_plan)
                    evidence_packet = candidate_feedback.get("evidence_packet")
                    if isinstance(evidence_packet, dict):
                        evidence_packet.setdefault("agent_trace", {})["generator_plan"] = deepcopy(generator_plan)
                    candidate_feedback = _append_agent_thought_to_feedback(candidate_feedback, plan_thought)
                    if isinstance(plan_thought, dict):
                        candidate_agent_thoughts.append(deepcopy(plan_thought))
            if _should_run_generator_thought_agent(model, active_agent_decision, memory_guidance=memory_guidance):
                generator_thought_result = _run_agent_tool_call(
                    "generator_thought_agent",
                    run_generator_thought_agent,
                    task_name=task_name,
                    task_family=task_family,
                    language=language,
                    strategy=candidate_plan.get("strategy"),
                    candidate_plan=candidate_plan,
                    generation_feedback=candidate_feedback,
                    agent_decision=active_agent_decision,
                )
                candidate_feedback, generator_thought = _merge_generator_thought_into_feedback(
                    candidate_feedback,
                    generator_thought_result,
                )
                if isinstance(generator_thought, dict):
                    candidate_agent_thoughts.append(deepcopy(generator_thought))
            if language == "cuda":
                candidate_result = _run_agent_tool_call(
                    "generate_candidate",
                    generate_candidate,
                    task_name,
                    candidate_plan["strategy"],
                    model,
                    feedback=candidate_feedback,
                )
            else:
                candidate_result = _run_agent_tool_call(
                    "generate_candidate",
                    generate_candidate,
                    task_name,
                    candidate_plan["strategy"],
                    model,
                    feedback=candidate_feedback,
                    language=language,
                )
            candidate_snapshot = _snapshot_tool_result(candidate_result)
            candidate_snapshot = _annotate_external_service_failure(candidate_snapshot)
            candidate_payload = candidate_snapshot["payload"]
            code = candidate_payload.get("code") or candidate_payload.get("response_content") or ""
            generator_role = _coerce_agent_role(
                candidate_payload.get("agent_role"),
                "generator",
                model,
                default_status="invoked" if candidate_snapshot["ok"] else "failed",
            )
            tile_fusion_payload = _tile_fusion_payload_for_candidate(
                candidate_store,
                candidate_plan.get("parent_candidate_id"),
                candidate_feedback,
                agent_decision=active_agent_decision,
            )
            candidate_record = candidate_store.append_candidate(
                code=code,
                generation_round=round_index,
                island_id=candidate_plan.get("island_id"),
                parent_candidate_id=candidate_plan.get("parent_candidate_id"),
                origin=candidate_plan.get("origin") or pending_origin,
                strategy=candidate_plan["strategy"],
                status=_candidate_generation_status(candidate_snapshot),
                tile_graph=tile_fusion_payload.get("tile_graph"),
                tile_community=tile_fusion_payload.get("tile_community"),
                fusion_plan=tile_fusion_payload.get("fusion_plan"),
                generated_implementation=tile_fusion_payload.get("generated_implementation"),
                metadata={"tool_snapshot": deepcopy(candidate_snapshot), "candidate_plan": deepcopy(candidate_plan)},
            )
            candidate_id = candidate_record["candidate_id"]
            batch_candidate_ids.append(candidate_id)

            attempt_scope = _attempt_experience_scope(active_agent_decision, active_task_context, candidate_plan)
            evaluation_snapshot = None
            record_snapshot = None

            if candidate_snapshot["ok"]:
                if language == "cuda":
                    evaluation_result = evaluate_candidate(task_name, code, tier=tier)
                else:
                    evaluation_result = evaluate_candidate(task_name, code, tier=tier, language=language)
                evaluation_snapshot = _snapshot_tool_result(evaluation_result)
                evaluation_payload = evaluation_snapshot["payload"]
                candidate_store.attach_evaluation(candidate_id, evaluation_payload)
                checkpoint_snapshot = deepcopy(candidate_store.get_candidate(candidate_id).get("checkpoint"))

                if evaluation_snapshot["ok"]:
                    record_result_result = record_result(
                        task_name,
                        evaluation_payload,
                        source="kernel_agent",
                        candidate_id=candidate_id,
                        generation_round=round_index,
                        parent_candidate_id=candidate_record.get("parent_candidate_id"),
                        baseline_candidate_id=attempt_scope.get("baseline_candidate_id"),
                        fusion_stage=attempt_scope.get("fusion_stage"),
                        mutation_intent=attempt_scope.get("mutation_intent"),
                    )
                    record_snapshot = _snapshot_tool_result(record_result_result)
                    record_payload = record_snapshot["payload"]
                    candidate_store.attach_record(candidate_id, record_payload)
                else:
                    record_payload = None
            else:
                evaluation_payload = None
                record_payload = None
                checkpoint_snapshot = None

            failure_snapshot = _first_failure_snapshot(candidate_snapshot, evaluation_snapshot, record_snapshot)
            if failure_snapshot is candidate_snapshot:
                status = _candidate_generation_status(candidate_snapshot)
            elif failure_snapshot is evaluation_snapshot:
                status = "evaluate_failed"
            elif failure_snapshot is record_snapshot:
                status = "record_failed"
            else:
                record_status = None
                if isinstance(record_payload, dict):
                    record_status = record_payload.get("status") or (
                        record_payload.get("record") or {}
                    ).get("status")
                status = record_status or (evaluation_payload or {}).get("status") or "evaluate_failed"

            optimization_plan_for_perception = (
                (active_agent_decision or {}).get("optimization_plan")
                if isinstance((active_agent_decision or {}).get("optimization_plan"), dict)
                else {}
            )
            parent_evaluation_summary = {}
            if candidate_record.get("parent_candidate_id"):
                parent_entry_for_perception = _candidate_entry_from_store(
                    candidate_store,
                    candidate_record.get("parent_candidate_id"),
                )
                parent_payload = (
                    (parent_entry_for_perception or {}).get("evaluation_snapshot") or {}
                ).get("payload")
                parent_evaluation_summary = (
                    candidate_store.get_candidate(candidate_record.get("parent_candidate_id")).get("evaluation_summary")
                    if parent_payload is not None
                    else {}
                )
            basic_perception = build_basic_perception(
                task_name=task_name,
                task_family=task_family,
                language=language,
                candidate_id=candidate_id,
                parent_candidate_id=candidate_record.get("parent_candidate_id"),
                baseline_candidate_id=optimization_plan_for_perception.get("baseline_candidate_id")
                or attempt_scope.get("baseline_candidate_id"),
                status=status,
                evaluation_payload=evaluation_payload,
                parent_evaluation_summary=parent_evaluation_summary,
                baseline_metrics=optimization_plan_for_perception.get("baseline_metrics")
                if isinstance(optimization_plan_for_perception.get("baseline_metrics"), dict)
                else {},
            )

            history.append(
                {
                    "round": round_index,
                    "effective_evolution_mode": effective_evolution_mode,
                    "plan": current_plan.to_dict(),
                    "candidate_plan": deepcopy(candidate_plan),
                    "candidate": candidate_snapshot,
                    "candidate_id": candidate_id,
                    "parent_candidate_id": candidate_record["parent_candidate_id"],
                    "island_id": candidate_record["island_id"],
                    "origin": candidate_record["origin"],
                    "retrieval": retrieval_phase,
                    "generator_preflight": _snapshot_tool_result(generator_preflight_result) if generator_preflight_result is not None else None,
                    "generator_thought": _snapshot_tool_result(generator_thought_result) if generator_thought_result is not None else None,
                    "optimization_episode": _snapshot_tool_result(optimization_episode_result) if optimization_episode_result is not None else None,
                    "optimization_explorer": _snapshot_tool_result(optimization_explorer_result) if optimization_explorer_result is not None else None,
                    "optimization_hypothesis": deepcopy(candidate_feedback.get("optimization_hypothesis"))
                    if isinstance(candidate_feedback, dict)
                    else None,
                    "generator_plan": _snapshot_tool_result(generator_plan_result) if generator_plan_result is not None else None,
                    "input_feedback": deepcopy(candidate_feedback),
                    "evaluation": evaluation_snapshot,
                    "record": record_snapshot,
                    "basic_perception": deepcopy(basic_perception),
                    "checkpoint": checkpoint_snapshot,
                    "status": status,
                    "agent_roles": {
                        "generator": generator_role,
                    },
                    "agent_thoughts": candidate_agent_thoughts,
                }
            )
            attempt_record_result = record_attempt_result(
                task_name,
                candidate_id=candidate_id,
                generation_round=round_index,
                strategy=candidate_plan["strategy"],
                next_action=attempt_scope.get("next_action"),
                source_role="generator",
                code=code,
                evaluation_payload=evaluation_payload,
                parent_candidate_id=candidate_record.get("parent_candidate_id"),
                baseline_candidate_id=attempt_scope.get("baseline_candidate_id"),
                fusion_stage=attempt_scope.get("fusion_stage"),
                mutation_intent=attempt_scope.get("mutation_intent"),
                source="kernel_agent",
            )
            history[-1]["raw_attempt_record"] = _snapshot_tool_result(attempt_record_result)
            if isinstance(evaluation_payload, dict):
                performance_record_result = record_performance_result(
                    task_name,
                    candidate_id=candidate_id,
                    baseline_candidate_id=attempt_scope.get("baseline_candidate_id"),
                    parent_candidate_id=candidate_record.get("parent_candidate_id"),
                    generation_round=round_index,
                    fusion_stage=attempt_scope.get("fusion_stage"),
                    evaluation_payload=evaluation_payload,
                    source="kernel_agent",
                )
                history[-1]["performance_record"] = _snapshot_tool_result(performance_record_result)
            if status == "external_service_failed":
                optimization_feedback = build_optimization_feedback(
                    candidate_id=candidate_id,
                    status=status,
                    candidate_snapshot=candidate_snapshot,
                    evaluation_snapshot=evaluation_snapshot,
                    optimization_plan=(active_agent_decision or {}).get("optimization_plan"),
                )
                if optimization_feedback is not None:
                    optimization_feedback = deepcopy(optimization_feedback)
                    optimization_feedback["basic_perception"] = deepcopy(basic_perception)
                    history[-1]["optimization_feedback"] = deepcopy(optimization_feedback)
                critic_feedback = {
                    "task_name": task_name,
                    "status": status,
                    "error_type": "external_service",
                    "failure_stage": "generate_candidate",
                    "next_action": "pause_external_service",
                    "should_repair": False,
                    "error_message": candidate_snapshot.get("error"),
                    "notes": ["generator_external_service_failure_circuit_breaker"],
                }
                history[-1]["critic"] = critic_feedback
                history[-1]["agent_decision"] = {
                    "next_action": "pause_external_service",
                    "strategy": candidate_plan["strategy"],
                    "stop": True,
                    "resource_requests": [],
                    "notes": ["generator_external_service_failure_circuit_breaker"],
                }
                history[-1]["agent_roles"]["critic"] = _skipped_agent_role(
                    "critic",
                    model,
                    reason="generator_external_service_failure",
                )
                history[-1]["agent_roles"]["planner"] = _skipped_agent_role(
                    "planner",
                    model,
                    reason="generator_external_service_failure",
                )
                history[-1]["next_loop"] = {
                    "order": ["critic", "planner", "resource_requests", "generator", "bench"],
                    "resource_request_count": 0,
                    "next_action": "pause_external_service",
                    "skip_reason": "generator_external_service_failure",
                }
                batch_entry_by_id[candidate_id] = {
                    "candidate_snapshot": candidate_snapshot,
                    "evaluation_snapshot": evaluation_snapshot,
                    "record_snapshot": record_snapshot,
                    "failure_snapshot": failure_snapshot,
                    "status": status,
                    "critic_feedback": critic_feedback,
                    "optimization_feedback": optimization_feedback,
                    "code": code,
                }
                continue
            candidate_population_summary = _candidate_store_payload(
                candidate_store,
                active_candidate_ids=active_candidate_ids or None,
                population_update=latest_population_update,
            ).get("population_summary")
            critic_trajectory = build_agent_trajectory(
                task_name=task_name,
                task_family=task_family,
                language=language,
                objective=objective,
                round_id=round_index,
                loop_stage="critic",
                task_context=active_task_context,
                population_summary=candidate_population_summary,
                selection_summary=active_selection_summary,
                critic_feedback=active_critic_feedback,
                agent_decision=active_agent_decision,
                retrieval_phase=retrieval_phase,
                latest_candidate_id=candidate_id,
                latest_rollback_candidate_id=latest_rollback_candidate_id,
                history=history,
            )
            history[-1]["agent_trajectory"] = deepcopy(critic_trajectory)
            optimization_feedback = build_optimization_feedback(
                candidate_id=candidate_id,
                status=status,
                candidate_snapshot=candidate_snapshot,
                evaluation_snapshot=evaluation_snapshot,
                optimization_plan=(active_agent_decision or {}).get("optimization_plan"),
            )
            if optimization_feedback is not None:
                optimization_feedback = deepcopy(optimization_feedback)
                optimization_feedback["basic_perception"] = deepcopy(basic_perception)
                search_hypothesis_outcome = build_search_hypothesis_outcome(
                    search_hypotheses=(candidate_feedback or {}).get("search_hypotheses") if isinstance(candidate_feedback, dict) else None,
                    optimization_hypothesis=(candidate_feedback or {}).get("optimization_hypothesis") if isinstance(candidate_feedback, dict) else None,
                    optimization_feedback=optimization_feedback,
                    candidate_id=candidate_id,
                    parent_candidate_id=candidate_record.get("parent_candidate_id"),
                )
                if search_hypothesis_outcome is not None:
                    hypothesis_ledger = build_hypothesis_ledger(
                        previous_ledger=hypothesis_ledger,
                        optimization_hypothesis=(candidate_feedback or {}).get("optimization_hypothesis")
                        if isinstance(candidate_feedback, dict)
                        else None,
                        search_hypothesis_outcome=search_hypothesis_outcome,
                    )
                    optimization_feedback = deepcopy(optimization_feedback)
                    optimization_feedback["search_hypothesis_outcome"] = deepcopy(search_hypothesis_outcome)
                    optimization_feedback["hypothesis_ledger"] = deepcopy(hypothesis_ledger)
                    history[-1]["search_hypothesis_outcome"] = deepcopy(search_hypothesis_outcome)
                    history[-1]["hypothesis_ledger"] = deepcopy(hypothesis_ledger)
                operator_action = (
                    candidate_feedback.get("operator_action")
                    if isinstance(candidate_feedback, dict) and isinstance(candidate_feedback.get("operator_action"), dict)
                    else None
                )
                operator_application = (
                    candidate_feedback.get("operator_application")
                    if isinstance(candidate_feedback, dict) and isinstance(candidate_feedback.get("operator_application"), dict)
                    else (active_agent_decision or {}).get("operator_application")
                )
                operator_ledger = build_operator_ledger(
                    previous_ledger=operator_ledger,
                    operator_action=operator_action,
                    operator_application=operator_application,
                    optimization_feedback=optimization_feedback,
                )
                if operator_ledger:
                    optimization_feedback = deepcopy(optimization_feedback)
                    optimization_feedback["operator_ledger"] = deepcopy(operator_ledger)
                    history[-1]["operator_ledger"] = deepcopy(operator_ledger)
                if isinstance(candidate_feedback, dict) and isinstance(candidate_feedback.get("optimization_hypothesis"), dict):
                    optimization_feedback = deepcopy(optimization_feedback)
                    optimization_feedback["optimization_hypothesis"] = deepcopy(candidate_feedback["optimization_hypothesis"])
                elif hypothesis_ledger:
                    optimization_feedback = deepcopy(optimization_feedback)
                    optimization_feedback["hypothesis_ledger"] = deepcopy(hypothesis_ledger)
                history[-1]["optimization_feedback"] = deepcopy(optimization_feedback)
                optimization_reflection = build_optimization_reflection(
                    task_name=task_name,
                    task_family=task_family,
                    optimization_plan=(active_agent_decision or {}).get("optimization_plan"),
                    optimization_feedback=optimization_feedback,
                    evaluation_payload=evaluation_payload,
                    candidate_id=candidate_id,
                    generation_round=round_index,
                    parent_candidate_id=candidate_record.get("parent_candidate_id"),
                )
                if _should_run_reflection_lesson_agent(model, memory_guidance=memory_guidance):
                    reflection_lesson_result = run_reflection_lesson_agent(
                        task_name=task_name,
                        task_family=task_family,
                        heuristic_reflection=optimization_reflection,
                        optimization_plan=(active_agent_decision or {}).get("optimization_plan"),
                        optimization_feedback=optimization_feedback,
                        evaluation_payload=evaluation_payload,
                        retrieved_experience=(retrieval_phase or {}).get("retrieved_experience"),
                    )
                    history[-1]["reflection_lesson_agent"] = _snapshot_tool_result(reflection_lesson_result)
                    if getattr(reflection_lesson_result, "ok", False):
                        optimization_reflection = merge_reflection_lesson(
                            optimization_reflection,
                            reflection_lesson_result,
                        )
                        _append_agent_thought(
                            history[-1],
                            (reflection_lesson_result.payload or {}).get("agent_thought"),
                        )
                history[-1]["optimization_reflection"] = deepcopy(optimization_reflection)
                optimization_scope = _optimization_experience_scope(
                    (active_agent_decision or {}).get("optimization_plan"),
                    active_task_context,
                )
                optimization_record_result = record_optimization_result(
                    task_name,
                    (active_agent_decision or {}).get("optimization_plan"),
                    optimization_feedback,
                    evaluation_payload=evaluation_payload,
                    candidate_id=candidate_id,
                    generation_round=round_index,
                    parent_candidate_id=candidate_record.get("parent_candidate_id"),
                    optimization_knobs=optimization_scope.get("optimization_knobs"),
                    resource_profile=optimization_scope.get("resource_profile"),
                    bottleneck_profile=optimization_scope.get("bottleneck_profile"),
                    hardware_scope=optimization_scope.get("hardware_scope"),
                    fusion_stage=optimization_scope.get("fusion_stage"),
                    primitive_ids=optimization_scope.get("primitive_ids"),
                    optimization_reflection=optimization_reflection,
                    source="kernel_agent",
                )
                history[-1]["optimization_record"] = _snapshot_tool_result(optimization_record_result)
            critic_evidence_packet = build_evidence_packet(
                task_context=active_task_context,
                repair_feedback=_feedback_snapshot(candidate_snapshot, evaluation_snapshot, record_snapshot),
                retrieved_knowledge=retrieval_phase.get("retrieved_knowledge"),
                retrieved_experience=retrieval_phase.get("retrieved_experience"),
                retrieved_primitive_catalog=retrieval_phase.get("retrieved_primitive_catalog"),
                retrieved_manifest=retrieval_phase.get("retrieved_manifest"),
                retrieval_plan=retrieval_phase,
                agent_trajectory=critic_trajectory,
                candidate_snapshot=candidate_snapshot,
                evaluation_snapshot=evaluation_snapshot,
                record_snapshot=record_snapshot,
                candidate_summary=candidate_population_summary,
                agent_decision=active_agent_decision,
                optimization_plan=(active_agent_decision or {}).get("optimization_plan"),
                optimization_feedback=optimization_feedback,
                basic_perception=basic_perception,
                hypothesis_ledger=hypothesis_ledger,
                operator_ledger=operator_ledger,
                population_summary=candidate_population_summary,
                selection_summary=active_selection_summary,
                thoughts=_recent_agent_thoughts(history),
            )
            history[-1]["evidence_packet"] = deepcopy(critic_evidence_packet)
            critic_feedback = analyze_round_outcome(
                task_name=task_name,
                final_status=status,
                candidate_id=candidate_id,
                model=model,
                candidate_snapshot=candidate_snapshot,
                evaluation_snapshot=evaluation_snapshot,
                record_snapshot=record_snapshot,
                candidate_summary=candidate_population_summary,
                agent_trajectory=critic_trajectory,
                evidence_packet=critic_evidence_packet,
            )
            history[-1]["critic"] = critic_feedback
            critic_thought_result = None
            if is_llm_model(model):
                critic_thought_result = _run_agent_tool_call(
                    "critic_thought_agent",
                    run_critic_thought_agent,
                    task_name=task_name,
                    task_family=task_family,
                    language=language,
                    final_status=status,
                    candidate_id=candidate_id,
                    critic_feedback=critic_feedback,
                    evidence_packet=critic_evidence_packet,
                    candidate_snapshot=candidate_snapshot,
                    evaluation_snapshot=evaluation_snapshot,
                    record_snapshot=record_snapshot,
                )
            _merge_critic_thought_into_history_entry(history[-1], critic_thought_result)
            history[-1]["agent_roles"]["critic"] = _coerce_agent_role(
                (critic_feedback or {}).get("agent_role"),
                "critic",
                model,
                default_status="invoked" if is_llm_model(model) else "heuristic",
            )
            if status != "success":
                failure_analysis_result = record_failure_analysis_result(
                    task_name,
                    candidate_id=candidate_id,
                    attempt_id=_attempt_id_from_history_entry(history[-1]),
                    parent_candidate_id=candidate_record.get("parent_candidate_id"),
                    generation_round=round_index,
                    fusion_stage=attempt_scope.get("fusion_stage"),
                    status=status,
                    critic_feedback=critic_feedback,
                    source="kernel_agent",
                )
                history[-1]["failure_analysis_record"] = _snapshot_tool_result(failure_analysis_result)
            batch_entry_by_id[candidate_id] = {
                "candidate_snapshot": candidate_snapshot,
                "evaluation_snapshot": evaluation_snapshot,
                "record_snapshot": record_snapshot,
                "failure_snapshot": failure_snapshot,
                "status": status,
                "critic_feedback": critic_feedback,
                "optimization_feedback": optimization_feedback,
                "code": code,
            }

        optimization_feedback_by_candidate_id = {
            candidate_id: entry.get("optimization_feedback")
            for candidate_id, entry in batch_entry_by_id.items()
            if isinstance(entry.get("optimization_feedback"), dict)
        }
        latest_population_update = update_population_state(
            candidate_store,
            island_id="default",
            survivor_limit=active_agent_decision.get("survivor_limit", 3),
            current_active_candidate_ids=active_candidate_ids,
            latest_candidate_ids=batch_candidate_ids,
            optimization_feedback_by_candidate_id=optimization_feedback_by_candidate_id,
            excluded_candidate_ids=_population_excluded_candidate_ids(
                active_agent_decision,
                latest_population_update,
            ),
            rebenchmark_history=active_rebenchmark_history,
        )
        active_candidate_ids = list(latest_population_update.get("active_candidate_ids") or [])
        store_payload = _candidate_store_payload(
            candidate_store,
            active_candidate_ids=active_candidate_ids,
            population_update=latest_population_update,
        )
        batch_population = PopulationView(candidate_store, candidate_ids=batch_candidate_ids, label="batch")
        batch_best_candidate = select_best_candidate(batch_population)
        batch_best_candidate_id = batch_best_candidate["candidate_id"] if batch_best_candidate else None
        round_best_entry = batch_entry_by_id.get(batch_best_candidate_id) if batch_best_candidate_id else None

        active_best_candidate_id = latest_population_update.get("best_candidate_id") or store_payload.get("best_candidate_id")
        active_best_entry = batch_entry_by_id.get(active_best_candidate_id) if active_best_candidate_id else None
        if active_best_entry is None:
            active_best_entry = _candidate_entry_from_store(candidate_store, active_best_candidate_id)

        if active_best_entry is not None:
            final_result = (
                active_best_entry["failure_snapshot"]
                or active_best_entry["record_snapshot"]
                or active_best_entry["evaluation_snapshot"]
                or active_best_entry["candidate_snapshot"]
            )
            final_status = active_best_entry["status"]
            final_critic = active_best_entry.get("critic_feedback")

        terminal = False
        if objective == "train_until_correct" and round_best_entry is not None and round_best_entry["status"] == "success":
            terminal = True
        elif round_best_entry is None:
            terminal = True
        elif round_best_entry["status"] == "external_service_failed":
            terminal = True
            final_agent_decision = (history[-1].get("agent_decision") if history else None) or {
                "next_action": "pause_external_service",
                "stop": True,
                "resource_requests": [],
                "notes": ["generator_external_service_failure_circuit_breaker"],
            }
        else:
            repair_feedback = _feedback_snapshot(
                round_best_entry["candidate_snapshot"],
                round_best_entry["evaluation_snapshot"],
                round_best_entry["record_snapshot"],
            )
            rollback_candidate_id = None
            rollback_entry = None
            best_correct_candidate_id = store_payload.get("population_summary", {}).get("best_correct_candidate_id")
            if (
                best_correct_candidate_id
                and round_best_entry["status"] != "success"
                and best_correct_candidate_id != batch_best_candidate_id
            ):
                rollback_candidate_id = best_correct_candidate_id
                latest_rollback_candidate_id = rollback_candidate_id
                rollback_entry = _candidate_entry_from_store(candidate_store, rollback_candidate_id)
                if history:
                    history[-1]["rollback_candidate_id"] = rollback_candidate_id
                    history[-1]["rollback"] = {
                        "triggered": True,
                        "candidate_id": rollback_candidate_id,
                        "reason": "optimization_candidate_failed",
                    }
            planner_failure_summary = _planner_failure_summary(repair_feedback)
            repair_context = build_repair_context(
                task_name,
                language=language,
                tier=tier,
                failure_summary=planner_failure_summary,
                candidate_summary=store_payload.get("population_summary"),
                candidate_code=(rollback_entry["code"] if rollback_entry is not None else round_best_entry["code"]),
                error_type=round_best_entry["critic_feedback"].get("error_type"),
            )
            planner_critic_feedback = (
                round_best_entry["critic_feedback"]
                if round_best_entry["critic_feedback"].get("error_type") or round_best_entry["critic_feedback"].get("next_action")
                else planner_failure_summary
            )
            memory_reading_result = None
            if memory_guidance:
                memory_reading_result = run_memory_reading_session(
                    task_name=task_name,
                    task_family=task_family,
                    language=language,
                    stage="before_planner",
                    critic_feedback=planner_critic_feedback,
                    population_summary=store_payload.get("population_summary"),
                    selection_summary=store_payload.get("selection_summary"),
                    agent_decision=active_agent_decision,
                )
            planner_lesson_experience = (
                _planner_memory_experience(memory_reading_result)
                if memory_reading_result is not None and getattr(memory_reading_result, "ok", False)
                else {}
            )
            if history:
                if memory_reading_result is not None:
                    history[-1]["memory_reading"] = _snapshot_tool_result(memory_reading_result)
                    memory_payload = _unwrap_payload(memory_reading_result)
                    _append_agent_thought(
                        history[-1],
                        memory_payload.get("agent_thought"),
                    )
            planner_trajectory = build_agent_trajectory(
                task_name=task_name,
                task_family=task_family,
                language=language,
                objective=objective,
                round_id=round_index + 1,
                loop_stage="planner",
                task_context=repair_context,
                population_summary=store_payload.get("population_summary"),
                selection_summary=store_payload.get("selection_summary"),
                critic_feedback=planner_critic_feedback,
                agent_decision=active_agent_decision,
                latest_candidate_id=batch_best_candidate_id,
                latest_rollback_candidate_id=latest_rollback_candidate_id,
                history=history,
            )
            planner_evidence_packet = build_evidence_packet(
                task_context=repair_context,
                repair_feedback=repair_feedback,
                retrieved_experience=planner_lesson_experience,
                agent_trajectory=planner_trajectory,
                candidate_snapshot=round_best_entry["candidate_snapshot"],
                evaluation_snapshot=round_best_entry["evaluation_snapshot"],
                record_snapshot=round_best_entry["record_snapshot"],
                candidate_summary=store_payload.get("population_summary"),
                critic_feedback=planner_critic_feedback,
                agent_decision=active_agent_decision,
                optimization_plan=(active_agent_decision or {}).get("optimization_plan"),
                optimization_feedback=round_best_entry.get("optimization_feedback"),
                hypothesis_ledger=hypothesis_ledger,
                operator_ledger=operator_ledger,
                population_summary=store_payload.get("population_summary"),
                selection_summary=store_payload.get("selection_summary"),
                thoughts=_recent_agent_thoughts(history),
            )
            agent_decision = _sanitize_agent_decision(plan_next_round(
                task_name=task_name,
                task_family=task_family,
                round_id=round_index + 1,
                model=model,
                language=language,
                critic_feedback=planner_critic_feedback,
                selection_summary=store_payload.get("selection_summary"),
                population_summary=store_payload.get("population_summary"),
                task_context=repair_context,
                agent_trajectory=planner_trajectory,
                evidence_packet=planner_evidence_packet,
            ))
            if planner_lesson_experience:
                agent_decision["planner_retrieved_experience"] = deepcopy(planner_lesson_experience)
            agent_decision = _apply_population_exclusions_to_agent_decision(
                agent_decision,
                latest_population_update,
            )
            _append_agent_thoughts(history[-1], agent_decision.get("agent_thoughts"))
            history[-1]["agent_decision"] = agent_decision
            history[-1]["planner_trajectory"] = deepcopy(planner_trajectory)
            history[-1]["planner_evidence_packet"] = deepcopy(planner_evidence_packet)
            history[-1]["agent_roles"]["planner"] = _coerce_agent_role(
                (agent_decision or {}).get("agent_role"),
                "planner",
                model,
                default_status="invoked" if is_llm_model(model) else "heuristic",
            )
            history[-1]["next_loop"] = {
                "order": ["critic", "planner", "resource_requests", "generator", "bench"],
                "resource_request_count": len((agent_decision or {}).get("resource_requests") or []),
                "next_action": (agent_decision or {}).get("next_action"),
            }
            final_agent_decision = agent_decision
            current_plan = PlanDecision(
                task_name=str(task_name),
                round_id=round_index + 1,
                strategy=str(agent_decision.get("strategy") or current_plan.strategy),
                must_use_native_kernel=True,
                stop=bool(agent_decision.get("stop", False)),
                notes=list(agent_decision.get("notes") or []),
            )
            next_action = agent_decision.get("next_action")
            repair_policy = _sanitize_repair_policy(agent_decision.get("repair_policy") or {})
            if "retrieve_experience" not in repair_policy:
                repair_policy["retrieve_experience"] = bool(agent_decision.get("retrieve_experience"))
            if "retrieve_knowledge" not in repair_policy:
                repair_policy["retrieve_knowledge"] = bool(agent_decision.get("retrieve_knowledge"))
            seed_candidate_ids = list(agent_decision.get("seed_candidate_ids") or [])
            repair_targets = list(repair_policy.get("target_candidate_ids") or [])
            pending_parent_candidate_id = repair_targets[0] if repair_targets else (seed_candidate_ids[0] if seed_candidate_ids else batch_best_candidate_id)
            excluded_candidate_ids = _population_excluded_candidate_ids(agent_decision, latest_population_update)
            rollback_candidate_id = _guard_candidate_id_with_population_update(
                rollback_candidate_id,
                latest_population_update,
                excluded_candidate_ids,
            )
            if rollback_candidate_id and next_action in {"repair", "rewrite", "retry_generation"}:
                pending_parent_candidate_id = rollback_candidate_id
            pending_parent_candidate_id = _guard_candidate_id_with_population_update(
                pending_parent_candidate_id,
                latest_population_update,
                excluded_candidate_ids,
            )
            if next_action in {"repair", "retry_generation"}:
                active_feedback_base = repair_feedback
                active_repair_policy = repair_policy
                pending_origin = "repair" if next_action == "repair" else "retry_generation"
            elif next_action == "rewrite":
                active_feedback_base = None
                active_repair_policy = repair_policy
                pending_origin = "rewrite"
            else:
                active_feedback_base = None
                active_repair_policy = repair_policy
                pending_origin = str(next_action or "agent_step")
            active_task_context = repair_context
            active_agent_decision = agent_decision
            active_critic_feedback = round_best_entry["critic_feedback"]
            active_population_summary = store_payload.get("population_summary") or {}
            active_selection_summary = store_payload.get("selection_summary") or {}
            terminal = bool(agent_decision.get("stop"))

        _write_runtime_state(
            run_state_path,
            task_name=task_name,
            model=model,
            tier=tier,
            language=language,
            evolution_mode=evolution_mode,
            objective=objective,
            candidate_store=candidate_store,
            history=history,
            final_status=final_status,
            final_result=final_result,
            final_critic=final_critic,
            final_agent_decision=final_agent_decision,
            current_plan=current_plan,
            active_task_context=active_task_context,
            active_agent_decision=active_agent_decision,
            active_critic_feedback=active_critic_feedback,
            active_population_summary=active_population_summary,
            active_selection_summary=active_selection_summary,
            active_feedback_base=active_feedback_base,
            active_repair_policy=active_repair_policy,
            active_candidate_ids=active_candidate_ids,
            latest_population_update=latest_population_update,
            pending_parent_candidate_id=pending_parent_candidate_id,
            pending_origin=pending_origin,
            latest_rollback_candidate_id=latest_rollback_candidate_id,
            hypothesis_ledger=hypothesis_ledger,
            operator_ledger=operator_ledger,
            rebenchmark_history=active_rebenchmark_history,
            next_round_index=round_index + 1,
            terminal=terminal,
        )

        if terminal:
            break

        if round_index + 1 >= max_rounds:
            break

    summary = {
        "task_name": task_name,
        "model": model,
        "tier": tier,
        "language": language,
        "evolution_mode": evolution_mode,
        "objective": objective,
        "run_state_path": run_state_path,
        "resumed": bool(resume_state),
        "final_status": final_status,
        "round_count": _round_count(history),
        "history": history,
        "final_result": final_result,
        "critic_feedback": final_critic,
        "agent_decision": final_agent_decision,
        "population_update": latest_population_update,
        "hypothesis_ledger": hypothesis_ledger,
        "operator_ledger": operator_ledger,
    }
    store_payload = _candidate_store_payload(
        candidate_store,
        active_candidate_ids=active_candidate_ids or None,
        population_update=latest_population_update,
    )
    latest_external_failure = _latest_external_service_failure(history)
    if (
        latest_external_failure is not None
        and not store_payload.get("population_summary", {}).get("best_correct_candidate_id")
    ):
        final_result = deepcopy(latest_external_failure.get("candidate"))
        final_status = "external_service_failed"
        final_critic = latest_external_failure.get("critic")
        summary["final_status"] = final_status
        summary["final_result"] = final_result
        summary["critic_feedback"] = final_critic
    summary.update(store_payload)
    summary["optimization_state"] = _optimization_state_payload(
        store_payload,
        objective,
        latest_rollback_candidate_id=latest_rollback_candidate_id,
    )
    if isinstance(final_result, dict) and final_result.get("error"):
        summary["error"] = final_result.get("error")
    _write_runtime_state(
        run_state_path,
        task_name=task_name,
        model=model,
        tier=tier,
        language=language,
        evolution_mode=evolution_mode,
        objective=objective,
        candidate_store=candidate_store,
        history=history,
        final_status=final_status,
        final_result=final_result,
        final_critic=final_critic,
        final_agent_decision=final_agent_decision,
        current_plan=current_plan,
        active_task_context=active_task_context,
        active_agent_decision=active_agent_decision,
        active_critic_feedback=active_critic_feedback,
        active_population_summary=active_population_summary,
        active_selection_summary=active_selection_summary,
        active_feedback_base=active_feedback_base,
        active_repair_policy=active_repair_policy,
        active_candidate_ids=active_candidate_ids,
        latest_population_update=latest_population_update,
        pending_parent_candidate_id=pending_parent_candidate_id,
        pending_origin=pending_origin,
        latest_rollback_candidate_id=latest_rollback_candidate_id,
        hypothesis_ledger=hypothesis_ledger,
        operator_ledger=operator_ledger,
        rebenchmark_history=active_rebenchmark_history,
        next_round_index=_round_count(history),
        terminal=summary["final_status"] in {"success", "stopped"} or bool(final_agent_decision.get("stop")),
    )
    return summary
