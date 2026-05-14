from __future__ import annotations

import json
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dataset import dataset
from kernel_agent.benchmark_protocol import build_candidate_specs_from_run_state, run_benchmark_protocol
from kernel_agent.optimization_protocol import build_optimization_feedback
from kernel_agent.runner import run_task


TASK_OPTIMIZE_SESSION_SCHEMA_VERSION = "task_optimize_session_v1"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _load_json(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {}
    payload = json.loads(target.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_json_dump(payload), encoding="utf-8")


def _task_family(task_name: str) -> str:
    category = dataset.get(task_name, {}).get("category")
    if category:
        return category
    return str(task_name or "unknown").split("_", 1)[0] or "unknown"


def _best_correct_candidate_id(payload: dict[str, Any]) -> str | None:
    for source in (
        payload,
        payload.get("active_selection_summary"),
        payload.get("active_population_summary"),
        payload.get("population_summary"),
        payload.get("optimization_state"),
        payload.get("candidate_summary"),
    ):
        if isinstance(source, dict) and source.get("best_correct_candidate_id"):
            return str(source["best_correct_candidate_id"])
    store = payload.get("candidate_store") if isinstance(payload.get("candidate_store"), dict) else {}
    for candidate in store.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        checkpoint = candidate.get("checkpoint") if isinstance(candidate.get("checkpoint"), dict) else {}
        if candidate.get("status") == "success" or checkpoint.get("status") == "success":
            candidate_id = candidate.get("candidate_id")
            if candidate_id:
                return str(candidate_id)
    return None


def _candidate_is_correct(payload: dict[str, Any], candidate_id: str | None) -> bool:
    if not candidate_id:
        return False
    store = payload.get("candidate_store") if isinstance(payload.get("candidate_store"), dict) else {}
    for candidate in store.get("candidates") or []:
        if not isinstance(candidate, dict) or candidate.get("candidate_id") != candidate_id:
            continue
        checkpoint = candidate.get("checkpoint") if isinstance(candidate.get("checkpoint"), dict) else {}
        if candidate.get("status") == "success" or checkpoint.get("status") == "success":
            return True
    for entry in payload.get("history") or []:
        if isinstance(entry, dict) and entry.get("candidate_id") == candidate_id and entry.get("status") == "success":
            return True
    return False


def _continuation_policy(payload: dict[str, Any], best_correct_candidate_id: str) -> dict[str, Any]:
    latest = _latest_rebenchmark(payload)
    summary = latest.get("summary") if isinstance(latest.get("summary"), dict) else {}
    paired = latest.get("paired_comparison") if isinstance(latest.get("paired_comparison"), dict) else {}
    candidate_id = str(paired.get("candidate_id") or latest.get("candidate_id") or "")
    parent_candidate_id = str(paired.get("parent_candidate_id") or "")

    if summary.get("performance_claim_ready") is True and latest.get("candidate_id") == best_correct_candidate_id:
        reason = "baseline_performance_claim_ready"
        continuation_candidate_id = best_correct_candidate_id
    elif candidate_id == best_correct_candidate_id and paired.get("stable_relative_improved") is True:
        reason = "paired_relative_improvement_accepted"
        continuation_candidate_id = best_correct_candidate_id
    elif (
        candidate_id == best_correct_candidate_id
        and paired.get("stable_relative_measurement_ready") is True
        and paired.get("stable_relative_improved") is False
        and _candidate_is_correct(payload, parent_candidate_id)
    ):
        reason = "paired_relative_improvement_rejected"
        continuation_candidate_id = parent_candidate_id
    elif (
        candidate_id == best_correct_candidate_id
        and paired
        and paired.get("stable_relative_improved") is not True
        and _candidate_is_correct(payload, parent_candidate_id)
    ):
        reason = "paired_relative_improvement_unconfirmed"
        continuation_candidate_id = parent_candidate_id
    else:
        reason = "best_correct_without_hardened_pair_gate"
        continuation_candidate_id = best_correct_candidate_id

    return {
        "schema_version": "task_optimizer_continuation_policy_v1",
        "best_correct_candidate_id": best_correct_candidate_id,
        "continuation_candidate_id": continuation_candidate_id,
        "reason": reason,
        "paired_comparison": paired if paired else None,
    }


def _candidate_frontier_ids(payload: dict[str, Any]) -> list[str]:
    candidate_ids: list[str] = []
    for source in (
        payload,
        payload.get("active_selection_summary") if isinstance(payload.get("active_selection_summary"), dict) else {},
        payload.get("population_update") if isinstance(payload.get("population_update"), dict) else {},
    ):
        if not isinstance(source, dict):
            continue
        for key in ("active_candidate_ids", "survivor_candidate_ids", "seed_candidate_ids", "top_k_candidate_ids"):
            candidate_ids.extend(source.get(key) or [])
        for key in ("best_candidate_id", "best_correct_candidate_id"):
            if source.get(key):
                candidate_ids.append(source[key])
    return [str(candidate_id) for candidate_id in candidate_ids if candidate_id]


def _previous_excluded_candidate_ids(payload: dict[str, Any]) -> list[str]:
    candidate_ids: list[str] = []
    population_update = payload.get("population_update") if isinstance(payload.get("population_update"), dict) else {}
    candidate_ids.extend(population_update.get("excluded_candidate_ids") or [])
    for source in (
        payload.get("active_agent_decision") if isinstance(payload.get("active_agent_decision"), dict) else {},
        payload.get("agent_decision") if isinstance(payload.get("agent_decision"), dict) else {},
    ):
        if not isinstance(source, dict):
            continue
        candidate_ids.extend(source.get("excluded_candidate_ids") or [])
        optimization_plan = source.get("optimization_plan") if isinstance(source.get("optimization_plan"), dict) else {}
        candidate_ids.extend(optimization_plan.get("excluded_candidate_ids") or [])
    return [str(candidate_id) for candidate_id in candidate_ids if candidate_id]


def _excluded_candidate_ids_from_continuation_policy(
    policy: dict[str, Any],
    payload: dict[str, Any] | None = None,
) -> list[str]:
    reason = str(policy.get("reason") or "")
    best_correct_candidate_id = policy.get("best_correct_candidate_id")
    continuation_candidate_id = policy.get("continuation_candidate_id")
    candidate_ids = _previous_excluded_candidate_ids(payload) if isinstance(payload, dict) else []
    if (
        reason in {"paired_relative_improvement_rejected", "paired_relative_improvement_unconfirmed"}
        and best_correct_candidate_id
        and best_correct_candidate_id != continuation_candidate_id
    ):
        candidate_ids.append(str(best_correct_candidate_id))
        if isinstance(payload, dict):
            candidate_ids.extend(
                candidate_id
                for candidate_id in _candidate_frontier_ids(payload)
                if candidate_id != str(continuation_candidate_id)
            )
        return sorted({candidate_id for candidate_id in candidate_ids if candidate_id})
    if reason in {"paired_relative_improvement_accepted", "baseline_performance_claim_ready"}:
        accepted_candidate_id = continuation_candidate_id or best_correct_candidate_id
        candidate_ids = [
            candidate_id
            for candidate_id in candidate_ids
            if str(candidate_id) != str(accepted_candidate_id)
        ]
    return sorted({candidate_id for candidate_id in candidate_ids if candidate_id})


def _external_failure(payload: dict[str, Any]) -> bool:
    status = str(payload.get("final_status") or payload.get("status") or "")
    if status == "external_service_failed":
        return True
    for entry in payload.get("history") or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("status") == "external_service_failed":
            return True
        candidate = entry.get("candidate") if isinstance(entry.get("candidate"), dict) else {}
        candidate_payload = candidate.get("payload") if isinstance(candidate.get("payload"), dict) else {}
        if candidate.get("error_category") == "external_service" or candidate_payload.get("error_category") == "external_service":
            return True
    error = str(payload.get("error") or "").lower()
    return any(
        marker in error
        for marker in (
            "temporary failure in name resolution",
            "external_service",
            "timeout",
            "status_code",
            "403",
            "500",
        )
    )


def _candidate_benchmark_summary(benchmark_result: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    candidates = benchmark_result.get("candidates") if isinstance(benchmark_result.get("candidates"), dict) else {}
    summary = candidates.get(candidate_id)
    return summary if isinstance(summary, dict) else {}


def _numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _candidate_checkpoint_metrics(payload: dict[str, Any], candidate_id: str | None) -> dict[str, float]:
    if not candidate_id:
        return {}
    store = payload.get("candidate_store") if isinstance(payload.get("candidate_store"), dict) else {}
    for candidate in store.get("candidates") or []:
        if not isinstance(candidate, dict) or candidate.get("candidate_id") != candidate_id:
            continue
        metrics: dict[str, float] = {}
        for source in (
            candidate.get("checkpoint") if isinstance(candidate.get("checkpoint"), dict) else {},
            candidate.get("evaluation_summary") if isinstance(candidate.get("evaluation_summary"), dict) else {},
        ):
            for key in ("latency", "speedup", "effective_bandwidth_gbps"):
                value = _numeric(source.get(key))
                if value is not None:
                    metrics[key] = value
        return metrics
    return {}


def _numel(shape: Any) -> int | None:
    if not isinstance(shape, list) or not shape:
        return None
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            return None
        total *= dim
    return total


def _resolve_symbolic_shape(shape: Any, symbol_values: dict[str, int]) -> list[int] | None:
    if not isinstance(shape, list) or not shape:
        return None
    resolved: list[int] = []
    for dim in shape:
        if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0:
            resolved.append(dim)
            continue
        if isinstance(dim, str) and dim in symbol_values:
            resolved.append(symbol_values[dim])
            continue
        return None
    return resolved


def _task_workload_profile(task_name: str) -> dict[str, Any]:
    manifest_path = Path(__file__).resolve().parents[1] / "task_manifests" / f"{task_name}.json"
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    input_shapes = manifest.get("input_shapes") if isinstance(manifest.get("input_shapes"), list) else []
    input_shape = input_shapes[0] if input_shapes and isinstance(input_shapes[0], list) else None
    target_contract = manifest.get("target_contract") if isinstance(manifest.get("target_contract"), dict) else {}
    input_symbols = target_contract.get("input_symbols") if isinstance(target_contract.get("input_symbols"), list) else []
    symbol_values = {
        str(symbol): value
        for symbol, value in zip(input_symbols, input_shape or [])
        if isinstance(symbol, str) and isinstance(value, int) and not isinstance(value, bool)
    }
    output_shape = None
    outputs = target_contract.get("outputs") if isinstance(target_contract.get("outputs"), list) else []
    if outputs and isinstance(outputs[0], dict):
        output_shape = _resolve_symbolic_shape(outputs[0].get("shape"), symbol_values)
    profile = {
        "schema_version": "task_workload_profile_v1",
        "task_name": task_name,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "total_input_elements": _numel(input_shape),
        "total_output_elements": _numel(output_shape),
        "dtype": manifest.get("dtype"),
        "benchmark_protocol": deepcopy(manifest.get("benchmark_protocol"))
        if isinstance(manifest.get("benchmark_protocol"), dict)
        else None,
    }
    return {key: value for key, value in profile.items() if value is not None}


def _benchmark_payload_from_rebenchmark_summary(summary: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for source_key, target_key in (
        ("latency_mean", "latency"),
        ("speedup_mean", "speedup"),
        ("effective_bandwidth_gbps_mean", "effective_bandwidth_gbps"),
    ):
        value = _numeric(summary.get(source_key))
        if value is not None:
            payload[target_key] = value
    return payload


def _performance_profile_from_latest_rebenchmark(
    *,
    candidate_id: str,
    optimization_plan: dict[str, Any],
    latest_rebenchmark: dict[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(latest_rebenchmark, dict) or latest_rebenchmark.get("candidate_id") != candidate_id:
        return None
    summary = latest_rebenchmark.get("summary") if isinstance(latest_rebenchmark.get("summary"), dict) else {}
    benchmark_payload = _benchmark_payload_from_rebenchmark_summary(summary)
    feedback = build_optimization_feedback(
        candidate_id=candidate_id,
        status="success",
        evaluation_snapshot={
            "payload": {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": benchmark_payload,
            }
        },
        optimization_plan=optimization_plan,
    )
    if isinstance(feedback, dict) and isinstance(feedback.get("performance_profile"), dict):
        return feedback["performance_profile"]
    return None


def _operator_workload_signal(
    *,
    workload_profile: dict[str, Any],
    latest_rebenchmark: dict[str, Any],
) -> dict[str, Any]:
    total_input_elements = workload_profile.get("total_input_elements")
    workload_scale = "unknown"
    if isinstance(total_input_elements, int) and not isinstance(total_input_elements, bool):
        workload_scale = "tiny" if total_input_elements <= 4096 else "small" if total_input_elements <= 65536 else "normal"
    summary = latest_rebenchmark.get("summary") if isinstance(latest_rebenchmark.get("summary"), dict) else {}
    paired = (
        latest_rebenchmark.get("paired_comparison")
        if isinstance(latest_rebenchmark.get("paired_comparison"), dict)
        else {}
    )
    reasons = [str(reason) for reason in paired.get("relative_improvement_reasons") or []]
    latency = _numeric(summary.get("latency_mean") or summary.get("latency"))
    measurement_noise_dominated = paired.get("stable_relative_measurement_ready") is False and any(
        reason
        in {
            "parent_measurement_not_stable",
            "candidate_measurement_not_stable",
            "pairwise_win_rate_below_threshold",
            "pairwise_relative_speedup_lower_bound_below_threshold",
        }
        for reason in reasons
    )
    launch_overhead_sensitive = workload_scale == "tiny" or (latency is not None and latency < 0.1)
    return {
        "schema_version": "workload_signal_profile_v1",
        "workload_scale": workload_scale,
        "launch_overhead_sensitive": launch_overhead_sensitive,
        "measurement_noise_dominated": measurement_noise_dominated,
        "evidence": reasons,
    }


def _rebenchmark_summary_metrics(latest_rebenchmark: dict[str, Any], candidate_id: str | None) -> dict[str, float]:
    if not candidate_id or latest_rebenchmark.get("candidate_id") != candidate_id:
        return {}
    summary = latest_rebenchmark.get("summary") if isinstance(latest_rebenchmark.get("summary"), dict) else {}
    metrics: dict[str, float] = {}
    for metric_key, summary_keys in {
        "latency": ("latency_mean", "latency_median", "latency"),
        "speedup": ("speedup_mean", "speedup_median", "speedup"),
        "effective_bandwidth_gbps": (
            "effective_bandwidth_gbps_mean",
            "effective_bandwidth_gbps_median",
            "effective_bandwidth_gbps",
        ),
    }.items():
        for summary_key in summary_keys:
            value = _numeric(summary.get(summary_key))
            if value is not None:
                metrics[metric_key] = value
                break
    return metrics


def _baseline_metrics_for_candidate(
    payload: dict[str, Any],
    candidate_id: str | None,
    latest_rebenchmark: dict[str, Any] | None = None,
) -> dict[str, float]:
    metrics = _candidate_checkpoint_metrics(payload, candidate_id)
    if isinstance(latest_rebenchmark, dict):
        metrics.update(_rebenchmark_summary_metrics(latest_rebenchmark, candidate_id))
    return metrics


def _primary_metric_for_objective(objective: Any) -> str:
    text = str(objective or "").strip().lower()
    if text in {"", "train_then_optimize", "train_until_correct", "performance", "optimize", "optimize_task"}:
        return "latency"
    if "latency" in text:
        return "latency"
    if "speedup" in text:
        return "speedup"
    if "bandwidth" in text:
        return "effective_bandwidth_gbps"
    return "latency"


def _candidate_parent_id(payload: dict[str, Any], candidate_id: str) -> str | None:
    for entry in reversed(payload.get("history") or []):
        if not isinstance(entry, dict) or entry.get("candidate_id") != candidate_id:
            continue
        parent_id = entry.get("parent_candidate_id")
        if parent_id:
            return str(parent_id)
        plan = entry.get("candidate_plan") if isinstance(entry.get("candidate_plan"), dict) else {}
        application = plan.get("operator_application") if isinstance(plan.get("operator_application"), dict) else {}
        parent_id = application.get("parent_candidate_id")
        if parent_id:
            return str(parent_id)
    return None


def _latest_rebenchmark(payload: dict[str, Any]) -> dict[str, Any]:
    latest = payload.get("latest_rebenchmark")
    if isinstance(latest, dict):
        return latest
    optimization_state = payload.get("optimization_state") if isinstance(payload.get("optimization_state"), dict) else {}
    latest = optimization_state.get("latest_rebenchmark")
    if isinstance(latest, dict):
        return latest
    history = payload.get("rebenchmark_history") if isinstance(payload.get("rebenchmark_history"), list) else []
    if history and isinstance(history[-1], dict):
        return history[-1]
    return {}


def _rebenchmark_history_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    history = payload.get("rebenchmark_history") if isinstance(payload.get("rebenchmark_history"), list) else []
    entries = []
    for entry in history:
        if not isinstance(entry, dict) or not entry.get("candidate_id"):
            continue
        entries.append(
            {
                "iteration": entry.get("iteration"),
                "candidate_id": entry.get("candidate_id"),
                "summary": entry.get("summary") if isinstance(entry.get("summary"), dict) else {},
                "summary_path": entry.get("summary_path"),
                "paired_comparison": entry.get("paired_comparison")
                if isinstance(entry.get("paired_comparison"), dict)
                else None,
            }
        )
    return entries


def _operator_application_from_history_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("candidate_plan", "agent_decision", "optimization_feedback"):
        source = entry.get(key)
        if isinstance(source, dict) and isinstance(source.get("operator_application"), dict):
            return source["operator_application"]
    return None


def _operator_application_matches_candidate(application: dict[str, Any], candidate_id: str) -> bool:
    if application.get("parent_candidate_id") == candidate_id or application.get("baseline_candidate_id") == candidate_id:
        return True
    return candidate_id in set(application.get("target_candidate_ids") or [])


def _latest_operator_application(payload: dict[str, Any], *, candidate_id: str | None = None) -> dict[str, Any] | None:
    if candidate_id:
        for entry in reversed(payload.get("history") or []):
            if not isinstance(entry, dict) or entry.get("candidate_id") != candidate_id:
                continue
            application = _operator_application_from_history_entry(entry)
            if application is not None:
                return application
        for source in (
            payload.get("active_agent_decision"),
            payload.get("agent_decision"),
            payload.get("optimization_plan"),
        ):
            if not isinstance(source, dict):
                continue
            application = source.get("operator_application")
            if isinstance(application, dict) and _operator_application_matches_candidate(application, candidate_id):
                return application
            plan = source.get("optimization_plan")
            if isinstance(plan, dict) and isinstance(plan.get("operator_application"), dict):
                application = plan["operator_application"]
                if _operator_application_matches_candidate(application, candidate_id):
                    return application
        return None
    for source in (
        payload.get("active_agent_decision"),
        payload.get("agent_decision"),
        payload.get("optimization_plan"),
    ):
        if not isinstance(source, dict):
            continue
        application = source.get("operator_application")
        if isinstance(application, dict):
            return application
        plan = source.get("optimization_plan")
        if isinstance(plan, dict) and isinstance(plan.get("operator_application"), dict):
            return plan["operator_application"]
    for entry in reversed(payload.get("history") or []):
        if not isinstance(entry, dict):
            continue
        application = _operator_application_from_history_entry(entry)
        if application is not None:
            return application
    return None


def _latest_optimization_reflection(payload: dict[str, Any], *, candidate_id: str | None = None) -> dict[str, Any]:
    for entry in reversed(payload.get("history") or []):
        if not isinstance(entry, dict):
            continue
        if candidate_id and entry.get("candidate_id") != candidate_id:
            continue
        reflection = entry.get("optimization_reflection")
        if isinstance(reflection, dict):
            return reflection
    return {}


def _rollback_surviving_memory_candidate_id(
    payload: dict[str, Any],
    *,
    continuation_candidate_id: str,
    latest_rebenchmark: dict[str, Any],
    continuation_policy: dict[str, Any],
) -> str:
    rebenchmarked_candidate_id = str(latest_rebenchmark.get("candidate_id") or "")
    if not rebenchmarked_candidate_id or rebenchmarked_candidate_id == continuation_candidate_id:
        return continuation_candidate_id

    reason = str(continuation_policy.get("reason") or "")
    paired = latest_rebenchmark.get("paired_comparison") if isinstance(latest_rebenchmark.get("paired_comparison"), dict) else {}
    paired_candidate_id = str(paired.get("candidate_id") or rebenchmarked_candidate_id)
    paired_parent_id = str(paired.get("parent_candidate_id") or "")
    rollback_reason = reason in {
        "paired_relative_improvement_rejected",
        "paired_relative_improvement_unconfirmed",
    }
    paired_descendant_not_promoted = (
        bool(paired)
        and paired_candidate_id == rebenchmarked_candidate_id
        and paired_parent_id == continuation_candidate_id
        and paired.get("stable_relative_improved") is not True
    )
    is_rejected_descendant = (
        (rollback_reason or paired_descendant_not_promoted)
        and paired_candidate_id == rebenchmarked_candidate_id
        and paired_parent_id == continuation_candidate_id
    )
    if not is_rejected_descendant:
        return continuation_candidate_id

    has_operator_memory = _latest_operator_application(payload, candidate_id=rebenchmarked_candidate_id) is not None
    has_reflection_memory = bool(_latest_optimization_reflection(payload, candidate_id=rebenchmarked_candidate_id))
    if has_operator_memory or has_reflection_memory:
        return rebenchmarked_candidate_id
    return continuation_candidate_id


def _paired_rejection_avoid_repeating(
    *,
    latest_rebenchmark: dict[str, Any],
    previous_operator_application: dict[str, Any] | None,
    memory_candidate_id: str,
    continuation_candidate_id: str,
) -> list[str]:
    paired = latest_rebenchmark.get("paired_comparison") if isinstance(latest_rebenchmark.get("paired_comparison"), dict) else {}
    if not paired:
        return []
    if str(paired.get("candidate_id") or "") != str(memory_candidate_id):
        return []
    if str(paired.get("parent_candidate_id") or "") != str(continuation_candidate_id):
        return []
    if paired.get("stable_relative_improved") is True:
        return []

    avoid = ["paired_relative_not_improved"]
    avoid.extend(str(reason) for reason in paired.get("relative_improvement_reasons") or [])
    previous = previous_operator_application if isinstance(previous_operator_application, dict) else {}
    previous_operator_id = previous.get("operator_id") or previous.get("variation_operator_id")
    if previous_operator_id:
        avoid.append(str(previous_operator_id))
    return sorted({item for item in avoid if item})


def _paired_rebenchmark_rejection_reason(paired_comparison: dict[str, Any]) -> str:
    if paired_comparison.get("stable_relative_measurement_ready") is not True:
        return "paired_relative_measurement_unstable"
    if paired_comparison.get("stable_relative_improved") is not True:
        return "paired_relative_not_improved"
    return "paired_relative_improved"


def _build_paired_rebenchmark_reflection(
    *,
    payload: dict[str, Any],
    candidate_id: str,
    summary: dict[str, Any],
    paired_comparison: dict[str, Any],
) -> dict[str, Any] | None:
    if paired_comparison.get("stable_relative_improved") is True:
        return None
    parent_candidate_id = str(paired_comparison.get("parent_candidate_id") or "")
    if str(paired_comparison.get("candidate_id") or candidate_id) != str(candidate_id):
        return None

    history_entry = None
    for entry in reversed(payload.get("history") or []):
        if isinstance(entry, dict) and entry.get("candidate_id") == candidate_id:
            history_entry = entry
            break
    if history_entry is None:
        return None

    prior_reflection = (
        history_entry.get("paired_rebenchmark_reflection")
        if isinstance(history_entry.get("paired_rebenchmark_reflection"), dict)
        else history_entry.get("optimization_reflection")
        if isinstance(history_entry.get("optimization_reflection"), dict)
        else {}
    )
    application = _operator_application_from_history_entry(history_entry) or {}
    operator_id = (
        application.get("operator_id")
        or application.get("variation_operator_id")
        or prior_reflection.get("operator_id")
    )
    operator_params = (
        application.get("operator_params")
        if isinstance(application.get("operator_params"), dict)
        else prior_reflection.get("operator_params")
        if isinstance(prior_reflection.get("operator_params"), dict)
        else {}
    )
    rejection_reason = _paired_rebenchmark_rejection_reason(paired_comparison)
    avoid_repeating = _paired_rejection_avoid_repeating(
        latest_rebenchmark={
            "candidate_id": candidate_id,
            "summary": summary,
            "paired_comparison": paired_comparison,
        },
        previous_operator_application=application,
        memory_candidate_id=candidate_id,
        continuation_candidate_id=parent_candidate_id,
    )
    operator_family = prior_reflection.get("operator_family")
    if not operator_family and isinstance(operator_id, str):
        operator_family = "triton_local_reduce_pack" if operator_id.startswith("triton_local_reduce_pack_") else operator_id
    lesson = (
        f"{payload.get('task_name') or 'task'} candidate {candidate_id} using "
        f"{operator_id or 'unknown_operator'} was not promotion-ready under paired rebenchmark "
        f"against {parent_candidate_id}; rejection={rejection_reason}. "
        "Do not treat optimistic checkpoint improvement as a safe baseline promotion without stable paired evidence."
    )
    return {
        "schema_version": "optimization_reflection_v1",
        "task_name": payload.get("task_name"),
        "task_family": (
            (payload.get("active_population_summary") or {}).get("task_family")
            if isinstance(payload.get("active_population_summary"), dict)
            else _task_family(str(payload.get("task_name") or ""))
        ),
        "candidate_id": candidate_id,
        "generation_round": history_entry.get("round"),
        "parent_candidate_id": history_entry.get("parent_candidate_id") or parent_candidate_id,
        "baseline_candidate_id": parent_candidate_id,
        "rollback_candidate_id": parent_candidate_id,
        "operator_id": operator_id,
        "operator_family": operator_family,
        "operator_params": deepcopy(operator_params),
        "scope": "task_local",
        "confidence": "medium",
        "evidence_strength": "paired_rebenchmark_rejection",
        "hardware_scope": {},
        "shape_scope": {},
        "contradicted_by": [candidate_id],
        "accepted": False,
        "improved": False,
        "correctness_passed": True,
        "rejection_reason": rejection_reason,
        "candidate_metric": _numeric(summary.get("latency_mean") or summary.get("latency")),
        "baseline_metric": _numeric(paired_comparison.get("parent_latency_mean")),
        "performance_hypothesis": prior_reflection.get("performance_hypothesis"),
        "suspected_bottleneck": rejection_reason,
        "bottleneck_type": rejection_reason,
        "recommended_next_operator": "switch_operator_or_params_from_safe_baseline",
        "avoid_repeating": avoid_repeating,
        "success_points": ["candidate_preserved_correctness"],
        "failure_points": [rejection_reason, *list(paired_comparison.get("relative_improvement_reasons") or [])],
        "lesson": lesson,
        "evidence_refs": [candidate_id, parent_candidate_id, "paired_rebenchmark"],
        "paired_comparison": deepcopy(paired_comparison),
    }


def _attach_paired_rebenchmark_reflection(
    payload: dict[str, Any],
    *,
    candidate_id: str,
    summary: dict[str, Any],
    paired_comparison: dict[str, Any] | None,
    record_optimization_result_fn: Callable[..., Any] | None = None,
) -> None:
    if not isinstance(paired_comparison, dict):
        return
    reflection = _build_paired_rebenchmark_reflection(
        payload=payload,
        candidate_id=candidate_id,
        summary=summary if isinstance(summary, dict) else {},
        paired_comparison=paired_comparison,
    )
    if not reflection:
        return
    for entry in reversed(payload.get("history") or []):
        if isinstance(entry, dict) and entry.get("candidate_id") == candidate_id:
            entry["paired_rebenchmark_reflection"] = reflection
            _adjust_search_hypothesis_outcome_from_rebenchmark(
                entry,
                summary=summary if isinstance(summary, dict) else {},
                paired_comparison=paired_comparison,
            )
            _record_paired_rebenchmark_adjusted_lesson(
                payload,
                entry,
                reflection=reflection,
                record_optimization_result_fn=record_optimization_result_fn,
            )
            return


def _record_paired_rebenchmark_adjusted_lesson(
    payload: dict[str, Any],
    entry: dict[str, Any],
    *,
    reflection: dict[str, Any],
    record_optimization_result_fn: Callable[..., Any] | None = None,
) -> None:
    optimization_feedback = entry.get("optimization_feedback")
    if not isinstance(optimization_feedback, dict):
        optimization_feedback = {}
    adjusted_outcome = entry.get("search_hypothesis_outcome")
    if isinstance(adjusted_outcome, dict):
        optimization_feedback = deepcopy(optimization_feedback)
        optimization_feedback["search_hypothesis_outcome"] = deepcopy(adjusted_outcome)
        reflection = deepcopy(reflection)
        reflection["search_hypothesis_outcome"] = deepcopy(adjusted_outcome)
        entry["paired_rebenchmark_reflection"] = deepcopy(reflection)
    candidate_plan = entry.get("candidate_plan") if isinstance(entry.get("candidate_plan"), dict) else {}
    plan = (
        candidate_plan.get("optimization_plan")
        if isinstance(candidate_plan.get("optimization_plan"), dict)
        else {}
    )
    application = _operator_application_from_history_entry(entry) or {}
    optimization_plan = deepcopy(plan)
    optimization_plan.setdefault("objective", payload.get("objective") or "optimize_latency")
    optimization_plan.setdefault("baseline_candidate_id", reflection.get("baseline_candidate_id"))
    optimization_plan.setdefault("rollback_candidate_id", reflection.get("rollback_candidate_id"))
    optimization_plan.setdefault("operator_application", deepcopy(application))
    if application:
        optimization_plan.setdefault("operator_id", application.get("operator_id") or application.get("variation_operator_id"))
        optimization_plan.setdefault("operator_params", deepcopy(application.get("operator_params") or {}))

    if record_optimization_result_fn is None:
        from kernel_agent.tools import record_optimization_result as record_optimization_result_fn

    try:
        record_result = record_optimization_result_fn(
            payload.get("task_name") or reflection.get("task_name") or "unknown_task",
            optimization_plan,
            optimization_feedback,
            evaluation_payload={
                "status": entry.get("status"),
                "benchmark": {
                    "source": "paired_rebenchmark",
                    "paired_comparison": deepcopy(reflection.get("paired_comparison") or {}),
                },
            },
            candidate_id=entry.get("candidate_id") or reflection.get("candidate_id"),
            generation_round=entry.get("round") or reflection.get("generation_round"),
            parent_candidate_id=entry.get("parent_candidate_id") or reflection.get("parent_candidate_id"),
            optimization_reflection=reflection,
            source="paired_rebenchmark",
        )
        entry["paired_rebenchmark_optimization_record"] = (
            record_result
            if isinstance(record_result, dict)
            else {
                "ok": getattr(record_result, "ok", None),
                "stage": getattr(record_result, "stage", "record_optimization_result"),
                "payload": getattr(record_result, "payload", {}),
                "error": getattr(record_result, "error", None),
            }
        )
    except Exception as exc:
        entry["paired_rebenchmark_optimization_record"] = {
            "ok": False,
            "stage": "record_optimization_result",
            "error": str(exc),
        }


def _adjust_search_hypothesis_outcome_from_rebenchmark(
    entry: dict[str, Any],
    *,
    summary: dict[str, Any],
    paired_comparison: dict[str, Any],
) -> None:
    outcome = entry.get("search_hypothesis_outcome")
    if not isinstance(outcome, dict):
        return
    adjusted = deepcopy(outcome)
    reasons = list(paired_comparison.get("relative_improvement_reasons") or [])
    blockers = list(summary.get("performance_claim_reasons") or [])
    stable_relative_ready = paired_comparison.get("stable_relative_measurement_ready")
    stable_relative_improved = paired_comparison.get("stable_relative_improved")
    performance_claim_ready = summary.get("performance_claim_ready")
    if stable_relative_improved is True:
        adjusted["outcome"] = "supported"
        adjusted["reason"] = "paired_rebenchmark_supported"
        adjusted["requires_rebenchmark"] = False
        adjusted["provisional_support"] = False
        adjusted["expand_next"] = True
        adjusted["prune_next"] = False
    elif stable_relative_ready is False or summary.get("stable_measurement_ready") is False:
        adjusted["outcome"] = "inconclusive"
        adjusted["reason"] = "paired_rebenchmark_measurement_unstable"
        adjusted["requires_rebenchmark"] = True
        adjusted["provisional_support"] = bool(outcome.get("outcome") == "supported" or outcome.get("provisional_support"))
        adjusted["expand_next"] = False
        adjusted["prune_next"] = False
    elif stable_relative_improved is False or performance_claim_ready is False:
        adjusted["outcome"] = "rejected"
        adjusted["reason"] = "paired_rebenchmark_not_improved"
        adjusted["requires_rebenchmark"] = False
        adjusted["provisional_support"] = False
        adjusted["expand_next"] = False
        adjusted["prune_next"] = True
    else:
        return
    adjusted["benchmark_stability"] = {
        "stable_measurement_ready": summary.get("stable_measurement_ready"),
        "stable_relative_measurement_ready": stable_relative_ready,
        "stable_relative_improved": stable_relative_improved,
        "performance_claim_ready": performance_claim_ready,
        "blockers": blockers,
        "relative_improvement_reasons": reasons,
        "paired_relative_speedup_mean": paired_comparison.get("relative_speedup_mean"),
        "pairwise_win_rate": paired_comparison.get("pairwise_win_rate"),
    }
    adjusted["paired_rebenchmark_adjusted"] = True
    adjusted["paired_rebenchmark_candidate_id"] = paired_comparison.get("candidate_id")
    adjusted["paired_rebenchmark_parent_candidate_id"] = paired_comparison.get("parent_candidate_id")
    entry["search_hypothesis_outcome"] = adjusted
    optimization_feedback = entry.get("optimization_feedback")
    if isinstance(optimization_feedback, dict):
        optimization_feedback["search_hypothesis_outcome"] = deepcopy(adjusted)
    optimization_reflection = entry.get("optimization_reflection")
    if isinstance(optimization_reflection, dict):
        optimization_reflection["search_hypothesis_outcome"] = deepcopy(adjusted)


def _persist_latest_rebenchmark(
    run_state_path: str | Path,
    *,
    iteration_index: int,
    candidate_id: str,
    summary: dict[str, Any],
    summary_path: str | None,
    paired_comparison: dict[str, Any] | None = None,
    previous_benchmarks: list[dict[str, Any]] | None = None,
) -> None:
    payload = _load_json(run_state_path)
    latest = {
        "schema_version": "task_optimizer_rebenchmark_v1",
        "iteration": iteration_index,
        "candidate_id": candidate_id,
        "summary": summary,
        "summary_path": summary_path,
    }
    if paired_comparison:
        latest["paired_comparison"] = paired_comparison
    history = payload.get("rebenchmark_history") if isinstance(payload.get("rebenchmark_history"), list) else []
    if previous_benchmarks:
        history = [
            {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": entry.get("iteration"),
                "candidate_id": entry.get("candidate_id"),
                "summary": entry.get("summary") if isinstance(entry.get("summary"), dict) else {},
                "summary_path": entry.get("summary_path"),
                "paired_comparison": entry.get("paired_comparison")
                if isinstance(entry.get("paired_comparison"), dict)
                else None,
            }
            for entry in previous_benchmarks
            if isinstance(entry, dict) and entry.get("candidate_id")
        ]
    history.append(latest)
    payload["latest_rebenchmark"] = latest
    payload["rebenchmark_history"] = history
    optimization_state = payload.get("optimization_state") if isinstance(payload.get("optimization_state"), dict) else {}
    optimization_state["latest_rebenchmark"] = latest
    optimization_state["rebenchmark_history"] = history
    payload["optimization_state"] = optimization_state
    _write_json(run_state_path, payload)


def _claim_ready(summary: dict[str, Any], *, min_speedup: float) -> bool:
    if "performance_claim_ready" in summary:
        return bool(summary.get("performance_claim_ready"))
    if summary.get("claim_readiness") != "claim_ready":
        return False
    speedup = summary.get("speedup_mean")
    if not isinstance(speedup, (int, float)):
        return False
    return float(speedup) >= float(min_speedup)


def _run_status(session_status: str, event_count: int) -> str:
    if session_status == "external_service_blocked":
        return "provider_blocked"
    if event_count:
        return "ran"
    return "not_started"


def _best_correct_status(best_correct_candidate_id: str | None) -> str:
    return "available" if best_correct_candidate_id else "missing"


def _optimization_attempt_status(
    *,
    session_status: str,
    best_correct_candidate_id: str | None,
    event_count: int,
    provider_failure_count: int,
) -> str:
    if provider_failure_count and not best_correct_candidate_id:
        return "provider_failed"
    if session_status == "external_service_blocked":
        return "provider_failed"
    if session_status == "claim_ready":
        return "claim_ready"
    if event_count and best_correct_candidate_id:
        return "budget_exhausted" if session_status == "budget_exhausted" else "attempted"
    if event_count:
        return session_status
    return "not_attempted"


def _baseline_performance_claim_status(benchmarks: list[dict[str, Any]]) -> str:
    if not benchmarks:
        return "not_measured"
    latest_summary = benchmarks[-1].get("summary") if isinstance(benchmarks[-1].get("summary"), dict) else {}
    if latest_summary.get("performance_claim_ready"):
        return "improved"
    if latest_summary.get("stable_measurement_ready"):
        return "not_improved"
    if latest_summary:
        return "measurement_not_stable"
    return "not_measured"


def _relative_improvement_status(benchmarks: list[dict[str, Any]]) -> str:
    if not benchmarks:
        return "not_measured"
    paired = benchmarks[-1].get("paired_comparison")
    if not isinstance(paired, dict):
        return "not_measured"
    if paired.get("stable_relative_improved") is True:
        return "relative_improved"
    if paired.get("stable_relative_measurement_ready") is True:
        return "not_improved"
    return "measurement_not_stable"


def _performance_improvement_status(benchmarks: list[dict[str, Any]]) -> str:
    baseline_status = _baseline_performance_claim_status(benchmarks)
    if baseline_status == "improved":
        return "improved"
    relative_status = _relative_improvement_status(benchmarks)
    if relative_status == "relative_improved":
        return "relative_improved"
    if relative_status == "not_improved":
        return "not_improved"
    return baseline_status


def _elapsed_seconds(start: float) -> float:
    return round(max(0.0, time.perf_counter() - start), 6)


def _role_timing_from_history(payload: dict[str, Any], *, start_history_len: int) -> dict[str, dict[str, Any]]:
    history = payload.get("history") if isinstance(payload.get("history"), list) else []
    role_timing: dict[str, dict[str, Any]] = {}
    for entry in history[max(0, start_history_len) :]:
        if not isinstance(entry, dict):
            continue
        roles = entry.get("agent_roles") if isinstance(entry.get("agent_roles"), dict) else {}
        for role_name, role_payload in roles.items():
            if not isinstance(role_payload, dict):
                continue
            runtime = role_payload.get("runtime") if isinstance(role_payload.get("runtime"), dict) else {}
            elapsed_ms = runtime.get("elapsed_ms")
            if not isinstance(elapsed_ms, (int, float)):
                continue
            role = role_timing.setdefault(
                str(role_name),
                {
                    "schema_version": "task_optimize_role_timing_v1",
                    "call_count": 0,
                    "elapsed_ms_total": 0,
                },
            )
            role["call_count"] += 1
            role["elapsed_ms_total"] += int(elapsed_ms)
    return role_timing


def _default_run_state_path(
    *,
    task_name: str,
    language: str,
    artifacts_root: str | Path,
    session_id: str,
) -> Path:
    return Path(artifacts_root) / "task_optimize" / f"{session_id}_{task_name}_{language}" / "run_state.json"


def _benchmark_output_dir(
    *,
    run_state_path: str | Path,
    iteration_index: int,
    candidate_id: str,
) -> Path:
    return Path(run_state_path).parent / "rebenchmarks" / f"iter_{iteration_index:03d}_{candidate_id}"


def prepare_next_optimization_state(
    run_state_path: str | Path,
    *,
    objective: str,
    language: str,
    strategy: str | None = None,
    memory_guidance: bool = True,
) -> bool:
    """Reopen a stopped run_state so the next resume continues optimizing one task.

    `run_task` is still the inner agent loop. This function only converts a
    terminal correct checkpoint into the next optimizer seed, which prevents the
    user from having to create a new campaign/job for the same task.
    """

    payload = _load_json(run_state_path)
    best_candidate_id = _best_correct_candidate_id(payload)
    if not best_candidate_id:
        return False
    continuation_policy = _continuation_policy(payload, best_candidate_id)
    excluded_candidate_ids = _excluded_candidate_ids_from_continuation_policy(continuation_policy, payload)
    continuation_candidate_id = str(continuation_policy.get("continuation_candidate_id") or best_candidate_id)

    task_name = str(payload.get("task_name") or "")
    task_family = (
        (payload.get("active_population_summary") or {}).get("task_family")
        if isinstance(payload.get("active_population_summary"), dict)
        else None
    ) or _task_family(task_name)
    next_round_index = int(payload.get("next_round_index") or len(payload.get("history") or []))
    strategy = strategy or (
        f"Continue optimizing {continuation_candidate_id} for {objective}; preserve target_contract, "
        "candidate interface, correctness, and rollback to the safe checkpoint if a mutation fails."
    )
    if continuation_candidate_id != best_candidate_id:
        strategy = (
            f"{strategy} Best correct candidate is {best_candidate_id}, but continue from "
            f"{continuation_candidate_id} because {continuation_policy.get('reason')}."
        )
    latest_rebenchmark = _latest_rebenchmark(payload)
    latest_rebenchmark_summary = (
        latest_rebenchmark.get("summary") if isinstance(latest_rebenchmark.get("summary"), dict) else {}
    )
    rebenchmarked_candidate_id = (
        str(latest_rebenchmark.get("candidate_id"))
        if latest_rebenchmark.get("candidate_id")
        else best_candidate_id
    )
    effective_rebenchmark_summary = (
        latest_rebenchmark_summary if rebenchmarked_candidate_id == continuation_candidate_id else {}
    )
    memory_candidate_id = (
        _rollback_surviving_memory_candidate_id(
            payload,
            continuation_candidate_id=continuation_candidate_id,
            latest_rebenchmark=latest_rebenchmark,
            continuation_policy=continuation_policy,
        )
        if memory_guidance
        else continuation_candidate_id
    )
    previous_operator_application = _latest_operator_application(payload, candidate_id=memory_candidate_id)
    if previous_operator_application is None and memory_candidate_id != continuation_candidate_id:
        previous_operator_application = _latest_operator_application(payload, candidate_id=continuation_candidate_id)
    latest_reflection = _latest_optimization_reflection(payload, candidate_id=memory_candidate_id)
    if not latest_reflection and memory_candidate_id != continuation_candidate_id:
        latest_reflection = _latest_optimization_reflection(payload, candidate_id=continuation_candidate_id)
    avoid_repeating = (
        list(latest_reflection.get("avoid_repeating") or [])
        if memory_guidance and isinstance(latest_reflection.get("avoid_repeating"), list)
        else []
    )
    if memory_guidance:
        avoid_repeating = sorted(
            {
                *avoid_repeating,
                *_paired_rejection_avoid_repeating(
                    latest_rebenchmark=latest_rebenchmark,
                    previous_operator_application=previous_operator_application,
                    memory_candidate_id=memory_candidate_id,
                    continuation_candidate_id=continuation_candidate_id,
                ),
            }
        )
    workload_profile = _task_workload_profile(task_name)
    if avoid_repeating:
        strategy = f"{strategy} Avoid repeating prior failed operator hints: {', '.join(avoid_repeating)}."
    rollback_surviving_memory = {
        "schema_version": "rollback_surviving_memory_v1",
        "code_continuation_candidate_id": continuation_candidate_id,
        "memory_candidate_id": memory_candidate_id,
        "source": "latest_rejected_descendant"
        if memory_candidate_id != continuation_candidate_id
        else "code_continuation_candidate",
        "latest_rebenchmark_candidate_id": rebenchmarked_candidate_id,
        "enabled": bool(memory_guidance),
    }
    optimization_plan = {
        "objective": objective,
        "primary_metric": _primary_metric_for_objective(objective),
        "direction": "minimize",
        "baseline_candidate_id": continuation_candidate_id,
        "rollback_candidate_id": continuation_candidate_id,
        "mutation_intent": strategy,
        "risk_level": "medium",
        "acceptance_criteria": {
            "must_pass_correctness": True,
            "promote_only_if_faster_than_baseline_candidate": True,
            "fallback_to_candidate_id": continuation_candidate_id,
        },
        "continuation_policy": continuation_policy,
        "rollback_surviving_memory": rollback_surviving_memory,
        "excluded_candidate_ids": excluded_candidate_ids,
    }
    if latest_rebenchmark:
        optimization_plan["latest_rebenchmark"] = latest_rebenchmark
    baseline_metrics = _baseline_metrics_for_candidate(
        payload,
        continuation_candidate_id,
        latest_rebenchmark=latest_rebenchmark,
    )
    if baseline_metrics:
        optimization_plan["baseline_metrics"] = baseline_metrics
    if workload_profile:
        optimization_plan["workload_profile"] = workload_profile
    performance_profile = _performance_profile_from_latest_rebenchmark(
        candidate_id=rebenchmarked_candidate_id,
        optimization_plan=optimization_plan,
        latest_rebenchmark=latest_rebenchmark,
    )
    if performance_profile:
        optimization_plan["performance_profile"] = performance_profile
    agent_decision = {
        "next_action": "optimize",
        "strategy": strategy,
        "seed_candidate_ids": [continuation_candidate_id],
        "rollback_candidate_id": continuation_candidate_id,
        "retrieve_experience": True,
        "retrieve_knowledge": True,
        "use_episode_agent": True,
        "optimization_plan": optimization_plan,
        "continuation_policy": continuation_policy,
        "rollback_surviving_memory": rollback_surviving_memory,
        "excluded_candidate_ids": excluded_candidate_ids,
        "resource_requests": [],
        "notes": [
            "task_optimizer_continue_from_hardened_safe_candidate",
            str(continuation_policy.get("reason") or ""),
        ],
        "task_family": task_family,
        "language": language,
    }
    if latest_rebenchmark:
        agent_decision["latest_rebenchmark"] = latest_rebenchmark

    payload["terminal"] = False
    payload["pending_origin"] = "optimize"
    payload["pending_parent_candidate_id"] = continuation_candidate_id
    payload["latest_rollback_candidate_id"] = continuation_candidate_id
    payload["active_agent_decision"] = agent_decision
    payload["agent_decision"] = agent_decision
    payload["active_feedback_base"] = None
    payload["active_repair_policy"] = {}
    current_plan = payload.get("current_plan") if isinstance(payload.get("current_plan"), dict) else {}
    current_plan.update(
        {
            "task_name": task_name,
            "round_id": next_round_index,
            "strategy": strategy,
            "must_use_native_kernel": True,
            "stop": False,
            "notes": ["task_optimizer_reopened_terminal_state"],
        }
    )
    for key in ("variation_operator_id", "operator_params", "variation_operator", "operator_application"):
        current_plan.pop(key, None)
    payload["current_plan"] = current_plan
    _write_json(run_state_path, payload)
    return True


def optimize_task_session(
    *,
    task_name: str,
    model: str = "llm",
    language: str = "cuda",
    objective: str = "optimize_latency",
    tier: str = "smoke",
    max_iterations: int = 5,
    rounds_per_iteration: int = 3,
    artifacts_root: str | Path = "artifacts/runs",
    run_state_path: str | Path | None = None,
    benchmark_repeats: int = 10,
    benchmark_warmup_repeats: int = 3,
    benchmark_min_repeats: int = 5,
    benchmark_max_cv: float = 0.25,
    benchmark_max_spread_ratio: float = 2.0,
    benchmark_trim_fraction: float = 0.1,
    benchmark_min_pairwise_win_rate: float = 0.7,
    benchmark_min_pairwise_relative_speedup: float = 0.95,
    min_claim_speedup: float = 1.0,
    external_failure_limit: int = 2,
    memory_guidance: bool = True,
    run_task_fn: Callable[..., dict[str, Any]] = run_task,
    benchmark_fn: Callable[..., dict[str, Any]] = run_benchmark_protocol,
    record_optimization_result_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    session_id = _utc_stamp()
    run_state = Path(run_state_path) if run_state_path is not None else _default_run_state_path(
        task_name=task_name,
        language=language,
        artifacts_root=artifacts_root,
        session_id=session_id,
    )
    run_state.parent.mkdir(parents=True, exist_ok=True)

    events: list[dict[str, Any]] = []
    benchmarks: list[dict[str, Any]] = []
    persisted_rebenchmarks = _rebenchmark_history_entries(_load_json(run_state)) if run_state.exists() else []
    session_started_at = time.perf_counter()
    external_failure_count = 0
    provider_failure_count = 0
    best_correct_candidate_id = None
    session_status = "budget_exhausted"

    for iteration_index in range(max(1, int(max_iterations))):
        iteration_started_at = time.perf_counter()
        prepare_resume_seconds = 0.0
        resume = run_state.exists()
        if resume:
            prepare_started_at = time.perf_counter()
            prepare_next_optimization_state(
                run_state,
                objective=objective,
                language=language,
                memory_guidance=memory_guidance,
            )
            prepare_resume_seconds = _elapsed_seconds(prepare_started_at)
        state_before_run = _load_json(run_state)
        start_history_len = len(state_before_run.get("history") or []) if isinstance(state_before_run.get("history"), list) else 0
        try:
            start_round_index = int(state_before_run.get("next_round_index") or start_history_len or 0)
        except (TypeError, ValueError):
            start_round_index = start_history_len
        max_rounds = start_round_index + max(1, int(rounds_per_iteration))
        run_task_started_at = time.perf_counter()
        result = run_task_fn(
            task_name,
            model,
            max_rounds=max_rounds,
            tier=tier,
            language=language,
            evolution_mode="auto",
            objective=objective,
            run_state_path=str(run_state),
            resume=resume,
            memory_guidance=memory_guidance,
        )
        run_task_seconds = _elapsed_seconds(run_task_started_at)
        result = result if isinstance(result, dict) else {"final_status": "failed", "raw_result": result}
        state_payload = _load_json(run_state)
        combined = {**state_payload, **result}
        best_correct_candidate_id = _best_correct_candidate_id(combined)
        provider_failure_detected = _external_failure(result) or _external_failure(state_payload)
        if provider_failure_detected:
            provider_failure_count += 1
        event = {
            "iteration": iteration_index,
            "run_status": result.get("final_status"),
            "round_count": result.get("round_count") or state_payload.get("next_round_index"),
            "best_correct_candidate_id": best_correct_candidate_id,
            "provider_failure_detected": provider_failure_detected,
            "role_timing": _role_timing_from_history(state_payload, start_history_len=start_history_len),
        }
        event_timing = {
            "schema_version": "task_optimize_iteration_timing_v1",
            "prepare_resume_seconds": prepare_resume_seconds,
            "run_task_seconds": run_task_seconds,
            "benchmark_seconds": 0.0,
        }
        if provider_failure_detected:
            event["classification"] = "external_service_failure"
        events.append(event)

        if not best_correct_candidate_id:
            if provider_failure_detected:
                external_failure_count += 1
                if external_failure_count >= max(1, int(external_failure_limit)):
                    session_status = "external_service_blocked"
                    event_timing["iteration_seconds"] = _elapsed_seconds(iteration_started_at)
                    event["timing"] = event_timing
                    break
                event_timing["iteration_seconds"] = _elapsed_seconds(iteration_started_at)
                event["timing"] = event_timing
                continue
            session_status = "no_correct_candidate"
            event_timing["iteration_seconds"] = _elapsed_seconds(iteration_started_at)
            event["timing"] = event_timing
            break

        external_failure_count = 0
        parent_candidate_id = _candidate_parent_id(state_payload, best_correct_candidate_id)
        benchmark_candidate_ids = [best_correct_candidate_id]
        if parent_candidate_id and parent_candidate_id != best_correct_candidate_id:
            benchmark_candidate_ids = [parent_candidate_id, best_correct_candidate_id]
        candidates = build_candidate_specs_from_run_state(run_state, candidate_ids=benchmark_candidate_ids)
        benchmark_started_at = time.perf_counter()
        benchmark_result = benchmark_fn(
            task_name=task_name,
            candidates=candidates,
            language=language,
            tier=tier,
            repeats=benchmark_repeats,
            warmup_repeats=benchmark_warmup_repeats,
            output_dir=_benchmark_output_dir(
                run_state_path=run_state,
                iteration_index=iteration_index,
                candidate_id=best_correct_candidate_id,
            ),
            min_repeats=benchmark_min_repeats,
            max_cv=benchmark_max_cv,
            max_spread_ratio=benchmark_max_spread_ratio,
            trim_fraction=benchmark_trim_fraction,
            min_speedup=min_claim_speedup,
            paired_parent_candidate_id=parent_candidate_id,
            paired_candidate_id=best_correct_candidate_id if parent_candidate_id else None,
            min_relative_speedup=min_claim_speedup,
            min_pairwise_win_rate=benchmark_min_pairwise_win_rate,
            min_pairwise_relative_speedup=benchmark_min_pairwise_relative_speedup,
        )
        event_timing["benchmark_seconds"] = _elapsed_seconds(benchmark_started_at)
        candidate_benchmark = _candidate_benchmark_summary(benchmark_result, best_correct_candidate_id)
        paired_comparison = (
            benchmark_result.get("paired_comparison") if isinstance(benchmark_result.get("paired_comparison"), dict) else None
        )
        _persist_latest_rebenchmark(
            run_state,
            iteration_index=iteration_index,
            candidate_id=best_correct_candidate_id,
            summary=candidate_benchmark,
            summary_path=benchmark_result.get("summary_path"),
            paired_comparison=paired_comparison,
            previous_benchmarks=persisted_rebenchmarks + benchmarks,
        )
        state_payload = _load_json(run_state)
        _attach_paired_rebenchmark_reflection(
            state_payload,
            candidate_id=best_correct_candidate_id,
            summary=candidate_benchmark,
            paired_comparison=paired_comparison,
            record_optimization_result_fn=record_optimization_result_fn,
        )
        _write_json(run_state, state_payload)
        benchmarks.append(
            {
                "iteration": iteration_index,
                "candidate_id": best_correct_candidate_id,
                "summary": candidate_benchmark,
                "summary_path": benchmark_result.get("summary_path"),
                "paired_comparison": paired_comparison,
            }
        )
        event["benchmark_claim_readiness"] = candidate_benchmark.get("claim_readiness")
        event["benchmark_stable_measurement_ready"] = candidate_benchmark.get("stable_measurement_ready")
        event["benchmark_performance_claim_ready"] = candidate_benchmark.get("performance_claim_ready")
        event["benchmark_performance_claim_reasons"] = list(candidate_benchmark.get("performance_claim_reasons") or [])
        event["benchmark_speedup_mean"] = candidate_benchmark.get("speedup_mean")
        if paired_comparison:
            event["paired_parent_candidate_id"] = paired_comparison.get("parent_candidate_id")
            event["paired_candidate_id"] = paired_comparison.get("candidate_id")
            event["paired_relative_speedup_mean"] = paired_comparison.get("relative_speedup_mean")
            event["paired_stable_relative_measurement_ready"] = paired_comparison.get("stable_relative_measurement_ready")
            event["paired_stable_relative_improved"] = paired_comparison.get("stable_relative_improved")
            event["paired_relative_improvement_reasons"] = list(paired_comparison.get("relative_improvement_reasons") or [])
        event_timing["iteration_seconds"] = _elapsed_seconds(iteration_started_at)
        event["timing"] = event_timing
        if _claim_ready(candidate_benchmark, min_speedup=min_claim_speedup):
            session_status = "claim_ready"
            break
        if provider_failure_detected and provider_failure_count >= max(1, int(external_failure_limit)):
            session_status = "external_service_blocked"
            break

    summary = {
        "schema_version": TASK_OPTIMIZE_SESSION_SCHEMA_VERSION,
        "task_name": task_name,
        "model": model,
        "language": language,
        "tier": tier,
        "objective": objective,
        "session_status": session_status,
        "run_status": _run_status(session_status, len(events)),
        "best_correct_status": _best_correct_status(best_correct_candidate_id),
        "optimization_attempt_status": _optimization_attempt_status(
            session_status=session_status,
            best_correct_candidate_id=best_correct_candidate_id,
            event_count=len(events),
            provider_failure_count=provider_failure_count,
        ),
        "provider_failure_count": provider_failure_count,
        "performance_improvement_status": _performance_improvement_status(benchmarks),
        "baseline_performance_claim_status": _baseline_performance_claim_status(benchmarks),
        "relative_improvement_status": _relative_improvement_status(benchmarks),
        "iteration_count": len(events),
        "rounds_per_iteration": rounds_per_iteration,
        "max_iterations": max_iterations,
        "run_state_path": str(run_state),
        "best_correct_candidate_id": best_correct_candidate_id,
        "external_failure_count": external_failure_count,
        "memory_guidance": bool(memory_guidance),
        "events": events,
        "benchmarks": benchmarks,
        "timing": {
            "schema_version": "task_optimize_session_timing_v1",
            "total_seconds": _elapsed_seconds(session_started_at),
        },
    }
    summary_path = run_state.parent / "task_optimize_summary.json"
    summary["summary_path"] = str(summary_path)
    _write_json(summary_path, summary)
    return summary
