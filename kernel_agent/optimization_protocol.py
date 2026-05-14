from __future__ import annotations

from copy import deepcopy
from typing import Any

OPTIMIZATION_PLAN_SCHEMA_VERSION = "optimization_plan_v1"
OPTIMIZATION_FEEDBACK_SCHEMA_VERSION = "optimization_feedback_v1"
PERFORMANCE_PROFILE_SCHEMA_VERSION = "performance_profile_v1"
OPTIMIZATION_POLICY_SCHEMA_VERSION = "optimization_policy_v1"
PERFORMANCE_METRIC_KEYS = (
    "latency",
    "baseline_latency",
    "speedup",
    "speedup_delta",
    "throughput",
    "effective_bandwidth_gbps",
    "baseline_effective_bandwidth_gbps",
    "bandwidth_gain_vs_reference",
    "memory_allocated",
    "memory_reserved",
    "variance",
    "std_latency",
    "p50_latency",
    "p90_latency",
)

OPTIMIZATION_PROTOCOL = {
    "schema_version": "optimization_protocol_v1",
    "objective": "performance",
    "primary_metric": "latency",
    "direction": "minimize",
    "baseline_policy": "best_correct_candidate",
    "failure_policy": "rollback_to_baseline_on_correctness_failure",
    "acceptance_criteria": {
        "must_pass_correctness": True,
        "must_improve_primary_metric": True,
    },
}


def _numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _rounded_delta(value: float, baseline: float) -> float:
    return round(value - baseline, 12)


def _relative_speedup(*, candidate_metric: float | None, baseline_metric: float | None, direction: str) -> float | None:
    if candidate_metric in (None, 0) or baseline_metric in (None, 0):
        return None
    if direction == "minimize":
        return baseline_metric / candidate_metric
    return candidate_metric / baseline_metric


def _baseline_improved_from_benchmark(metrics: dict[str, Any]) -> bool | None:
    speedup = _numeric(metrics.get("speedup"))
    if speedup is not None:
        return speedup > 1.0
    latency = _numeric(metrics.get("latency"))
    baseline_latency = _numeric(metrics.get("baseline_latency"))
    if latency not in (None, 0) and baseline_latency is not None:
        return latency < baseline_latency
    return None


def _summary_metric(summary: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _numeric(summary.get(key))
        if value is not None:
            return value
    return None


def _improvement_status(
    *,
    correctness_passed: bool,
    relative_improved: bool | None,
    baseline_improved: bool | None,
    measurement_missing: bool = False,
) -> str:
    if not correctness_passed:
        return "invalid"
    if measurement_missing:
        return "measurement_missing"
    if baseline_improved is True:
        return "baseline_improved"
    if relative_improved is True:
        return "relative_improved"
    return "correct_only"


def _metric_value(benchmark: dict[str, Any], key: str) -> Any:
    if key in benchmark:
        return benchmark.get(key)
    details = benchmark.get("details") if isinstance(benchmark.get("details"), dict) else {}
    return details.get(key)


def _metric_aliases(primary_metric: str | None) -> tuple[str, ...]:
    metric = str(primary_metric or "latency").strip()
    aliases = {
        "latency": ("latency", "mean_latency", "latency_mean", "latency_mean_ms", "mean_latency_ms", "time_ms"),
        "latency_mean": ("latency_mean", "mean_latency", "latency", "latency_mean_ms", "mean_latency_ms"),
        "latency_mean_ms": ("latency_mean_ms", "mean_latency_ms", "latency", "mean_latency", "latency_mean"),
        "mean_latency": ("mean_latency", "latency", "latency_mean", "latency_mean_ms", "mean_latency_ms"),
        "mean_latency_ms": ("mean_latency_ms", "latency_mean_ms", "latency", "mean_latency", "latency_mean"),
        "speedup": ("speedup", "speedup_mean", "mean_speedup"),
        "speedup_mean": ("speedup_mean", "mean_speedup", "speedup"),
    }
    return aliases.get(metric, (metric,))


def _primary_metric_value(source: dict[str, Any], primary_metric: str | None) -> float | None:
    for key in _metric_aliases(primary_metric):
        value = _numeric(_metric_value(source, key))
        if value is not None:
            return value
    return None


def _baseline_primary_metric_value(baseline_metrics: dict[str, Any], primary_metric: str | None) -> float | None:
    for key in _metric_aliases(primary_metric):
        value = _numeric(baseline_metrics.get(key))
        if value is not None:
            return value
    return None


def _checkpoint_metrics(population_summary: dict[str, Any], candidate_id: str | None) -> dict[str, float]:
    if not candidate_id:
        return {}
    for checkpoint in population_summary.get("correct_checkpoints") or []:
        if not isinstance(checkpoint, dict) or checkpoint.get("candidate_id") != candidate_id:
            continue
        metrics = {}
        for key in PERFORMANCE_METRIC_KEYS:
            value = _numeric(checkpoint.get(key))
            if value is not None:
                metrics[key] = value
        return metrics
    return {}


def _seed_fusion_plan(
    population_summary: dict[str, Any],
    *,
    baseline_candidate_id: str,
    seed_candidate_ids: list[str],
) -> dict[str, Any]:
    tile_fusion_state = (
        population_summary.get("tile_fusion_state")
        if isinstance(population_summary.get("tile_fusion_state"), dict)
        else {}
    )
    focus_candidate = (
        tile_fusion_state.get("focus_candidate")
        if isinstance(tile_fusion_state.get("focus_candidate"), dict)
        else {}
    )
    safe_baseline_candidate = (
        tile_fusion_state.get("safe_baseline_candidate")
        if isinstance(tile_fusion_state.get("safe_baseline_candidate"), dict)
        else {}
    )
    source_candidate = focus_candidate if focus_candidate else safe_baseline_candidate
    inherited_plan = (
        deepcopy(source_candidate.get("fusion_plan"))
        if isinstance(source_candidate.get("fusion_plan"), dict)
        else {}
    )
    if not inherited_plan:
        return {}
    inherited_plan.setdefault("source_candidate_id", source_candidate.get("candidate_id"))
    inherited_plan.setdefault("baseline_candidate_id", baseline_candidate_id)
    inherited_plan.setdefault("target_candidate_ids", list(seed_candidate_ids or [baseline_candidate_id]))
    if isinstance(source_candidate.get("tile_graph"), dict) and source_candidate.get("tile_graph"):
        inherited_plan.setdefault("tile_graph_source_candidate_id", source_candidate.get("candidate_id"))
    if isinstance(source_candidate.get("tile_community"), dict) and source_candidate.get("tile_community"):
        inherited_plan.setdefault("tile_community_source_candidate_id", source_candidate.get("candidate_id"))
    return inherited_plan


def build_optimization_plan(
    *,
    next_action: str | None,
    task_name: str,
    task_family: str | None = None,
    language: str,
    strategy: str | None,
    seed_candidate_ids: list[str] | None,
    population_summary: dict[str, Any] | None,
    rollback_candidate_id: str | None = None,
    mutation_intent: str | None = None,
    primary_metric: str = "latency",
    variation_operator_id: str | None = None,
    operator_params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if str(next_action or "").strip().lower() not in {"optimize", "rewrite"}:
        return None

    population_summary = population_summary if isinstance(population_summary, dict) else {}
    seed_candidate_ids = list(seed_candidate_ids or [])
    baseline_candidate_id = (
        rollback_candidate_id
        or population_summary.get("best_correct_candidate_id")
        or (seed_candidate_ids[0] if seed_candidate_ids else None)
    )
    if not baseline_candidate_id:
        return None

    direction = "minimize" if primary_metric == "latency" else "maximize"
    baseline_metrics = _checkpoint_metrics(population_summary, baseline_candidate_id)
    plan = {
        "schema_version": OPTIMIZATION_PLAN_SCHEMA_VERSION,
        "objective": "performance",
        "task_name": task_name,
        "language": language,
        "strategy": strategy,
        "primary_metric": primary_metric,
        "direction": direction,
        "baseline_policy": "best_correct_candidate",
        "baseline_candidate_id": baseline_candidate_id,
        "baseline_metrics": baseline_metrics,
        "seed_candidate_ids": seed_candidate_ids or [baseline_candidate_id],
        "mutation_intent": mutation_intent or "preserve semantics and improve primary performance metric",
        "risk_level": "medium",
        "rollback_candidate_id": rollback_candidate_id or baseline_candidate_id,
        "failure_policy": "rollback_to_baseline_on_correctness_failure",
        "acceptance_criteria": {
            "must_pass_correctness": True,
            "must_improve_primary_metric": True,
            "compare_against": baseline_candidate_id,
        },
    }
    fusion_plan = _seed_fusion_plan(
        population_summary,
        baseline_candidate_id=baseline_candidate_id,
        seed_candidate_ids=seed_candidate_ids or [baseline_candidate_id],
    )
    if fusion_plan:
        plan["fusion_plan"] = fusion_plan
    return plan


def normalize_optimization_plan(
    plan: dict[str, Any] | None,
    *,
    next_action: str | None,
    task_name: str,
    task_family: str | None = None,
    language: str,
    strategy: str | None,
    seed_candidate_ids: list[str] | None,
    population_summary: dict[str, Any] | None,
    rollback_candidate_id: str | None = None,
    variation_operator_id: str | None = None,
    operator_params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    fallback = build_optimization_plan(
        next_action=next_action,
        task_name=task_name,
        task_family=task_family,
        language=language,
        strategy=strategy,
        seed_candidate_ids=seed_candidate_ids,
        population_summary=population_summary,
        rollback_candidate_id=rollback_candidate_id,
        variation_operator_id=variation_operator_id,
        operator_params=operator_params,
    )
    if not isinstance(plan, dict):
        return fallback

    normalized = deepcopy(fallback or {})
    normalized.update(deepcopy(plan))
    normalized.setdefault("schema_version", OPTIMIZATION_PLAN_SCHEMA_VERSION)
    normalized.setdefault("objective", "performance")
    normalized.setdefault("primary_metric", "latency")
    normalized.setdefault("direction", "minimize")
    normalized.setdefault("baseline_policy", "best_correct_candidate")
    normalized.setdefault("failure_policy", "rollback_to_baseline_on_correctness_failure")
    if isinstance(normalized.get("acceptance_criteria"), str):
        import json

        normalized["acceptance_criteria"] = json.loads(normalized["acceptance_criteria"] or "{}")
    if not isinstance(normalized.get("acceptance_criteria"), dict):
        normalized["acceptance_criteria"] = {}
    normalized["acceptance_criteria"].setdefault("must_pass_correctness", True)
    normalized["acceptance_criteria"].setdefault("must_improve_primary_metric", True)
    baseline_candidate_id = normalized.get("baseline_candidate_id")
    checkpoint_metrics = _checkpoint_metrics(population_summary or {}, baseline_candidate_id)
    fallback_metrics = checkpoint_metrics or (
        fallback.get("baseline_metrics") if isinstance(fallback, dict) and isinstance(fallback.get("baseline_metrics"), dict) else {}
    )
    plan_metrics = normalized.get("baseline_metrics")
    if not isinstance(plan_metrics, dict) or not plan_metrics:
        normalized["baseline_metrics"] = deepcopy(fallback_metrics)
    elif fallback_metrics:
        merged_metrics = deepcopy(fallback_metrics)
        merged_metrics.update(deepcopy(plan_metrics))
        normalized["baseline_metrics"] = merged_metrics
    if baseline_candidate_id:
        normalized["acceptance_criteria"].setdefault("compare_against", baseline_candidate_id)
        normalized.setdefault("rollback_candidate_id", baseline_candidate_id)
    if not isinstance(normalized.get("fusion_plan"), dict):
        fallback_fusion_plan = (
            fallback.get("fusion_plan")
            if isinstance(fallback, dict) and isinstance(fallback.get("fusion_plan"), dict)
            else {}
        )
        normalized["fusion_plan"] = deepcopy(fallback_fusion_plan)
    return normalized


def _snapshot_payload(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(snapshot, dict) and isinstance(snapshot.get("payload"), dict):
        return snapshot["payload"]
    return {}


def _candidate_metrics_for_profile(
    *,
    candidate_id: str | None,
    metrics: dict[str, Any],
    latest_rebenchmark: dict[str, Any],
) -> dict[str, Any]:
    summary = latest_rebenchmark.get("summary") if isinstance(latest_rebenchmark.get("summary"), dict) else {}
    use_rebenchmark = bool(candidate_id and latest_rebenchmark.get("candidate_id") == candidate_id)
    latency = _summary_metric(summary, "latency_mean", "latency_median", "latency") if use_rebenchmark else None
    speedup = _summary_metric(summary, "speedup_mean", "speedup_median", "speedup") if use_rebenchmark else None
    bandwidth = (
        _summary_metric(
            summary,
            "effective_bandwidth_gbps_mean",
            "effective_bandwidth_gbps_median",
            "effective_bandwidth_gbps",
        )
        if use_rebenchmark
        else None
    )
    return {
        "candidate_id": candidate_id,
        "latency": latency if latency is not None else _numeric(metrics.get("latency")),
        "speedup": speedup if speedup is not None else _numeric(metrics.get("speedup")),
        "effective_bandwidth_gbps": bandwidth
        if bandwidth is not None
        else _numeric(metrics.get("effective_bandwidth_gbps")),
        "stable_measurement_ready": summary.get("stable_measurement_ready") if use_rebenchmark else None,
        "performance_claim_ready": summary.get("performance_claim_ready") if use_rebenchmark else None,
        "performance_claim_reasons": list(summary.get("performance_claim_reasons") or []) if use_rebenchmark else [],
    }


def _safe_baseline_metrics_for_profile(*, baseline_candidate_id: str | None, baseline_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": baseline_candidate_id,
        "latency": _numeric(baseline_metrics.get("latency")),
        "speedup": _numeric(baseline_metrics.get("speedup")),
        "effective_bandwidth_gbps": _numeric(baseline_metrics.get("effective_bandwidth_gbps")),
    }


def _paired_comparison_for_profile(
    *,
    optimization_plan: dict[str, Any],
    candidate_id: str | None,
    baseline_candidate_id: str | None,
) -> dict[str, Any] | None:
    latest_rebenchmark = optimization_plan.get("latest_rebenchmark")
    if not isinstance(latest_rebenchmark, dict):
        return None
    paired = latest_rebenchmark.get("paired_comparison")
    if not isinstance(paired, dict):
        return None
    if paired.get("candidate_id") not in (None, candidate_id):
        return None
    if paired.get("parent_candidate_id") not in (None, baseline_candidate_id):
        return None
    return {
        "parent_candidate_id": paired.get("parent_candidate_id"),
        "candidate_id": paired.get("candidate_id"),
        "relative_speedup_mean": _numeric(paired.get("relative_speedup_mean")),
        "pairwise_win_rate": _numeric(paired.get("pairwise_win_rate")),
        "stable_relative_measurement_ready": paired.get("stable_relative_measurement_ready"),
        "stable_relative_improved": paired.get("stable_relative_improved"),
        "relative_improvement_reasons": list(paired.get("relative_improvement_reasons") or []),
    }


def _promotion_readiness_for_profile(
    *,
    correctness_passed: bool,
    accepted: bool,
    rejection_reason: str | None,
    candidate_metrics: dict[str, Any],
    paired_comparison: dict[str, Any] | None,
) -> dict[str, Any]:
    blockers: list[str] = []
    if not correctness_passed:
        blockers.append("correctness_failed")
    if rejection_reason and rejection_reason not in blockers:
        blockers.append(rejection_reason)
    if candidate_metrics.get("performance_claim_ready") is False:
        blockers.append("reference_baseline_claim_not_ready")
    if paired_comparison:
        if paired_comparison.get("stable_relative_measurement_ready") is False:
            blockers.append("paired_measurement_unstable")
        if paired_comparison.get("stable_relative_improved") is False:
            blockers.append("paired_relative_not_improved")
    return {
        "ready": bool(accepted and not blockers),
        "blockers": blockers,
        "claim_reasons": list(candidate_metrics.get("performance_claim_reasons") or []),
    }


def _recommended_next_from_profile(promotion_readiness: dict[str, Any], accepted: bool) -> str:
    blockers = set(promotion_readiness.get("blockers") or [])
    if accepted and not blockers:
        return "promote_candidate"
    if "correctness_failed" in blockers:
        return "repair_from_safe_baseline"
    if blockers & {
        "performance_not_improved",
        "paired_relative_not_improved",
        "paired_measurement_unstable",
        "reference_baseline_claim_not_ready",
    }:
        return "continue_from_safe_baseline_or_switch_operator"
    if "missing_comparison_metric" in blockers:
        return "rebenchmark_or_hold_candidate"
    return "inspect_profile_before_next_operator"


def _shape_numel(shape: Any) -> int | None:
    if not isinstance(shape, (list, tuple)) or not shape:
        return None
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            return None
        total *= dim
    return total


def _workload_scale(total_input_elements: int | None) -> str:
    if total_input_elements is None:
        return "unknown"
    if total_input_elements <= 4096:
        return "tiny"
    if total_input_elements <= 65536:
        return "small"
    return "normal"


def _workload_signal_for_profile(
    *,
    optimization_plan: dict[str, Any],
    candidate_metrics: dict[str, Any],
    paired_comparison: dict[str, Any] | None,
) -> dict[str, Any]:
    workload_profile = (
        optimization_plan.get("workload_profile")
        if isinstance(optimization_plan.get("workload_profile"), dict)
        else {}
    )
    input_shape = workload_profile.get("input_shape")
    output_shape = workload_profile.get("output_shape")
    total_input_elements = workload_profile.get("total_input_elements")
    total_output_elements = workload_profile.get("total_output_elements")
    if not isinstance(total_input_elements, int) or isinstance(total_input_elements, bool):
        total_input_elements = _shape_numel(input_shape)
    if not isinstance(total_output_elements, int) or isinstance(total_output_elements, bool):
        total_output_elements = _shape_numel(output_shape)

    scale = _workload_scale(total_input_elements)
    reasons = []
    if isinstance(paired_comparison, dict):
        reasons = [str(reason) for reason in paired_comparison.get("relative_improvement_reasons") or []]
    measurement_unstable = bool(
        isinstance(paired_comparison, dict)
        and paired_comparison.get("stable_relative_measurement_ready") is not True
    )
    measurement_noise_dominated = measurement_unstable and any(
        reason in {
            "parent_measurement_not_stable",
            "candidate_measurement_not_stable",
            "pairwise_win_rate_below_threshold",
            "pairwise_relative_speedup_lower_bound_below_threshold",
        }
        for reason in reasons
    )
    latency = _numeric(candidate_metrics.get("latency"))
    launch_overhead_sensitive = scale == "tiny" or (latency is not None and latency < 0.1)
    benchmark_guidance = "default_benchmark_ok"
    if measurement_noise_dominated or launch_overhead_sensitive:
        benchmark_guidance = "use_scaled_workload_or_hardened_pair_rebenchmark_before_promotion"

    return {
        "schema_version": "workload_signal_profile_v1",
        "input_shape": deepcopy(input_shape) if isinstance(input_shape, list) else input_shape,
        "output_shape": deepcopy(output_shape) if isinstance(output_shape, list) else output_shape,
        "total_input_elements": total_input_elements,
        "total_output_elements": total_output_elements,
        "workload_scale": scale,
        "measurement_noise_dominated": measurement_noise_dominated,
        "launch_overhead_sensitive": launch_overhead_sensitive,
        "benchmark_guidance": benchmark_guidance,
        "operator_guidance": (
            "prefer_static_shape_or_launch_body_overhead_reduction"
            if launch_overhead_sensitive
            else "prefer_memory_or_parallelism_cost_model"
        ),
        "evidence": reasons,
    }


def _build_performance_profile(
    *,
    candidate_id: str | None,
    status: str | None,
    payload: dict[str, Any],
    benchmark: dict[str, Any],
    correctness_passed: bool,
    optimization_plan: dict[str, Any],
    candidate_metric: float | None,
    baseline_metric: float | None,
    improved: bool | None,
    relative_to_parent_speedup: float | None,
    baseline_improved: bool | None,
    improvement_status: str,
    accepted: bool,
    rejection_reason: str | None,
    candidate_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    baseline_metrics = optimization_plan.get("baseline_metrics") if isinstance(optimization_plan.get("baseline_metrics"), dict) else {}
    metrics = {key: _metric_value(benchmark, key) for key in PERFORMANCE_METRIC_KEYS}
    candidate_payload = _snapshot_payload(candidate_snapshot)
    baseline_candidate_id = optimization_plan.get("baseline_candidate_id")
    latest_rebenchmark = (
        optimization_plan.get("latest_rebenchmark")
        if isinstance(optimization_plan.get("latest_rebenchmark"), dict)
        else {}
    )

    baseline_latency = _numeric(metrics.get("baseline_latency")) or _numeric(baseline_metrics.get("latency"))
    baseline_speedup = _numeric(baseline_metrics.get("speedup"))
    baseline_bandwidth = _numeric(metrics.get("baseline_effective_bandwidth_gbps")) or _numeric(
        baseline_metrics.get("effective_bandwidth_gbps")
    )
    if baseline_latency is not None:
        metrics["baseline_latency"] = baseline_latency
    if baseline_speedup is not None:
        metrics["baseline_speedup"] = baseline_speedup
    if baseline_bandwidth is not None:
        metrics["baseline_effective_bandwidth_gbps"] = baseline_bandwidth

    latency = _numeric(metrics.get("latency"))
    speedup = _numeric(metrics.get("speedup"))
    if latency is not None and baseline_latency is not None:
        metrics["latency_delta_vs_baseline"] = _rounded_delta(latency, baseline_latency)
        metrics["latency_ratio_vs_baseline"] = latency / baseline_latency if baseline_latency else None
    else:
        metrics["latency_delta_vs_baseline"] = None
        metrics["latency_ratio_vs_baseline"] = None
    if metrics.get("speedup_delta") is None and speedup is not None and baseline_speedup is not None:
        metrics["speedup_delta"] = _rounded_delta(speedup, baseline_speedup)
    metrics["relative_to_parent_speedup"] = round(relative_to_parent_speedup, 6) if relative_to_parent_speedup is not None else None
    metrics["relative_to_best_correct_speedup"] = metrics["relative_to_parent_speedup"]
    metrics["relative_to_reference_baseline_speedup"] = speedup

    failure_summary = payload.get("failure_summary") if isinstance(payload.get("failure_summary"), dict) else None
    optimization_change_summary = {
        "mutation_intent": optimization_plan.get("mutation_intent"),
        "strategy": optimization_plan.get("strategy") or candidate_payload.get("strategy"),
        "generator_summary": candidate_payload.get("reasoning_content") or candidate_payload.get("summary"),
        "optimization_knobs": deepcopy(optimization_plan.get("optimization_knobs"))
        if isinstance(optimization_plan.get("optimization_knobs"), dict)
        else {},
        "primitive_ids": list(optimization_plan.get("primitive_ids") or []),
        "variation_operator_id": optimization_plan.get("variation_operator_id"),
        "operator_params": deepcopy(optimization_plan.get("operator_params"))
        if isinstance(optimization_plan.get("operator_params"), dict)
        else {},
        "operator_application": deepcopy(optimization_plan.get("operator_application"))
        if isinstance(optimization_plan.get("operator_application"), dict)
        else None,
    }
    candidate_metrics = _candidate_metrics_for_profile(
        candidate_id=candidate_id,
        metrics=metrics,
        latest_rebenchmark=latest_rebenchmark,
    )
    safe_baseline_metrics = _safe_baseline_metrics_for_profile(
        baseline_candidate_id=baseline_candidate_id,
        baseline_metrics=baseline_metrics,
    )
    paired_comparison = _paired_comparison_for_profile(
        optimization_plan=optimization_plan,
        candidate_id=candidate_id,
        baseline_candidate_id=baseline_candidate_id,
    )
    relative_speedup = (
        paired_comparison.get("relative_speedup_mean")
        if isinstance(paired_comparison, dict) and paired_comparison.get("relative_speedup_mean") is not None
        else (round(relative_to_parent_speedup, 6) if relative_to_parent_speedup is not None else None)
    )
    relative_to_safe_baseline = {
        "baseline_candidate_id": baseline_candidate_id,
        "candidate_id": candidate_id,
        "speedup": relative_speedup,
        "latency_delta": _rounded_delta(candidate_metrics["latency"], safe_baseline_metrics["latency"])
        if candidate_metrics.get("latency") is not None and safe_baseline_metrics.get("latency") is not None
        else None,
        "improved": improved,
        "stable_measurement_ready": paired_comparison.get("stable_relative_measurement_ready")
        if isinstance(paired_comparison, dict)
        else None,
        "stable_improved": paired_comparison.get("stable_relative_improved") if isinstance(paired_comparison, dict) else None,
        "pairwise_win_rate": paired_comparison.get("pairwise_win_rate") if isinstance(paired_comparison, dict) else None,
    }
    promotion_readiness = _promotion_readiness_for_profile(
        correctness_passed=correctness_passed,
        accepted=accepted,
        rejection_reason=rejection_reason,
        candidate_metrics=candidate_metrics,
        paired_comparison=paired_comparison,
    )
    workload_signal = _workload_signal_for_profile(
        optimization_plan=optimization_plan,
        candidate_metrics=candidate_metrics,
        paired_comparison=paired_comparison,
    )
    if (
        workload_signal.get("workload_scale") == "tiny"
        and workload_signal.get("measurement_noise_dominated")
        and "workload_too_tiny_for_stable_promotion" not in promotion_readiness["blockers"]
    ):
        promotion_readiness["blockers"].append("workload_too_tiny_for_stable_promotion")
        promotion_readiness["ready"] = False
    agent_summary = {
        "current_candidate_id": candidate_id,
        "safe_baseline_candidate_id": baseline_candidate_id,
        "current_candidate_latency": candidate_metrics.get("latency"),
        "safe_baseline_latency": safe_baseline_metrics.get("latency"),
        "relative_speedup": relative_to_safe_baseline.get("speedup"),
        "reference_speedup": candidate_metrics.get("speedup"),
        "effective_bandwidth_gbps": candidate_metrics.get("effective_bandwidth_gbps"),
        "promotion_ready": promotion_readiness.get("ready"),
        "promotion_blockers": list(promotion_readiness.get("blockers") or []),
        "recommended_next": _recommended_next_from_profile(promotion_readiness, accepted),
        "benchmark_guidance": workload_signal.get("benchmark_guidance"),
        "operator_guidance": workload_signal.get("operator_guidance"),
    }
    return {
        "schema_version": PERFORMANCE_PROFILE_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "baseline_candidate_id": baseline_candidate_id,
        "status": status or payload.get("status"),
        "correctness_passed": correctness_passed,
        "failure_summary": deepcopy(failure_summary) if failure_summary is not None else None,
        "metrics": metrics,
        "agent_summary": agent_summary,
        "candidate_metrics": candidate_metrics,
        "safe_baseline_metrics": safe_baseline_metrics,
        "relative_to_safe_baseline": relative_to_safe_baseline,
        "paired_comparison": paired_comparison,
        "workload_signal": workload_signal,
        "promotion_readiness": promotion_readiness,
        "optimization_change_summary": optimization_change_summary,
        "comparison": {
            "primary_metric": optimization_plan.get("primary_metric") or "latency",
            "direction": optimization_plan.get("direction") or "minimize",
            "candidate_metric": candidate_metric,
            "baseline_metric": baseline_metric,
            "improved": improved,
            "relative_improved": improved,
            "baseline_improved": baseline_improved,
            "relative_to_parent_speedup": round(relative_to_parent_speedup, 6)
            if relative_to_parent_speedup is not None
            else None,
            "improvement_status": improvement_status,
            "accepted": accepted,
            "rejection_reason": rejection_reason,
            "rollback_candidate_id": optimization_plan.get("rollback_candidate_id"),
        },
        "resource_profile": deepcopy(optimization_plan.get("resource_profile"))
        if isinstance(optimization_plan.get("resource_profile"), dict)
        else None,
        "bottleneck_profile": deepcopy(optimization_plan.get("bottleneck_profile"))
        if isinstance(optimization_plan.get("bottleneck_profile"), dict)
        else None,
        "hardware_scope": deepcopy(optimization_plan.get("hardware_scope"))
        if isinstance(optimization_plan.get("hardware_scope"), dict)
        else None,
    }


def _build_optimization_policy(
    *,
    optimization_plan: dict[str, Any],
    correctness_passed: bool,
    improved: bool | None,
    accepted: bool,
    rejection_reason: str | None,
) -> dict[str, Any]:
    baseline_candidate_id = optimization_plan.get("baseline_candidate_id")
    primary_metric = optimization_plan.get("primary_metric") or "latency"
    if accepted:
        candidate_action = "promote_candidate"
        population_action = "promote_candidate_archive_baseline_if_ranked_lower"
        reason = "performance_improved"
    elif rejection_reason == "missing_comparison_metric":
        candidate_action = "hold_candidate_for_rebenchmark"
        population_action = "hold_candidate_keep_baseline"
        reason = "missing_comparison_metric"
    else:
        candidate_action = "discard_candidate"
        population_action = "discard_candidate_keep_baseline"
        if not correctness_passed:
            reason = "correctness_failed"
        else:
            reason = rejection_reason or "performance_not_improved"

    return {
        "schema_version": OPTIMIZATION_POLICY_SCHEMA_VERSION,
        "target_metric": primary_metric,
        "direction": optimization_plan.get("direction") or "minimize",
        "safe_baseline_candidate_id": baseline_candidate_id,
        "required_correct_checkpoint_id": baseline_candidate_id,
        "candidate_action": candidate_action,
        "population_action": population_action,
        "reason": reason,
        "if_correct_but_slower": "discard_candidate_keep_baseline",
        "if_faster": "promote_candidate",
        "if_measurement_missing": "hold_candidate_for_rebenchmark",
        "acceptance_criteria": deepcopy(optimization_plan.get("acceptance_criteria"))
        if isinstance(optimization_plan.get("acceptance_criteria"), dict)
        else {},
    }


def build_optimization_feedback(
    *,
    candidate_id: str | None,
    status: str | None,
    candidate_snapshot: dict[str, Any] | None = None,
    evaluation_snapshot: dict[str, Any] | None,
    optimization_plan: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(optimization_plan, dict):
        return None

    payload = _snapshot_payload(evaluation_snapshot)
    correctness = payload.get("correctness") if isinstance(payload.get("correctness"), dict) else {}
    benchmark = payload.get("benchmark") if isinstance(payload.get("benchmark"), dict) else {}
    primary_metric = optimization_plan.get("primary_metric") or "latency"
    direction = optimization_plan.get("direction") or "minimize"
    baseline_metrics = optimization_plan.get("baseline_metrics") if isinstance(optimization_plan.get("baseline_metrics"), dict) else {}
    candidate_metric = _primary_metric_value(benchmark, primary_metric)
    baseline_metric = _baseline_primary_metric_value(baseline_metrics, primary_metric)
    correctness_passed = correctness.get("passed") is True or status == "success"

    improved = None
    if candidate_metric is not None and baseline_metric is not None:
        if direction == "minimize":
            improved = candidate_metric < baseline_metric
        else:
            improved = candidate_metric > baseline_metric
    measurement_missing = bool(correctness_passed and (candidate_metric is None or baseline_metric is None))
    relative_to_parent_speedup = _relative_speedup(
        candidate_metric=candidate_metric,
        baseline_metric=baseline_metric,
        direction=direction,
    )
    baseline_improved = _baseline_improved_from_benchmark(benchmark)
    improvement_status = _improvement_status(
        correctness_passed=correctness_passed,
        relative_improved=improved,
        baseline_improved=baseline_improved,
        measurement_missing=measurement_missing,
    )

    accepted = bool(correctness_passed and improved is True)
    rejection_reason = None
    if not correctness_passed:
        rejection_reason = "correctness_failed"
    elif measurement_missing:
        rejection_reason = "missing_comparison_metric"
    elif improved is False:
        rejection_reason = "performance_not_improved"

    performance_profile = _build_performance_profile(
        candidate_id=candidate_id,
        status=status,
        payload=payload,
        benchmark=benchmark,
        correctness_passed=correctness_passed,
        optimization_plan=optimization_plan,
        candidate_metric=candidate_metric,
        baseline_metric=baseline_metric,
        improved=improved,
        relative_to_parent_speedup=relative_to_parent_speedup,
        baseline_improved=baseline_improved,
        improvement_status=improvement_status,
        accepted=accepted,
        rejection_reason=rejection_reason,
        candidate_snapshot=candidate_snapshot,
    )
    optimization_policy = _build_optimization_policy(
        optimization_plan=optimization_plan,
        correctness_passed=correctness_passed,
        improved=improved,
        accepted=accepted,
        rejection_reason=rejection_reason,
    )

    return {
        "schema_version": OPTIMIZATION_FEEDBACK_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "baseline_candidate_id": optimization_plan.get("baseline_candidate_id"),
        "rollback_candidate_id": optimization_plan.get("rollback_candidate_id"),
        "primary_metric": primary_metric,
        "direction": direction,
        "correctness_passed": correctness_passed,
        "candidate_metric": candidate_metric,
        "baseline_metric": baseline_metric,
        "improved": improved,
        "relative_improved": improved,
        "baseline_improved": baseline_improved,
        "relative_to_parent_speedup": round(relative_to_parent_speedup, 6)
        if relative_to_parent_speedup is not None
        else None,
        "improvement_status": improvement_status,
        "accepted": accepted,
        "rejection_reason": rejection_reason,
        "performance_profile": performance_profile,
        "optimization_policy": optimization_policy,
    }
