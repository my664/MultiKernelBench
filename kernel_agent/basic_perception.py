from __future__ import annotations

import os
from copy import deepcopy
from typing import Any


BASIC_PERCEPTION_SCHEMA_VERSION = "basic_perception_v1"
_LATENCY_KEYS = ("latency", "mean_latency", "latency_mean", "latency_mean_ms", "mean_latency_ms")


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _metric(source: dict[str, Any], *keys: str) -> Any:
    details = source.get("details") if isinstance(source.get("details"), dict) else {}
    for key in keys:
        if key in source:
            return source.get(key)
        if key in details:
            return details.get(key)
    return None


def _latency(source: dict[str, Any] | None) -> float | None:
    source = _as_dict(source)
    return _numeric(_metric(source, *_LATENCY_KEYS))


def _latency_from_summary(summary: dict[str, Any] | None) -> float | None:
    summary = _as_dict(summary)
    for key in _LATENCY_KEYS:
        value = _numeric(summary.get(key))
        if value is not None:
            return value
    return None


def _relation(candidate_latency: float | None, reference_latency: float | None) -> dict[str, Any]:
    if candidate_latency is None or reference_latency is None:
        return {
            "available": False,
            "latency_delta": None,
            "latency_ratio": None,
            "result": "unknown",
        }
    delta = round(candidate_latency - reference_latency, 12)
    ratio = candidate_latency / reference_latency if reference_latency else None
    if delta < 0:
        result = "faster"
    elif delta > 0:
        result = "slower"
    else:
        result = "same"
    return {
        "available": True,
        "latency_delta": delta,
        "latency_ratio": ratio,
        "result": result,
    }


def _hypothesis_result(correctness_passed: bool, relation: dict[str, Any]) -> str:
    if not correctness_passed:
        return "invalid_correctness"
    result = relation.get("result")
    if result == "faster":
        return "supported"
    if result == "slower":
        return "not_supported"
    return "inconclusive"


def _bottleneck_guess(*, correctness_passed: bool, latency: float | None, benchmark: dict[str, Any]) -> str:
    if not correctness_passed:
        return "not_applicable_until_correct"
    if latency is None:
        return "unknown_no_latency"
    if latency < 0.1:
        return "launch_or_measurement_overhead_sensitive"
    if _numeric(_metric(benchmark, "effective_bandwidth_gbps", "throughput")) is not None:
        return "memory_or_index_overhead_candidate"
    return "unknown_needs_agent_selected_probe"


def _next_hint(*, correctness_passed: bool, hypothesis_result: str) -> str:
    if not correctness_passed:
        return "repair_correctness_before_performance_reasoning"
    if hypothesis_result == "supported":
        return "consider_expanding_or_promoting_after_stable_rebenchmark"
    if hypothesis_result == "not_supported":
        return "avoid_repeating_same_direction_without_new_evidence"
    return "request_more_measurement_or_select_next_probe"


def build_basic_perception(
    *,
    task_name: str,
    task_family: str | None,
    language: str,
    candidate_id: str | None,
    parent_candidate_id: str | None,
    baseline_candidate_id: str | None,
    status: str | None,
    evaluation_payload: dict[str, Any] | None,
    parent_evaluation_summary: dict[str, Any] | None = None,
    baseline_metrics: dict[str, Any] | None = None,
    source: str = "harness",
) -> dict[str, Any]:
    payload = _as_dict(evaluation_payload)
    correctness = _as_dict(payload.get("correctness"))
    benchmark = _as_dict(payload.get("benchmark"))
    correctness_passed = correctness.get("passed") is True or status == "success"
    candidate_latency = _latency(benchmark) or _numeric(payload.get("latency"))
    parent_latency = _latency_from_summary(parent_evaluation_summary)
    baseline_latency = _latency_from_summary(baseline_metrics) or _numeric(_as_dict(baseline_metrics).get("latency"))
    if baseline_latency is None and baseline_candidate_id and baseline_candidate_id == parent_candidate_id:
        baseline_latency = parent_latency

    relative_to_parent = _relation(candidate_latency, parent_latency)
    relative_to_baseline = _relation(candidate_latency, baseline_latency)
    primary_relation = relative_to_baseline if relative_to_baseline.get("available") else relative_to_parent
    hypothesis_result = _hypothesis_result(correctness_passed, primary_relation)
    failure_summary = payload.get("failure_summary") if isinstance(payload.get("failure_summary"), dict) else None

    return {
        "schema_version": BASIC_PERCEPTION_SCHEMA_VERSION,
        "source": source,
        "task": {
            "task_name": task_name,
            "task_family": task_family,
            "language": language,
        },
        "candidate_id": candidate_id,
        "parent_candidate_id": parent_candidate_id,
        "baseline_candidate_id": baseline_candidate_id,
        "status": status or payload.get("status"),
        "correctness_passed": correctness_passed,
        "failure_summary": deepcopy(failure_summary),
        "metrics": {
            "candidate_latency": candidate_latency,
            "parent_latency": parent_latency,
            "baseline_latency": baseline_latency,
            "speedup": _numeric(_metric(benchmark, "speedup")),
            "effective_bandwidth_gbps": _numeric(_metric(benchmark, "effective_bandwidth_gbps")),
        },
        "relative_to_parent": relative_to_parent,
        "relative_to_baseline": relative_to_baseline,
        "bottleneck_guess": _bottleneck_guess(
            correctness_passed=correctness_passed,
            latency=candidate_latency,
            benchmark=benchmark,
        ),
        "hypothesis_result": hypothesis_result,
        "next_hint": _next_hint(correctness_passed=correctness_passed, hypothesis_result=hypothesis_result),
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hardware": deepcopy(payload.get("hardware") or benchmark.get("hardware") or {}),
        },
    }
