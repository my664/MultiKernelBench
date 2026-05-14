from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from kernel_agent.tools import evaluate_candidate


BENCHMARK_PROTOCOL_RUN_SCHEMA_VERSION = "benchmark_protocol_run_v1"
BENCHMARK_PROTOCOL_SUMMARY_SCHEMA_VERSION = "benchmark_protocol_summary_v1"
PAIRED_BENCHMARK_COMPARISON_SCHEMA_VERSION = "paired_benchmark_comparison_v1"
DEFAULT_REPEATS = 10
DEFAULT_MIN_REPEATS = 5
DEFAULT_MAX_CV = 0.25
DEFAULT_MAX_SPREAD_RATIO = 2.0
DEFAULT_MIN_SPEEDUP = 1.0
DEFAULT_WARMUP_REPEATS = 3
DEFAULT_TRIM_FRACTION = 0.1
DEFAULT_MIN_PAIRWISE_WIN_RATE = 0.7
DEFAULT_MIN_PAIRWISE_RELATIVE_SPEEDUP = 0.95


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _tool_result_to_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "to_dict"):
        payload = result.to_dict()
    elif isinstance(result, dict):
        payload = result
    else:
        payload = {"ok": False, "stage": "evaluate_candidate", "error": str(result)}
    return payload if isinstance(payload, dict) else {"ok": False, "raw_result": payload}


def _evaluation_payload(result: dict[str, Any]) -> dict[str, Any]:
    payload = result.get("payload")
    return payload if isinstance(payload, dict) else result


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if math.isnan(float(value)) or math.isinf(float(value)):
        return None
    return float(value)


def _bounded_trim_fraction(value: float) -> float:
    if not isinstance(value, (int, float)) or math.isnan(float(value)) or math.isinf(float(value)):
        return DEFAULT_TRIM_FRACTION
    return max(0.0, min(float(value), 0.49))


def _trim_numeric_values(values: list[float], trim_fraction: float) -> tuple[list[float], int]:
    trim_fraction = _bounded_trim_fraction(trim_fraction)
    if not values or trim_fraction <= 0:
        return list(values), 0
    trim_each_side = int(len(values) * trim_fraction)
    if trim_each_side <= 0 or len(values) - (2 * trim_each_side) <= 0:
        return list(values), 0
    ordered = sorted(values)
    return ordered[trim_each_side : len(ordered) - trim_each_side], trim_each_side


def _trial_from_result(trial_index: int, result: dict[str, Any]) -> dict[str, Any]:
    payload = _evaluation_payload(result)
    benchmark = payload.get("benchmark") if isinstance(payload.get("benchmark"), dict) else {}
    metrics = benchmark.get("metrics") if isinstance(benchmark.get("metrics"), dict) else {}
    correctness = payload.get("correctness") if isinstance(payload.get("correctness"), dict) else {}
    return {
        "trial": trial_index,
        "ok": result.get("ok"),
        "status": payload.get("status"),
        "compiled": payload.get("compiled"),
        "correctness_passed": correctness.get("passed"),
        "benchmark_executed": benchmark.get("executed"),
        "latency": metrics.get("latency") if metrics.get("latency") is not None else benchmark.get("latency"),
        "mean_latency": metrics.get("mean_latency"),
        "std_latency": metrics.get("std_latency"),
        "p50_latency": metrics.get("p50_latency"),
        "p90_latency": metrics.get("p90_latency"),
        "coefficient_of_variation": metrics.get("coefficient_of_variation"),
        "baseline_latency": metrics.get("baseline_latency")
        if metrics.get("baseline_latency") is not None
        else benchmark.get("baseline_latency"),
        "speedup": metrics.get("speedup") if metrics.get("speedup") is not None else benchmark.get("speedup"),
        "effective_bandwidth_gbps": metrics.get("effective_bandwidth_gbps"),
        "hardware": payload.get("hardware"),
        "artifact_dir": payload.get("artifact_dir"),
        "failure_summary": payload.get("failure_summary"),
        "error": result.get("error"),
    }


def summarize_benchmark_trials(
    candidate_id: str,
    trials: list[dict[str, Any]],
    *,
    min_repeats: int = DEFAULT_MIN_REPEATS,
    max_cv: float = DEFAULT_MAX_CV,
    max_spread_ratio: float = DEFAULT_MAX_SPREAD_RATIO,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    trim_fraction: float = DEFAULT_TRIM_FRACTION,
) -> dict[str, Any]:
    latencies = [_numeric(trial.get("latency")) for trial in trials]
    latencies = [value for value in latencies if value is not None]
    speedups = [_numeric(trial.get("speedup")) for trial in trials]
    speedups = [value for value in speedups if value is not None]
    analysis_latencies, trimmed_each_side_count = _trim_numeric_values(latencies, trim_fraction)
    analysis_speedups, _ = _trim_numeric_values(speedups, trim_fraction)
    hardware = next((trial.get("hardware") for trial in trials if trial.get("hardware")), None)
    all_correct = bool(trials) and all(trial.get("correctness_passed") is True for trial in trials)
    all_benchmarked = bool(trials) and all(trial.get("benchmark_executed") is True for trial in trials)

    latency_mean = statistics.mean(analysis_latencies) if analysis_latencies else None
    latency_median = statistics.median(analysis_latencies) if analysis_latencies else None
    latency_stdev = (
        statistics.pstdev(analysis_latencies) if len(analysis_latencies) > 1 else 0.0 if analysis_latencies else None
    )
    coefficient_of_variation = (
        latency_stdev / latency_mean if latency_mean not in (None, 0) and latency_stdev is not None else None
    )
    latency_min = min(analysis_latencies) if analysis_latencies else None
    latency_max = max(analysis_latencies) if analysis_latencies else None
    latency_spread_ratio = (
        latency_max / latency_min if latency_min not in (None, 0) and latency_max is not None else None
    )

    stability_reasons = []
    if len(trials) < min_repeats or len(analysis_latencies) < min_repeats:
        stability_reasons.append("insufficient_repeats")
    if not all_correct:
        stability_reasons.append("not_all_correct")
    if not all_benchmarked:
        stability_reasons.append("not_all_benchmarked")
    if trials and not analysis_latencies:
        stability_reasons.append("missing_latency")
    if coefficient_of_variation is not None and coefficient_of_variation > max_cv:
        stability_reasons.append("coefficient_of_variation")
    if latency_spread_ratio is not None and latency_spread_ratio > max_spread_ratio:
        stability_reasons.append("latency_spread_ratio")

    claim_readiness = "claim_ready" if not stability_reasons else "smoke_only"
    if not all_correct or not all_benchmarked:
        claim_readiness = "invalid"
    stable_measurement_ready = claim_readiness == "claim_ready"
    speedup_mean = statistics.mean(analysis_speedups) if analysis_speedups else None
    speedup_median = statistics.median(analysis_speedups) if analysis_speedups else None
    performance_claim_reasons = []
    if not stable_measurement_ready:
        performance_claim_reasons.append("stable_measurement_not_ready")
    if speedup_mean is None:
        performance_claim_reasons.append("missing_speedup")
    elif speedup_mean < float(min_speedup):
        performance_claim_reasons.append("speedup_below_threshold")
    performance_claim_ready = stable_measurement_ready and not performance_claim_reasons

    return {
        "schema_version": BENCHMARK_PROTOCOL_SUMMARY_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "trial_count": len(trials),
        "successful_latency_count": len(latencies),
        "analysis_latency_count": len(analysis_latencies),
        "trim_fraction": _bounded_trim_fraction(trim_fraction),
        "trimmed_each_side_count": trimmed_each_side_count,
        "all_correct": all_correct,
        "all_benchmarked": all_benchmarked,
        "hardware": hardware,
        "latency_mean": round(latency_mean, 6) if latency_mean is not None else None,
        "latency_median": round(latency_median, 6) if latency_median is not None else None,
        "latency_stdev": round(latency_stdev, 6) if latency_stdev is not None else None,
        "latency_min": round(latency_min, 6) if latency_min is not None else None,
        "latency_max": round(latency_max, 6) if latency_max is not None else None,
        "coefficient_of_variation": round(coefficient_of_variation, 6)
        if coefficient_of_variation is not None
        else None,
        "latency_spread_ratio": round(latency_spread_ratio, 6) if latency_spread_ratio is not None else None,
        "speedup_mean": round(speedup_mean, 6) if speedup_mean is not None else None,
        "speedup_median": round(speedup_median, 6) if speedup_median is not None else None,
        "claim_readiness": claim_readiness,
        "stable_measurement_ready": stable_measurement_ready,
        "performance_claim_ready": performance_claim_ready,
        "performance_claim_reasons": performance_claim_reasons,
        "min_speedup": float(min_speedup),
        "stability_reasons": stability_reasons,
        "trials": trials,
    }


def _paired_latency_ratios(parent: dict[str, Any], candidate: dict[str, Any]) -> list[float]:
    parent_trials = parent.get("trials") if isinstance(parent.get("trials"), list) else []
    candidate_trials = candidate.get("trials") if isinstance(candidate.get("trials"), list) else []
    ratios = []
    for parent_trial, candidate_trial in zip(parent_trials, candidate_trials):
        if not isinstance(parent_trial, dict) or not isinstance(candidate_trial, dict):
            continue
        parent_latency = _numeric(parent_trial.get("latency"))
        candidate_latency = _numeric(candidate_trial.get("latency"))
        if parent_latency is None or candidate_latency in (None, 0):
            continue
        ratios.append(parent_latency / candidate_latency)
    return ratios


def _build_comparison(candidate_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    comparable = [
        summary
        for summary in candidate_summaries.values()
        if _numeric(summary.get("latency_median")) is not None
    ]
    if len(comparable) < 2:
        return {}
    by_median = sorted(comparable, key=lambda item: item["latency_median"])
    by_mean = sorted(comparable, key=lambda item: item["latency_mean"] if item.get("latency_mean") is not None else float("inf"))
    best = by_median[0]
    runner_up = by_median[1]
    ratio = None
    if best.get("latency_median") not in (None, 0):
        ratio = runner_up.get("latency_median") / best.get("latency_median")
    return {
        "winner_by_median_latency": best.get("candidate_id"),
        "winner_by_mean_latency": by_mean[0].get("candidate_id"),
        "median_runner_up": runner_up.get("candidate_id"),
        "runner_up_over_winner_median_latency_ratio": round(ratio, 6) if ratio is not None else None,
        "all_claim_ready": all(summary.get("claim_readiness") == "claim_ready" for summary in comparable),
        "all_stable_measurement_ready": all(bool(summary.get("stable_measurement_ready")) for summary in comparable),
        "all_performance_claim_ready": all(bool(summary.get("performance_claim_ready")) for summary in comparable),
    }


def build_paired_benchmark_comparison(
    candidate_summaries: dict[str, dict[str, Any]],
    *,
    parent_candidate_id: str,
    candidate_id: str,
    min_relative_speedup: float = DEFAULT_MIN_SPEEDUP,
    min_pairwise_win_rate: float = DEFAULT_MIN_PAIRWISE_WIN_RATE,
    min_pairwise_relative_speedup: float = DEFAULT_MIN_PAIRWISE_RELATIVE_SPEEDUP,
) -> dict[str, Any]:
    parent = candidate_summaries.get(parent_candidate_id)
    candidate = candidate_summaries.get(candidate_id)
    reasons = []
    if not isinstance(parent, dict):
        reasons.append("missing_parent_summary")
        parent = {}
    if not isinstance(candidate, dict):
        reasons.append("missing_candidate_summary")
        candidate = {}

    parent_mean = _numeric(parent.get("latency_mean"))
    candidate_mean = _numeric(candidate.get("latency_mean"))
    parent_median = _numeric(parent.get("latency_median"))
    candidate_median = _numeric(candidate.get("latency_median"))
    relative_speedup_mean = parent_mean / candidate_mean if parent_mean is not None and candidate_mean not in (None, 0) else None
    relative_speedup_median = (
        parent_median / candidate_median if parent_median is not None and candidate_median not in (None, 0) else None
    )
    pairwise_ratios = _paired_latency_ratios(parent, candidate)
    pairwise_trial_count = len(pairwise_ratios)
    pairwise_win_rate = (
        sum(1 for ratio in pairwise_ratios if ratio >= float(min_relative_speedup)) / pairwise_trial_count
        if pairwise_trial_count
        else None
    )
    pairwise_relative_speedup_min = min(pairwise_ratios) if pairwise_ratios else None
    pairwise_relative_speedup_median = statistics.median(pairwise_ratios) if pairwise_ratios else None

    parent_stable = bool(parent.get("stable_measurement_ready"))
    candidate_stable = bool(candidate.get("stable_measurement_ready"))
    parent_valid = bool(parent.get("all_correct")) and bool(parent.get("all_benchmarked"))
    candidate_valid = bool(candidate.get("all_correct")) and bool(candidate.get("all_benchmarked"))
    if not parent_valid:
        reasons.append("parent_not_valid")
    if not candidate_valid:
        reasons.append("candidate_not_valid")
    if not parent_stable:
        reasons.append("parent_measurement_not_stable")
    if not candidate_stable:
        reasons.append("candidate_measurement_not_stable")
    if relative_speedup_mean is None:
        reasons.append("missing_relative_speedup")
    elif relative_speedup_mean < float(min_relative_speedup):
        reasons.append("relative_speedup_below_threshold")
    if pairwise_ratios:
        if pairwise_win_rate is not None and pairwise_win_rate < float(min_pairwise_win_rate):
            reasons.append("pairwise_win_rate_below_threshold")
        if (
            pairwise_relative_speedup_min is not None
            and pairwise_relative_speedup_min < float(min_pairwise_relative_speedup)
        ):
            reasons.append("pairwise_relative_speedup_lower_bound_below_threshold")

    stable_relative_measurement_ready = parent_valid and candidate_valid and parent_stable and candidate_stable
    stable_relative_improved = stable_relative_measurement_ready and not reasons
    return {
        "schema_version": PAIRED_BENCHMARK_COMPARISON_SCHEMA_VERSION,
        "parent_candidate_id": parent_candidate_id,
        "candidate_id": candidate_id,
        "parent_latency_mean": round(parent_mean, 6) if parent_mean is not None else None,
        "candidate_latency_mean": round(candidate_mean, 6) if candidate_mean is not None else None,
        "parent_latency_median": round(parent_median, 6) if parent_median is not None else None,
        "candidate_latency_median": round(candidate_median, 6) if candidate_median is not None else None,
        "relative_speedup_mean": round(relative_speedup_mean, 6) if relative_speedup_mean is not None else None,
        "relative_speedup_median": round(relative_speedup_median, 6) if relative_speedup_median is not None else None,
        "pairwise_trial_count": pairwise_trial_count,
        "pairwise_relative_speedup_min": round(pairwise_relative_speedup_min, 6)
        if pairwise_relative_speedup_min is not None
        else None,
        "pairwise_relative_speedup_median": round(pairwise_relative_speedup_median, 6)
        if pairwise_relative_speedup_median is not None
        else None,
        "pairwise_win_rate": round(pairwise_win_rate, 6) if pairwise_win_rate is not None else None,
        "min_pairwise_win_rate": float(min_pairwise_win_rate),
        "min_pairwise_relative_speedup": float(min_pairwise_relative_speedup),
        "stable_relative_measurement_ready": stable_relative_measurement_ready,
        "stable_relative_improved": stable_relative_improved,
        "min_relative_speedup": float(min_relative_speedup),
        "relative_improvement_reasons": reasons,
    }


def build_candidate_specs_from_run_state(
    run_state_path: str | Path,
    *,
    candidate_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    path = Path(run_state_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    requested = set(candidate_ids or [])
    candidates = []
    seen = set()
    for entry in payload.get("history") or []:
        if not isinstance(entry, dict):
            continue
        candidate_id = entry.get("candidate_id")
        if not candidate_id or candidate_id in seen:
            continue
        if requested and candidate_id not in requested:
            continue
        candidate_payload = ((entry.get("candidate") or {}).get("payload") or {})
        code = candidate_payload.get("code") or candidate_payload.get("response_content")
        if not code:
            continue
        candidates.append({"candidate_id": str(candidate_id), "code": str(code), "source": str(path)})
        seen.add(candidate_id)
    missing = requested - seen
    if missing:
        raise ValueError(f"run_state is missing candidate code for: {', '.join(sorted(missing))}")
    return candidates


def run_benchmark_protocol(
    *,
    task_name: str,
    candidates: list[dict[str, Any]],
    language: str = "cuda",
    tier: str = "smoke",
    repeats: int = DEFAULT_REPEATS,
    warmup_repeats: int = DEFAULT_WARMUP_REPEATS,
    output_dir: str | Path | None = None,
    min_repeats: int = DEFAULT_MIN_REPEATS,
    max_cv: float = DEFAULT_MAX_CV,
    max_spread_ratio: float = DEFAULT_MAX_SPREAD_RATIO,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    trim_fraction: float = DEFAULT_TRIM_FRACTION,
    paired_parent_candidate_id: str | None = None,
    paired_candidate_id: str | None = None,
    min_relative_speedup: float = DEFAULT_MIN_SPEEDUP,
    min_pairwise_win_rate: float = DEFAULT_MIN_PAIRWISE_WIN_RATE,
    min_pairwise_relative_speedup: float = DEFAULT_MIN_PAIRWISE_RELATIVE_SPEEDUP,
    evaluate_fn: Callable[..., Any] = evaluate_candidate,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("run_benchmark_protocol requires at least one candidate")
    repeat_count = max(1, int(repeats))
    root = Path(output_dir) if output_dir is not None else Path("artifacts") / "benchmark_protocol" / _utc_stamp()
    root.mkdir(parents=True, exist_ok=True)

    candidate_summaries: dict[str, dict[str, Any]] = {}
    for index, candidate in enumerate(candidates):
        candidate_id = str(candidate.get("candidate_id") or f"candidate-{index:03d}")
        code = str(candidate.get("code") or "")
        if not code.strip():
            raise ValueError(f"candidate {candidate_id} has empty code")
        (root / f"{candidate_id}.py").write_text(code, encoding="utf-8")
        warmup_count = max(0, int(warmup_repeats))
        for warmup_index in range(warmup_count):
            result = _tool_result_to_dict(evaluate_fn(task_name, code, tier=tier, language=language))
            (root / f"{candidate_id}_warmup_{warmup_index}.json").write_text(_json_dump(result), encoding="utf-8")
        trials = []
        for trial_index in range(repeat_count):
            result = _tool_result_to_dict(evaluate_fn(task_name, code, tier=tier, language=language))
            (root / f"{candidate_id}_trial_{trial_index}.json").write_text(_json_dump(result), encoding="utf-8")
            trials.append(_trial_from_result(trial_index, result))
        candidate_summaries[candidate_id] = summarize_benchmark_trials(
            candidate_id,
            trials,
            min_repeats=min_repeats,
            max_cv=max_cv,
            max_spread_ratio=max_spread_ratio,
            min_speedup=min_speedup,
            trim_fraction=trim_fraction,
        )

    summary = {
        "schema_version": BENCHMARK_PROTOCOL_RUN_SCHEMA_VERSION,
        "task_name": task_name,
        "language": language,
        "tier": tier,
        "protocol": {
            "repeats": repeat_count,
            "warmup_repeats": max(0, int(warmup_repeats)),
            "min_repeats": min_repeats,
            "max_cv": max_cv,
            "max_spread_ratio": max_spread_ratio,
            "min_speedup": min_speedup,
            "trim_fraction": _bounded_trim_fraction(trim_fraction),
            "min_pairwise_win_rate": float(min_pairwise_win_rate),
            "min_pairwise_relative_speedup": float(min_pairwise_relative_speedup),
            "stable_measurement_rule": "all_correct_and_benchmarked_and_stable",
            "performance_claim_rule": "stable_measurement_ready_and_speedup_at_or_above_threshold",
            "claim_rule": "all_correct_and_benchmarked_and_stable",
        },
        "candidates": candidate_summaries,
        "comparison": _build_comparison(candidate_summaries),
        "output_dir": str(root),
        "summary_path": str(root / "summary.json"),
    }
    if paired_parent_candidate_id and paired_candidate_id:
        summary["paired_comparison"] = build_paired_benchmark_comparison(
            candidate_summaries,
            parent_candidate_id=str(paired_parent_candidate_id),
            candidate_id=str(paired_candidate_id),
            min_relative_speedup=min_relative_speedup,
            min_pairwise_win_rate=min_pairwise_win_rate,
            min_pairwise_relative_speedup=min_pairwise_relative_speedup,
        )
    (root / "summary.json").write_text(_json_dump(summary), encoding="utf-8")
    return summary
