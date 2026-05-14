import importlib
import ast
import json
import math
import os
import re
import time
from datetime import datetime, timezone

import numpy as np

from backends.backend_registry import BACKEND_REGISTRY
from config import project_root_path
from dataset import dataset
from utils.task_manifest import (
    get_allowed_libs,
    get_benchmark_protocol,
    get_disallowed_patterns,
    get_performance_hints,
    get_task_definition,
    get_task_tolerance,
)
from utils.utils import get_ref_src_path


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _new_stage_state():
    return {
        "executed": False,
        "success": None,
        "failure_reason": None,
        "duration_ms": None,
    }


def _build_stage_trace():
    return {
        "evaluator_started_at": _utc_now_iso(),
        "evaluator_finished_at": None,
        "total_duration_ms": None,
        "stages": {
            "precheck": _new_stage_state(),
            "correctness": _new_stage_state(),
            "benchmark": _new_stage_state(),
        },
    }


def _start_stage(stage_trace, stage_name):
    stage_trace["stages"][stage_name]["executed"] = True
    stage_trace["stages"][stage_name]["_start_ns"] = time.perf_counter_ns()


def _finish_stage(stage_trace, stage_name, success, failure_reason=None):
    stage_state = stage_trace["stages"][stage_name]
    stage_state["success"] = success
    stage_state["failure_reason"] = failure_reason
    start_ns = stage_state.pop("_start_ns", None)
    if start_ns is not None:
        stage_state["duration_ms"] = round((time.perf_counter_ns() - start_ns) / 1_000_000, 3)


def _get_error_message(result):
    if result["precheck"]["error_message"]:
        return result["precheck"]["error_message"]
    if result.get("compile_info"):
        return result["compile_info"]
    if result["correctness"]["error_message"]:
        return result["correctness"]["error_message"]
    if result["benchmark"]["error_message"]:
        return result["benchmark"]["error_message"]
    if result.get("correctness_info"):
        return result["correctness_info"]
    return None


_FAILURE_TYPE_BY_STATUS = {
    "precheck_failed": "compile_error",
    "compile_failed": "compile_error",
    "correctness_failed": "correctness_error",
    "benchmark_failed": "environment_error",
    "runner_fault": "environment_error",
    "runner_timeout": "timeout",
    "runtime_internal_assert": "runtime_internal_assert",
}

_FAILURE_TYPE_LABELS = {
    "compile_error": "Compile error",
    "correctness_error": "Correctness error",
    "timeout": "Timeout",
    "oom": "OOM",
    "runtime_internal_assert": "Runtime internal assert",
    "environment_error": "Environment error",
}

_SAFE_ALLOWED_IMPORT_MODULES = {
    "abc",
    "collections",
    "dataclasses",
    "enum",
    "functools",
    "itertools",
    "math",
    "typing",
}
_IMPORT_LINE_PATTERN = re.compile(
    r"^\s*(?:from\s+(?P<from_mod>[A-Za-z_][\w.]*)\s+import|import\s+(?P<import_mods>.+))",
    re.MULTILINE,
)


def _extract_error_location(error_message):
    if not isinstance(error_message, str):
        return None

    patterns = [
        re.compile(r'(?P<path>[^\s:\n]+):(?P<line>\d+):(?P<column>\d+)(?::|\b)'),
        re.compile(r'File "(?P<path>[^"]+)", line (?P<line>\d+)'),
        re.compile(r'line (?P<line>\d+)'),
    ]

    for pattern in patterns:
        match = pattern.search(error_message)
        if match is None:
            continue
        location = {}
        for key in ("path", "line", "column"):
            value = match.groupdict().get(key)
            if value is None:
                continue
            location[key] = int(value) if key in {"line", "column"} else value
        return location or None

    return None


def _normalize_error_message(error_message):
    if not isinstance(error_message, str):
        return None

    lines = [line.strip() for line in error_message.splitlines() if line.strip()]
    if not lines:
        return None

    for line in reversed(lines):
        if "error:" in line:
            normalized = line.split("error:", 1)[1].strip()
            if normalized:
                return normalized
        match = re.match(r'^[A-Za-z_][\w.]*Error:\s*(.+)$', line)
        if match:
            return match.group(1).strip()

    return lines[-1]


def build_failure_summary(result):
    if not isinstance(result, dict):
        return None

    status = result.get("status")
    if status == "success":
        return None

    error_message = _get_error_message(result)
    if error_message is None and status is None:
        return None

    error_type = _FAILURE_TYPE_BY_STATUS.get(status, "environment_error")
    if _is_runtime_internal_assert_message(error_message):
        error_type = "runtime_internal_assert"
    elif _is_timeout_message(error_message):
        error_type = "timeout"
    elif _is_oom_message(error_message):
        error_type = "oom"
    elif _is_environment_error_message(error_message):
        error_type = "environment_error"

    return {
        "error_type": error_type,
        "stage_reached": result.get("stage_reached"),
        "status": status,
        "error_location": _extract_error_location(error_message),
        "error_message": _normalize_error_message(error_message),
        "raw_error_message": error_message,
    }


def _format_error_location(error_location):
    if not isinstance(error_location, dict):
        return None

    path = error_location.get("path")
    line = error_location.get("line")
    column = error_location.get("column")

    if path and line is not None and column is not None:
        return f"{path}:{line}:{column}"
    if path and line is not None:
        return f"{path}:{line}"
    if path:
        return path
    if line is not None and column is not None:
        return f"line {line}:{column}"
    if line is not None:
        return f"line {line}"
    return None


def format_failure_summary(failure_summary):
    if not isinstance(failure_summary, dict):
        return None

    label = _FAILURE_TYPE_LABELS.get(failure_summary.get("error_type"), "Environment error")
    location_text = _format_error_location(failure_summary.get("error_location"))
    message = failure_summary.get("error_message")

    prefix = label if location_text is None else f"{label} at {location_text}"
    if message:
        return f"{prefix}: {message}"
    return prefix


def persist_evaluation_artifacts(result):
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}_pid{os.getpid()}"
    artifact_dir = os.path.join(project_root_path, "artifacts", result["task_name"], run_id)
    os.makedirs(artifact_dir, exist_ok=True)

    result_path = os.path.join(artifact_dir, "result.json")
    stage_trace_path = os.path.join(artifact_dir, "stage_trace.json")
    error_path = os.path.join(artifact_dir, "error.txt")
    failure_summary_json_path = os.path.join(artifact_dir, "failure_summary.json")
    failure_summary_txt_path = os.path.join(artifact_dir, "failure_summary.txt")

    error_message = _get_error_message(result)
    failure_summary = build_failure_summary(result)
    failure_summary_text = format_failure_summary(failure_summary)

    result["failure_summary"] = failure_summary
    result["failure_summary_text"] = failure_summary_text
    result["artifact_dir"] = artifact_dir
    result["artifact_files"] = {
        "result_json": result_path,
        "stage_trace_json": stage_trace_path,
        "error_txt": error_path if error_message else None,
        "failure_summary_json": failure_summary_json_path if failure_summary else None,
        "failure_summary_txt": failure_summary_txt_path if failure_summary_text else None,
    }

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    if "stage_trace" in result:
        with open(stage_trace_path, "w") as f:
            json.dump(result["stage_trace"], f, indent=2)

    if failure_summary:
        with open(failure_summary_json_path, "w") as f:
            json.dump(failure_summary, f, indent=2)
    if failure_summary_text:
        with open(failure_summary_txt_path, "w") as f:
            f.write(failure_summary_text)
    if error_message:
        with open(error_path, "w") as f:
            f.write(error_message)

    return result


def _finalize_result(result, stage_trace):
    stage_trace["evaluator_finished_at"] = _utc_now_iso()
    start_dt = datetime.fromisoformat(stage_trace["evaluator_started_at"])
    end_dt = datetime.fromisoformat(stage_trace["evaluator_finished_at"])
    stage_trace["total_duration_ms"] = round((end_dt - start_dt).total_seconds() * 1000, 3)
    result["stage_trace"] = stage_trace
    return persist_evaluation_artifacts(result)


def extract_first_code(output_string: str, code_language_types: list[str]) -> str:
    trimmed = output_string.strip()
    code_match = re.search(r"```(.*?)```", trimmed, re.DOTALL)

    if code_match:
        code_block = code_match.group(1).strip()
        for code_type in code_language_types:
            if code_block.startswith(code_type):
                code_block = code_block[len(code_type):].strip()
        return code_block

    return None


def _load_backend(language):
    if language not in BACKEND_REGISTRY:
        try:
            importlib.import_module(f"backends.{language}_backend")
        except ImportError as e:
            raise ValueError(f"Unsupported language/platform: {language} (module not found)") from e

    backend = BACKEND_REGISTRY.get(language)
    if backend is None:
        raise ValueError(f"Unsupported language/platform: {language}")
    return backend


def _load_reference_source(task_name):
    ref_src_path = get_ref_src_path(task_name)
    if not os.path.exists(ref_src_path):
        raise FileNotFoundError(f"Reference source not found for task {task_name}: {ref_src_path}")

    with open(ref_src_path, "r") as f:
        ref_src = f.read()
    return ref_src_path, ref_src


def _is_timeout_message(error_message):
    if not isinstance(error_message, str):
        return False
    return "timeout" in error_message.lower()


def _is_runtime_internal_assert_message(error_message):
    if not isinstance(error_message, str):
        return False
    normalized = error_message.lower()
    return "internal assert failed" in normalized and "driver_api.cpp" in normalized


def _is_oom_message(error_message):
    if not isinstance(error_message, str):
        return False
    normalized = error_message.lower()
    return any(
        marker in normalized
        for marker in (
            "out of memory",
            "cuda out of memory",
            "tried to allocate",
            "oom",
        )
    )


def _is_environment_error_message(error_message):
    if not isinstance(error_message, str):
        return False
    normalized = error_message.lower()
    return any(
        marker in normalized
        for marker in (
            "cuda_home",
            "nvcc",
            "no such file or directory",
            "command not found",
            "no cuda gpus are available",
            "driver/library version mismatch",
            "failed to compile reference model",
            "filenotfounderror",
            "module not found",
        )
    )


def _extract_import_roots(candidate_source):
    import_roots = set()
    try:
        parsed = ast.parse(candidate_source)
    except SyntaxError:
        parsed = None

    if parsed is not None:
        for node in ast.walk(parsed):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    import_roots.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                import_roots.add(node.module.split(".", 1)[0])
        return import_roots

    for match in _IMPORT_LINE_PATTERN.finditer(candidate_source):
        from_mod = match.group("from_mod")
        import_mods = match.group("import_mods")
        if from_mod:
            import_roots.add(from_mod.split(".", 1)[0])
            continue
        if not import_mods:
            continue
        for module_expr in import_mods.split(","):
            module_name = module_expr.strip().split(" as ", 1)[0].strip()
            if not module_name:
                continue
            import_roots.add(module_name.split(".", 1)[0])
    return import_roots


def scan_candidate_for_allowed_libs(candidate_source, task_manifest):
    allowed_libs = set(get_allowed_libs(task_manifest))
    if not allowed_libs:
        return True, [], None

    import_roots = _extract_import_roots(candidate_source)
    disallowed_imports = sorted(
        module_name
        for module_name in import_roots
        if module_name not in allowed_libs and module_name not in _SAFE_ALLOWED_IMPORT_MODULES
    )
    if disallowed_imports:
        error_message = (
            "Candidate source imports modules outside allowed_libs: "
            + ", ".join(disallowed_imports)
        )
        return False, disallowed_imports, error_message

    return True, [], None


def _attempt_cuda_runtime_recovery(backend):
    try:
        import torch
    except ImportError:
        return

    try:
        backend.cleanup()
    except Exception:
        pass

    try:
        device = backend.get_device()
    except Exception:
        device = None

    try:
        if device is not None:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device=device)
        else:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _run_correctness_with_cuda_retry(backend, generated_code, task_name, ref_src, task_manifest, language):
    try:
        return backend.correctness_execution(ref_src, task_manifest=task_manifest)
    except Exception as exc:
        if language != "cuda" or not _is_runtime_internal_assert_message(str(exc)):
            raise

        _attempt_cuda_runtime_recovery(backend)
        backend.context = {}
        compiled, compile_info = backend.compile(generated_code, task_name)
        if not compiled:
            raise RuntimeError(compile_info or str(exc))
        return backend.correctness_execution(ref_src, task_manifest=task_manifest)


def _load_baseline_latency(task_name, language, hardware, latency_stat):
    if hardware is None:
        return None

    baseline_path = os.path.join(project_root_path, "baselines", f"{language}_{hardware}.json")
    if not os.path.exists(baseline_path):
        return None

    try:
        with open(baseline_path, "r") as f:
            baseline_data = json.load(f)
    except Exception:
        return None

    task_baseline_map = baseline_data.get("tasks") if isinstance(baseline_data, dict) else None
    if not isinstance(task_baseline_map, dict):
        task_baseline_map = baseline_data if isinstance(baseline_data, dict) else {}

    task_baseline = task_baseline_map.get(task_name)
    if not isinstance(task_baseline, dict):
        return None
    return task_baseline.get(latency_stat)


def _dtype_num_bytes(dtype_name):
    mapping = {
        "float32": 4,
        "float": 4,
        "float16": 2,
        "half": 2,
        "bfloat16": 2,
        "int32": 4,
        "int64": 8,
        "bool": 1,
    }
    return mapping.get(str(dtype_name or "float32").lower(), 4)


def _shape_numel(shape):
    if not isinstance(shape, list):
        return 0
    numel = 1
    for dim in shape:
        if not isinstance(dim, int):
            return 0
        numel *= dim
    return numel


def _estimate_bytes_moved(task_name, task_manifest):
    if task_manifest is None:
        return None

    input_shapes = task_manifest.get("input_shapes") or []
    if not input_shapes:
        return None

    dtype_bytes = _dtype_num_bytes(task_manifest.get("dtype"))
    input_bytes = sum(_shape_numel(shape) for shape in input_shapes) * dtype_bytes
    hints = get_performance_hints(task_manifest)
    io_pattern = hints.get("io_pattern")

    if io_pattern == "same_numel_transform":
        return int(input_bytes * 2)

    if io_pattern == "local_reduce_pack":
        first_shape = input_shapes[0] if input_shapes else []
        if len(first_shape) >= 3:
            output_numel = first_shape[0] * first_shape[2]
            output_bytes = output_numel * dtype_bytes
            return int(input_bytes + output_bytes)

    if len(input_shapes) == 1:
        first_bytes = _shape_numel(input_shapes[0]) * dtype_bytes
        return int(input_bytes + first_bytes)

    return int(input_bytes)


def _bytes_to_gbps(byte_count, latency_ms):
    if byte_count in (None, 0) or latency_ms in (None, 0):
        return None
    return float(f"{byte_count / (latency_ms * 1_000_000):.6g}")


def _bytes_to_megabytes(byte_count):
    if byte_count is None:
        return None
    return float(f"{byte_count / (1024 * 1024):.6g}")


def _build_result(task_context, language, hardware=None):
    tolerance = get_task_tolerance(task_context["manifest"])
    benchmark_protocol = get_benchmark_protocol(task_context["manifest"])

    result = {
        "task_name": task_context["task_name"],
        "category": task_context["category"],
        "task_definition_source": task_context["task_definition_source"],
        "status": "precheck_failed",
        "stage_reached": "precheck",
        "hardware": hardware,
        "language": language,
        "compiled": False,
        "compile_info": None,
        "correctness_info": None,
        "precheck": {
            "passed": False,
            "violations": [],
            "error_message": None,
        },
        "correctness": {
            "passed": False,
            "atol": tolerance["atol"],
            "rtol": tolerance["rtol"],
            "error_message": None,
        },
        "benchmark": {
            "executed": False,
            "warmup": benchmark_protocol["warmup"],
            "reps": benchmark_protocol["reps"],
            "timing_backend": benchmark_protocol["timing_backend"],
            "latency_stat": benchmark_protocol["latency_stat"],
            "latency": None,
            "baseline_latency": None,
            "speedup": None,
            "error_message": None,
        },
        "performance": None,
        "artifact_dir": None,
        "artifact_files": None,
    }
    return result


def scan_candidate_for_disallowed_patterns(candidate_source, task_manifest):
    violations = []
    for pattern in get_disallowed_patterns(task_manifest):
        if pattern in candidate_source:
            violations.append(pattern)

    if violations:
        error_message = f"Candidate source contains disallowed patterns: {', '.join(violations)}"
        return False, violations, error_message

    return True, [], None


def _summarize_benchmark(
    elapsed_times,
    benchmark_protocol,
    baseline_latency,
    *,
    task_name,
    task_manifest,
    timing_metadata=None,
):
    latency_stat = benchmark_protocol["latency_stat"]
    samples = [float(value) for value in elapsed_times]
    latency = float(f"{getattr(np, latency_stat)(elapsed_times):.3g}")
    p50_latency = float(f"{np.percentile(elapsed_times, 50):.3g}")
    p90_latency = float(f"{np.percentile(elapsed_times, 90):.3g}")
    mean_latency = float(f"{np.mean(elapsed_times):.3g}")
    std_latency = float(f"{np.std(elapsed_times):.3g}")
    cv = float(f"{(std_latency / mean_latency):.3g}") if mean_latency not in (None, 0) else None
    bytes_moved = _estimate_bytes_moved(task_name, task_manifest)
    effective_bandwidth_gbps = _bytes_to_gbps(bytes_moved, latency)
    baseline_effective_bandwidth_gbps = _bytes_to_gbps(bytes_moved, baseline_latency)
    bandwidth_gain = None
    if effective_bandwidth_gbps not in (None, 0) and baseline_effective_bandwidth_gbps not in (None, 0):
        bandwidth_gain = float(f"{effective_bandwidth_gbps / baseline_effective_bandwidth_gbps:.3g}")

    peak_memory_allocated_bytes = None
    peak_memory_reserved_bytes = None
    if isinstance(timing_metadata, dict):
        peak_memory_allocated_bytes = timing_metadata.get("peak_memory_allocated_bytes")
        peak_memory_reserved_bytes = timing_metadata.get("peak_memory_reserved_bytes")

    metrics = {
        "latency_stat": latency_stat,
        "latency": latency,
        "mean_latency": mean_latency,
        "std_latency": std_latency,
        "min_latency": float(f"{np.min(elapsed_times):.3g}"),
        "max_latency": float(f"{np.max(elapsed_times):.3g}"),
        "p50_latency": p50_latency,
        "p90_latency": p90_latency,
        "coefficient_of_variation": cv,
        "samples_ms": samples,
        "bytes_moved": bytes_moved,
        "effective_bandwidth_gbps": effective_bandwidth_gbps,
        "baseline_effective_bandwidth_gbps": baseline_effective_bandwidth_gbps,
        "bandwidth_gain_vs_reference": bandwidth_gain,
        "peak_memory_allocated_bytes": peak_memory_allocated_bytes,
        "peak_memory_reserved_bytes": peak_memory_reserved_bytes,
        "peak_memory_allocated_mb": _bytes_to_megabytes(peak_memory_allocated_bytes),
        "peak_memory_reserved_mb": _bytes_to_megabytes(peak_memory_reserved_bytes),
    }

    benchmark_summary = {
        "executed": True,
        "warmup": benchmark_protocol["warmup"],
        "reps": benchmark_protocol["reps"],
        "timing_backend": benchmark_protocol["timing_backend"],
        "latency_stat": latency_stat,
        "latency": latency,
        "baseline_latency": baseline_latency,
        "speedup": None,
        "error_message": None,
        "metrics": metrics,
    }

    if baseline_latency not in (None, 0):
        benchmark_summary["speedup"] = float(f"{baseline_latency / benchmark_summary['latency']:.3g}")
        metrics["speedup"] = benchmark_summary["speedup"]
    else:
        metrics["speedup"] = None

    performance = {
        "mean": mean_latency,
        "std": std_latency,
        "min": metrics["min_latency"],
        "max": metrics["max_latency"],
        "num_trials": len(elapsed_times),
        **metrics,
    }
    return benchmark_summary, performance


def _safe_ratio(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _is_numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_REPAIRABLE_FAILURE_STATUSES = {"compile_failed", "correctness_failed"}
_REPAIRABLE_FAILURE_TYPES = {"compile_error", "correctness_error"}


def _normalize_generation_round(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def summarize_candidate_generations(candidate_results):
    generation_summary = {}
    for candidate_result in candidate_results or []:
        generation_round = _normalize_generation_round(candidate_result.get("generation_round", 0))
        evaluation = candidate_result.get("evaluation") or {}
        status = evaluation.get("status")
        failure_summary = evaluation.get("failure_summary") or {}
        error_type = failure_summary.get("error_type")
        is_repairable_failure = status in _REPAIRABLE_FAILURE_STATUSES and (
            not error_type or error_type in _REPAIRABLE_FAILURE_TYPES
        )

        summary = generation_summary.setdefault(
            generation_round,
            {
                "candidate_count": 0,
                "success_count": 0,
                "repairable_failure_count": 0,
                "status_breakdown": {},
            },
        )
        summary["candidate_count"] += 1
        if status == "success":
            summary["success_count"] += 1
        if is_repairable_failure:
            summary["repairable_failure_count"] += 1
        if status is not None:
            summary["status_breakdown"][status] = summary["status_breakdown"].get(status, 0) + 1

    return generation_summary


def determine_task_repair_decision(candidate_results, max_repair_rounds):
    max_repair_rounds = _normalize_generation_round(max_repair_rounds)
    generation_summary = summarize_candidate_generations(candidate_results)

    if not generation_summary:
        return {
            "should_repair": False,
            "stop_reason": "no_candidates",
            "latest_generation_round": None,
            "next_generation_round": None,
            "generation_summary": generation_summary,
        }

    latest_generation_round = max(generation_summary.keys())
    latest_summary = generation_summary.get(latest_generation_round, {})

    if latest_summary.get("success_count", 0) > 0:
        return {
            "should_repair": False,
            "stop_reason": "success",
            "latest_generation_round": latest_generation_round,
            "next_generation_round": None,
            "generation_summary": generation_summary,
        }

    if latest_generation_round >= max_repair_rounds:
        return {
            "should_repair": False,
            "stop_reason": "max_rounds_exhausted",
            "latest_generation_round": latest_generation_round,
            "next_generation_round": None,
            "generation_summary": generation_summary,
        }

    if latest_summary.get("repairable_failure_count", 0) == 0:
        return {
            "should_repair": False,
            "stop_reason": "no_repairable_failures",
            "latest_generation_round": latest_generation_round,
            "next_generation_round": None,
            "generation_summary": generation_summary,
        }

    return {
        "should_repair": True,
        "stop_reason": None,
        "latest_generation_round": latest_generation_round,
        "next_generation_round": latest_generation_round + 1,
        "generation_summary": generation_summary,
    }


def _candidate_rank_key(candidate_result):
    evaluation = candidate_result.get("evaluation") or {}
    correctness = evaluation.get("correctness") or {}
    benchmark = evaluation.get("benchmark") or {}

    correctness_passed = correctness.get("passed") is True
    compiled = evaluation.get("compiled") is True
    speedup = benchmark.get("speedup")
    latency = benchmark.get("latency")
    has_benchmark_ranking = correctness_passed and _is_numeric(speedup)

    if has_benchmark_ranking:
        tier = 0
    elif correctness_passed:
        tier = 1
    elif compiled:
        tier = 2
    else:
        tier = 3

    if _is_numeric(speedup):
        speedup_key = -float(speedup)
    else:
        speedup_key = float("inf")

    if _is_numeric(latency):
        latency_key = float(latency)
    else:
        latency_key = float("inf")

    candidate_index = candidate_result.get("candidate_index")
    if not isinstance(candidate_index, int):
        candidate_index = 0

    # Lower tuple means better candidate.
    return (tier, speedup_key, latency_key, candidate_index)


def _compare_candidate_results(left_candidate, right_candidate):
    left_key = _candidate_rank_key(left_candidate)
    right_key = _candidate_rank_key(right_candidate)
    if left_key < right_key:
        return -1
    if left_key > right_key:
        return 1
    return 0


def _build_best_candidate_reason(best_candidate):
    if not isinstance(best_candidate, dict):
        return None

    evaluation = best_candidate.get("evaluation") or {}
    correctness = evaluation.get("correctness") or {}
    benchmark = evaluation.get("benchmark") or {}

    speedup = benchmark.get("speedup")
    latency = benchmark.get("latency")

    if correctness.get("passed") is True and _is_numeric(speedup):
        latency_text = "n/a"
        if _is_numeric(latency):
            latency_text = f"{float(latency):.6g}"
        return (
            "Selected by benchmark ranking among correctness-pass candidates "
            f"(speedup={float(speedup):.6g}, latency={latency_text})."
        )

    if correctness.get("passed") is True:
        return "Selected as correctness-pass candidate without benchmark ranking data."

    if evaluation.get("compiled") is True:
        return "Selected as best compiled candidate after correctness-pass candidates were exhausted."

    return "Selected by fallback candidate ordering because no compiled/correctness-pass candidate was available."


def aggregate_task_candidate_results(task_name, category, candidate_results, selection_strategy, top_k=None):
    compile_pass_count = 0
    correctness_pass_count = 0
    benchmark_success_count = 0
    ranked_candidates = sorted(candidate_results, key=_candidate_rank_key)

    for candidate_result in ranked_candidates:
        evaluation = candidate_result.get("evaluation") or {}
        correctness = evaluation.get("correctness") or {}
        benchmark = evaluation.get("benchmark") or {}

        if evaluation.get("compiled") is True:
            compile_pass_count += 1
        if correctness.get("passed") is True:
            correctness_pass_count += 1
        if benchmark.get("executed") is True:
            benchmark_success_count += 1

    requested_top_k = top_k if isinstance(top_k, int) else 1
    if requested_top_k <= 0:
        requested_top_k = 1
    retained_candidates = ranked_candidates[:requested_top_k]
    best_candidate = retained_candidates[0] if retained_candidates else None

    best_result = None if best_candidate is None else (best_candidate.get("evaluation") or {})
    aggregate_result = {
        "task_name": task_name,
        "category": category,
        "num_candidates": len(ranked_candidates),
        "best_candidate_id": None if best_candidate is None else best_candidate.get("candidate_id"),
        "best_candidate_reason": _build_best_candidate_reason(best_candidate),
        "top_k_count": len(retained_candidates),
        "top_k_candidate_ids": [candidate.get("candidate_id") for candidate in retained_candidates],
        "retained_candidates": retained_candidates,
        "selection_strategy": selection_strategy,
        "candidate_results": candidate_results,
        "summary": {
            "compile_pass_count": compile_pass_count,
            "correctness_pass_count": correctness_pass_count,
            "benchmark_success_count": benchmark_success_count,
        },
        "best_result": best_result,
    }

    if isinstance(best_result, dict):
        aggregate_result.update(
            {
                "task_definition_source": best_result.get("task_definition_source"),
                "status": best_result.get("status"),
                "stage_reached": best_result.get("stage_reached"),
                "hardware": best_result.get("hardware"),
                "language": best_result.get("language"),
                "compiled": best_result.get("compiled"),
                "compile_info": best_result.get("compile_info"),
                "correctness_info": best_result.get("correctness_info"),
                "precheck": best_result.get("precheck"),
                "correctness": best_result.get("correctness"),
                "benchmark": best_result.get("benchmark"),
                "performance": best_result.get("performance"),
                "artifact_dir": best_result.get("artifact_dir"),
                "artifact_files": best_result.get("artifact_files"),
                "failure_summary": best_result.get("failure_summary"),
                "failure_summary_text": best_result.get("failure_summary_text"),
            }
        )

    return aggregate_result


def _empty_speedup_summary():
    return {
        "count": 0,
        "geomean": None,
        "mean": None,
        "max": None,
        "min": None,
    }


def _finalize_speedup_summary(valid_speedups):
    if not valid_speedups:
        return _empty_speedup_summary()

    return {
        "count": len(valid_speedups),
        "geomean": float(f"{math.exp(sum(math.log(v) for v in valid_speedups) / len(valid_speedups)):.6g}"),
        "mean": float(f"{sum(valid_speedups) / len(valid_speedups):.6g}"),
        "max": float(f"{max(valid_speedups):.6g}"),
        "min": float(f"{min(valid_speedups):.6g}"),
    }


def _init_category_summary(status_keys):
    return {
        "total_tasks": 0,
        "success_count": 0,
        "success_rate": 0.0,
        "compiled_count": 0,
        "correctness_passed_count": 0,
        "benchmark_executed_count": 0,
        "manifest_count": 0,
        "legacy_count": 0,
        "manifest_coverage_ratio": 0.0,
        "baseline_latency_available_count": 0,
        "speedup_available_count": 0,
        "baseline_coverage_ratio": 0.0,
        "speedup_coverage_ratio": 0.0,
        "status_breakdown": {key: 0 for key in status_keys},
        "speedup": _empty_speedup_summary(),
        "manifest_tasks": [],
        "legacy_tasks": [],
    }


def summarize_suite_results(result_dict, environment_check=None, compile_cache=None):
    status_keys = [
        "success",
        "precheck_failed",
        "compile_failed",
        "correctness_failed",
        "runtime_internal_assert",
        "benchmark_failed",
        "runner_fault",
        "runner_timeout",
    ]
    stage_keys = ["precheck", "correctness", "benchmark", "done"]

    summary = {
        "total_tasks": 0,
        "success_count": 0,
        "success_rate": 0.0,
        "status_breakdown": {key: 0 for key in status_keys},
        "stage_reached_breakdown": {key: 0 for key in stage_keys},
        "compiled_count": 0,
        "correctness_passed_count": 0,
        "benchmark_executed_count": 0,
        "coverage": {
            "compiled_ratio": 0.0,
            "correctness_passed_ratio": 0.0,
            "benchmark_executed_ratio": 0.0,
            "speedup_available_ratio": 0.0,
        },
        "candidate_totals": {
            "total_candidates": 0,
            "compile_pass_count": 0,
            "correctness_pass_count": 0,
            "benchmark_success_count": 0,
            "compile_pass_rate": 0.0,
            "correctness_pass_rate": 0.0,
            "benchmark_success_rate": 0.0,
        },
        "top_k_distribution": {
            "avg_retained_candidates": 0.0,
            "k_to_task_count": {},
        },
        "speedup_quantiles": {
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
        },
        "performance_regression_count": 0,
        "performance_regression_rate": 0.0,
        "repair_attempt_count": 0,
        "repair_generated_candidate_count": 0,
        "repair_task_count": 0,
        "repair_success_count": 0,
        "repair_success_rate": 0.0,
        "compile_pass_rate": 0.0,
        "correctness_pass_rate": 0.0,
        "runtime_internal_assert_count": 0,
        "timeout_count": 0,
        "legacy_run_detected": False,
        "legacy_run_task_count": 0,
        "legacy_run_tasks": [],
        "candidate_pipeline_task_count": 0,
        "candidate_coverage_ratio": 0.0,
        "environment_check": environment_check,
        "compile_cache": compile_cache,
        "speedup": _empty_speedup_summary(),
        "baseline": {
            "baseline_latency_available_count": 0,
            "speedup_available_count": 0,
        },
        "readiness": {
            "manifest_coverage_ratio": 0.0,
            "baseline_coverage_ratio": 0.0,
            "speedup_coverage_ratio": 0.0,
        },
        "task_definition_source_breakdown": {
            "manifest": 0,
            "legacy_reference": 0,
        },
        "legacy_tasks": [],
        "manifest_tasks": [],
        "category_breakdown": {},
        "tasks": [],
    }

    valid_speedups = []
    success_with_speedup_count = 0
    category_speedups = {}
    top_k_total = 0

    for task_name in sorted(result_dict.keys()):
        task_result = result_dict.get(task_name) or {}
        status = task_result.get("status")
        stage_reached = task_result.get("stage_reached")
        correctness = task_result.get("correctness") or {}
        precheck = task_result.get("precheck") or {}
        benchmark = task_result.get("benchmark") or {}
        category = task_result.get("category") or "unknown"
        task_definition_source = task_result.get("task_definition_source") or "unknown"
        artifact_files = task_result.get("artifact_files")
        task_name_value = task_result.get("task_name", task_name)

        if category not in summary["category_breakdown"]:
            summary["category_breakdown"][category] = _init_category_summary(status_keys)
        category_summary = summary["category_breakdown"][category]

        summary["total_tasks"] += 1
        category_summary["total_tasks"] += 1

        if status in summary["status_breakdown"]:
            summary["status_breakdown"][status] += 1
        elif status is not None:
            summary["status_breakdown"][status] = summary["status_breakdown"].get(status, 0) + 1
        if status in category_summary["status_breakdown"]:
            category_summary["status_breakdown"][status] += 1
        elif status is not None:
            category_summary["status_breakdown"][status] = category_summary["status_breakdown"].get(status, 0) + 1

        if stage_reached in summary["stage_reached_breakdown"]:
            summary["stage_reached_breakdown"][stage_reached] += 1
        elif stage_reached is not None:
            summary["stage_reached_breakdown"][stage_reached] = (
                summary["stage_reached_breakdown"].get(stage_reached, 0) + 1
            )

        if status == "success":
            summary["success_count"] += 1
            category_summary["success_count"] += 1
        failure_summary = task_result.get("failure_summary") or {}
        if failure_summary.get("error_type") == "runtime_internal_assert":
            summary["runtime_internal_assert_count"] = summary.get("runtime_internal_assert_count", 0) + 1
        if failure_summary.get("error_type") == "timeout":
            summary["timeout_count"] = summary.get("timeout_count", 0) + 1
        if task_result.get("compiled") is True:
            summary["compiled_count"] += 1
            category_summary["compiled_count"] += 1
        if correctness.get("passed") is True:
            summary["correctness_passed_count"] += 1
            category_summary["correctness_passed_count"] += 1
        if benchmark.get("executed") is True:
            summary["benchmark_executed_count"] += 1
            category_summary["benchmark_executed_count"] += 1

        if benchmark.get("baseline_latency") is not None:
            summary["baseline"]["baseline_latency_available_count"] += 1
            category_summary["baseline_latency_available_count"] += 1

        candidate_summary = task_result.get("summary") or {}
        num_candidates = task_result.get("num_candidates")
        if not isinstance(num_candidates, int):
            num_candidates = len(task_result.get("candidate_results") or [])
        if num_candidates > 0:
            summary["candidate_totals"]["total_candidates"] += num_candidates
            summary["candidate_totals"]["compile_pass_count"] += candidate_summary.get("compile_pass_count", 0)
            summary["candidate_totals"]["correctness_pass_count"] += candidate_summary.get("correctness_pass_count", 0)
            summary["candidate_totals"]["benchmark_success_count"] += candidate_summary.get("benchmark_success_count", 0)

        repair_loop = task_result.get("repair_loop") or {}
        repair_attempt_count = repair_loop.get("repair_attempt_count")
        if isinstance(repair_attempt_count, int) and repair_attempt_count > 0:
            summary["repair_attempt_count"] += repair_attempt_count
            summary["repair_task_count"] += 1
            if repair_loop.get("stop_reason") == "success":
                summary["repair_success_count"] += 1

        repair_generated_candidate_count = repair_loop.get("repair_generated_candidate_count")
        if isinstance(repair_generated_candidate_count, int) and repair_generated_candidate_count > 0:
            summary["repair_generated_candidate_count"] += repair_generated_candidate_count

        if task_result.get("legacy_run_detected") is True:
            summary["legacy_run_task_count"] += 1
            summary["legacy_run_tasks"].append(task_name_value)
        if task_result.get("candidate_pipeline_enabled") is True:
            summary["candidate_pipeline_task_count"] += 1

        speedup = benchmark.get("speedup")
        if isinstance(speedup, (int, float)) and speedup > 0:
            summary["baseline"]["speedup_available_count"] += 1
            category_summary["speedup_available_count"] += 1
        if status == "success" and isinstance(speedup, (int, float)) and speedup > 0:
            numeric_speedup = float(speedup)
            valid_speedups.append(numeric_speedup)
            category_speedups.setdefault(category, []).append(numeric_speedup)
            success_with_speedup_count += 1
            if numeric_speedup < 1.0:
                summary["performance_regression_count"] += 1

        if task_definition_source in summary["task_definition_source_breakdown"]:
            summary["task_definition_source_breakdown"][task_definition_source] += 1
        else:
            summary["task_definition_source_breakdown"][task_definition_source] = (
                summary["task_definition_source_breakdown"].get(task_definition_source, 0) + 1
            )
        if task_definition_source == "manifest":
            summary["manifest_tasks"].append(task_name_value)
            category_summary["manifest_count"] += 1
            category_summary["manifest_tasks"].append(task_name_value)
        elif task_definition_source == "legacy_reference":
            summary["legacy_tasks"].append(task_name_value)
            category_summary["legacy_count"] += 1
            category_summary["legacy_tasks"].append(task_name_value)

        summary["tasks"].append(
            {
                "task_name": task_name_value,
                "category": category,
                "status": status,
                "stage_reached": stage_reached,
                "compiled": task_result.get("compiled"),
                "task_definition_source": task_definition_source,
                "language": task_result.get("language"),
                "hardware": task_result.get("hardware"),
                "precheck_passed": precheck.get("passed"),
                "correctness_passed": correctness.get("passed"),
                "benchmark_executed": benchmark.get("executed"),
                "latency_stat": benchmark.get("latency_stat"),
                "latency": benchmark.get("latency"),
                "baseline_latency": benchmark.get("baseline_latency"),
                "speedup": speedup,
                "performance": task_result.get("performance"),
                "num_candidates": task_result.get("num_candidates"),
                "best_candidate_id": task_result.get("best_candidate_id"),
                "best_candidate_reason": task_result.get("best_candidate_reason"),
                "top_k_count": task_result.get("top_k_count"),
                "top_k_candidate_ids": task_result.get("top_k_candidate_ids"),
                "candidate_summary": candidate_summary if isinstance(candidate_summary, dict) else None,
                "artifact_dir": task_result.get("artifact_dir"),
                "artifact_files": artifact_files if isinstance(artifact_files, dict) else None,
                "failure_summary": task_result.get("failure_summary"),
                "failure_summary_text": task_result.get("failure_summary_text"),
                "repair_loop": repair_loop if isinstance(repair_loop, dict) else None,
                "legacy_run_detected": bool(task_result.get("legacy_run_detected")),
                "candidate_pipeline_enabled": bool(task_result.get("candidate_pipeline_enabled")),
            }
        )
        top_k_count = task_result.get("top_k_count")
        if isinstance(top_k_count, int) and top_k_count > 0:
            top_k_total += top_k_count
            top_k_key = str(top_k_count)
            summary["top_k_distribution"]["k_to_task_count"][top_k_key] = (
                summary["top_k_distribution"]["k_to_task_count"].get(top_k_key, 0) + 1
            )

    summary["success_rate"] = _safe_ratio(summary["success_count"], summary["total_tasks"])
    summary["coverage"] = {
        "compiled_ratio": _safe_ratio(summary["compiled_count"], summary["total_tasks"]),
        "correctness_passed_ratio": _safe_ratio(summary["correctness_passed_count"], summary["total_tasks"]),
        "benchmark_executed_ratio": _safe_ratio(summary["benchmark_executed_count"], summary["total_tasks"]),
        "speedup_available_ratio": _safe_ratio(success_with_speedup_count, summary["total_tasks"]),
    }
    summary["candidate_totals"]["compile_pass_rate"] = _safe_ratio(
        summary["candidate_totals"]["compile_pass_count"],
        summary["candidate_totals"]["total_candidates"],
    )
    summary["candidate_totals"]["correctness_pass_rate"] = _safe_ratio(
        summary["candidate_totals"]["correctness_pass_count"],
        summary["candidate_totals"]["total_candidates"],
    )
    summary["candidate_totals"]["benchmark_success_rate"] = _safe_ratio(
        summary["candidate_totals"]["benchmark_success_count"],
        summary["candidate_totals"]["total_candidates"],
    )
    summary["compile_pass_rate"] = summary["candidate_totals"]["compile_pass_rate"]
    summary["correctness_pass_rate"] = summary["candidate_totals"]["correctness_pass_rate"]
    summary["readiness"] = {
        "manifest_coverage_ratio": _safe_ratio(
            summary["task_definition_source_breakdown"].get("manifest", 0),
            summary["total_tasks"],
        ),
        "baseline_coverage_ratio": _safe_ratio(
            summary["baseline"]["baseline_latency_available_count"],
            summary["total_tasks"],
        ),
        "speedup_coverage_ratio": _safe_ratio(
            summary["baseline"]["speedup_available_count"],
            summary["total_tasks"],
        ),
    }
    summary["top_k_distribution"]["avg_retained_candidates"] = _safe_ratio(top_k_total, summary["total_tasks"])
    summary["speedup"] = _finalize_speedup_summary(valid_speedups)
    if valid_speedups:
        summary["speedup_quantiles"] = {
            "p25": float(f"{np.percentile(valid_speedups, 25):.6g}"),
            "p50": float(f"{np.percentile(valid_speedups, 50):.6g}"),
            "p75": float(f"{np.percentile(valid_speedups, 75):.6g}"),
            "p90": float(f"{np.percentile(valid_speedups, 90):.6g}"),
        }
    summary["performance_regression_rate"] = _safe_ratio(
        summary["performance_regression_count"],
        len(valid_speedups),
    )
    summary["repair_success_rate"] = _safe_ratio(
        summary["repair_success_count"],
        summary["repair_task_count"],
    )
    summary["legacy_run_detected"] = bool(summary.get("legacy_run_task_count", 0))
    summary["legacy_run_tasks"] = sorted(summary.get("legacy_run_tasks", []))
    summary["candidate_coverage_ratio"] = _safe_ratio(
        summary.get("candidate_pipeline_task_count", 0),
        summary["total_tasks"],
    )
    summary["legacy_tasks"] = sorted(summary["legacy_tasks"])
    summary["manifest_tasks"] = sorted(summary["manifest_tasks"])

    for category, category_summary in summary["category_breakdown"].items():
        category_summary["success_rate"] = _safe_ratio(
            category_summary["success_count"],
            category_summary["total_tasks"],
        )
        category_summary["manifest_coverage_ratio"] = _safe_ratio(
            category_summary["manifest_count"],
            category_summary["total_tasks"],
        )
        category_summary["baseline_coverage_ratio"] = _safe_ratio(
            category_summary["baseline_latency_available_count"],
            category_summary["total_tasks"],
        )
        category_summary["speedup_coverage_ratio"] = _safe_ratio(
            category_summary["speedup_available_count"],
            category_summary["total_tasks"],
        )
        category_summary["speedup"] = _finalize_speedup_summary(category_speedups.get(category, []))
        category_summary["manifest_tasks"] = sorted(category_summary["manifest_tasks"])
        category_summary["legacy_tasks"] = sorted(category_summary["legacy_tasks"])

    return summary


def evaluate_single_task(response_txt: str, task_name: str, language: str):
    task_context = {
        "task_name": task_name,
        "category": dataset.get(task_name, {}).get("category"),
        "manifest": None,
        "task_definition_source": "legacy_reference",
    }
    result = _build_result(task_context, language)
    backend = None
    stage_trace = _build_stage_trace()

    _start_stage(stage_trace, "precheck")
    try:
        if task_name not in dataset:
            raise ValueError(f"Unknown task: {task_name}")

        task_context = get_task_definition(task_name)
        task_context["task_definition_source"] = (
            "manifest" if task_context["manifest"] is not None else "legacy_reference"
        )
        backend = _load_backend(language)
        hardware = backend.get_hardware_name()
        result = _build_result(task_context, language, hardware=hardware)

        generated_code = extract_first_code(response_txt, ["python", "cpp"])
        if generated_code is None:
            generated_code = response_txt
        if generated_code is None or generated_code.strip() == "":
            raise ValueError("Candidate response is empty")

        allowed_libs_passed, allowed_lib_violations, allowed_lib_error = scan_candidate_for_allowed_libs(
            generated_code,
            task_context["manifest"],
        )
        if not allowed_libs_passed:
            result["precheck"]["passed"] = False
            result["precheck"]["violations"] = allowed_lib_violations
            result["precheck"]["error_message"] = allowed_lib_error
            result["correctness"]["error_message"] = allowed_lib_error
            result["correctness_info"] = allowed_lib_error
            result["status"] = "precheck_failed"
            _finish_stage(stage_trace, "precheck", False, allowed_lib_error)
            return _finalize_result(result, stage_trace)

        precheck_passed, violations, precheck_error = scan_candidate_for_disallowed_patterns(
            generated_code,
            task_context["manifest"],
        )
        result["precheck"]["passed"] = precheck_passed
        result["precheck"]["violations"] = violations
        result["precheck"]["error_message"] = precheck_error
        if not precheck_passed:
            result["correctness"]["error_message"] = precheck_error
            result["correctness_info"] = precheck_error
            result["status"] = "precheck_failed"
            _finish_stage(stage_trace, "precheck", False, precheck_error)
            return _finalize_result(result, stage_trace)

        ref_src_path, ref_src = _load_reference_source(task_name)
        result["reference_path"] = ref_src_path
        result["status"] = "precheck_passed"
        result["precheck"]["passed"] = True
        _finish_stage(stage_trace, "precheck", True)
    except Exception as e:
        result["precheck"]["error_message"] = str(e)
        result["correctness"]["error_message"] = str(e)
        result["correctness_info"] = str(e)
        result["status"] = "precheck_failed"
        _finish_stage(stage_trace, "precheck", False, str(e))
        return _finalize_result(result, stage_trace)

    try:
        _start_stage(stage_trace, "correctness")
        backend.context = {}

        compiled, compile_info = backend.compile(generated_code, task_name)
        result["compiled"] = compiled
        result["compile_info"] = compile_info
        result["stage_reached"] = "correctness"
        if not compiled:
            result["status"] = "compile_failed"
            result["correctness"]["error_message"] = compile_info
            result["correctness_info"] = compile_info
            _finish_stage(stage_trace, "correctness", False, compile_info)
            return _finalize_result(result, stage_trace)

        correctness_passed, correctness_info = _run_correctness_with_cuda_retry(
            backend,
            generated_code,
            task_name,
            ref_src,
            task_context["manifest"],
            language,
        )
        result["correctness"]["passed"] = bool(correctness_passed)
        result["correctness"]["error_message"] = None if correctness_passed else correctness_info
        result["correctness_info"] = None if correctness_passed else correctness_info
        if not correctness_passed:
            result["status"] = "correctness_failed"
            _finish_stage(stage_trace, "correctness", False, correctness_info)
            return _finalize_result(result, stage_trace)

        result["status"] = "correctness_passed"
        _finish_stage(stage_trace, "correctness", True)
        result["stage_reached"] = "benchmark"
        benchmark_protocol = get_benchmark_protocol(task_context["manifest"])
        _start_stage(stage_trace, "benchmark")
        elapsed_times = backend.time_execution(task_manifest=task_context["manifest"])
        timing_metadata = getattr(backend, "last_timing_metadata", None)
        baseline_latency = _load_baseline_latency(
            task_name,
            language,
            result["hardware"],
            benchmark_protocol["latency_stat"],
        )
        benchmark_summary, performance = _summarize_benchmark(
            elapsed_times,
            benchmark_protocol,
            baseline_latency,
            task_name=task_name,
            task_manifest=task_context["manifest"],
            timing_metadata=timing_metadata,
        )
        result["benchmark"] = benchmark_summary
        result["performance"] = performance
        result["status"] = "success"
        result["stage_reached"] = "done"
        _finish_stage(stage_trace, "benchmark", True)
        return _finalize_result(result, stage_trace)
    except Exception as e:
        error_message = str(e)
        if _is_runtime_internal_assert_message(error_message):
            result["status"] = "runtime_internal_assert"
        elif _is_timeout_message(error_message):
            result["status"] = "runner_timeout"
        elif _is_oom_message(error_message):
            result["status"] = "benchmark_failed" if result["correctness"]["passed"] else "correctness_failed"
        elif _is_environment_error_message(error_message):
            result["status"] = "benchmark_failed" if result["correctness"]["passed"] else "runner_fault"
        if result["correctness"]["passed"]:
            if result["status"] not in {"runtime_internal_assert", "runner_timeout"}:
                result["status"] = "benchmark_failed"
            result["stage_reached"] = "benchmark"
            result["benchmark"]["error_message"] = error_message
            _finish_stage(stage_trace, "benchmark", False, error_message)
        else:
            if result["status"] not in {"runtime_internal_assert", "runner_timeout"}:
                result["status"] = "correctness_failed"
            result["stage_reached"] = "correctness"
            result["correctness"]["error_message"] = error_message
            result["correctness_info"] = error_message
            _finish_stage(stage_trace, "correctness", False, error_message)
        return _finalize_result(result, stage_trace)
    finally:
        if backend is not None:
            try:
                backend.cleanup()
            except Exception:
                pass
