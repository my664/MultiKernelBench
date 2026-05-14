import copy
import hashlib
import json
import os
import platform
import tempfile
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = "experience_store_v1"
DEFAULT_SUCCESS_STATUSES = {"success"}
DEFAULT_FAILURE_TYPE_BY_STATUS = {
    "precheck_failed": "compile_error",
    "compile_failed": "compile_error",
    "correctness_failed": "correctness_error",
    "benchmark_failed": "environment_error",
    "runner_fault": "environment_error",
    "runner_timeout": "timeout",
    "runtime_internal_assert": "runtime_internal_assert",
}


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _safe_json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _load_json_object_from_text(text, *, source="<memory>"):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if exc.msg != "Extra data":
            raise
        decoder = json.JSONDecoder()
        payload, end = decoder.raw_decode(text)
        trailing = text[end:]
        if trailing.strip():
            if not isinstance(payload, dict):
                raise
            payload = copy.deepcopy(payload)
            payload.setdefault("recovery_events", [])
            payload["recovery_events"].append(
                {
                    "kind": "ignored_trailing_json_garbage",
                    "source": str(source),
                    "char_offset": end,
                    "trailing_char_count": len(trailing),
                    "recovered_at": _utc_now_iso(),
                }
            )
        return payload


def _load_json_object_from_path(path):
    return _load_json_object_from_text(Path(path).read_text(encoding="utf-8"), source=str(path))


def _normalize_int(value, default=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def _normalize_optional_str(value):
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _normalize_optional_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_confidence(value):
    text = _normalize_optional_str(value)
    if text:
        lowered = text.lower()
        if lowered in {"low", "medium", "high"}:
            return lowered
    numeric = _normalize_optional_float(value)
    if numeric is None:
        return None
    if numeric >= 0.75:
        return "high"
    if numeric >= 0.4:
        return "medium"
    return "low"


def _copy_dict(value):
    return copy.deepcopy(value) if isinstance(value, dict) else {}


def _copy_list(value):
    return copy.deepcopy(value) if isinstance(value, list) else []


def _first_dict(*values):
    for value in values:
        if isinstance(value, dict):
            return copy.deepcopy(value)
    return {}


def _first_list(*values):
    for value in values:
        if isinstance(value, list):
            return copy.deepcopy(value)
    return []


def _extract_performance_metadata(evaluation_result):
    if not isinstance(evaluation_result, dict):
        return None

    benchmark = evaluation_result.get("benchmark") or {}
    performance = evaluation_result.get("performance") or {}
    metrics = benchmark.get("metrics") if isinstance(benchmark, dict) else None
    if not isinstance(metrics, dict):
        metrics = performance if isinstance(performance, dict) else {}

    summary = {
        "latency": benchmark.get("latency"),
        "baseline_latency": benchmark.get("baseline_latency"),
        "speedup": benchmark.get("speedup"),
        "latency_stat": benchmark.get("latency_stat"),
        "mean_latency": metrics.get("mean_latency"),
        "std_latency": metrics.get("std_latency"),
        "p50_latency": metrics.get("p50_latency"),
        "p90_latency": metrics.get("p90_latency"),
        "coefficient_of_variation": metrics.get("coefficient_of_variation"),
        "effective_bandwidth_gbps": metrics.get("effective_bandwidth_gbps"),
        "baseline_effective_bandwidth_gbps": metrics.get("baseline_effective_bandwidth_gbps"),
        "bandwidth_gain_vs_reference": metrics.get("bandwidth_gain_vs_reference"),
        "peak_memory_allocated_mb": metrics.get("peak_memory_allocated_mb"),
        "peak_memory_reserved_mb": metrics.get("peak_memory_reserved_mb"),
    }
    if not any(value is not None for value in summary.values()):
        return None
    return summary


def _extract_performance_record_fields(evaluation_payload=None):
    payload = evaluation_payload if isinstance(evaluation_payload, dict) else {}
    benchmark = payload.get("benchmark") if isinstance(payload.get("benchmark"), dict) else {}
    performance = payload.get("performance") if isinstance(payload.get("performance"), dict) else {}
    metrics = benchmark.get("metrics") if isinstance(benchmark.get("metrics"), dict) else performance
    metrics = metrics if isinstance(metrics, dict) else {}
    manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else {}
    latency = benchmark.get("latency")
    baseline_latency = benchmark.get("baseline_latency")
    speedup = benchmark.get("speedup")
    return {
        "benchmark_executed": benchmark.get("executed") if isinstance(benchmark.get("executed"), bool) else None,
        "latency": latency,
        "baseline_latency": baseline_latency,
        "speedup": speedup,
        "speedup_delta": (speedup - 1.0) if isinstance(speedup, (int, float)) and not isinstance(speedup, bool) else None,
        "throughput": metrics.get("throughput"),
        "effective_bandwidth_gbps": metrics.get("effective_bandwidth_gbps"),
        "memory_allocated": metrics.get("peak_memory_allocated_mb") or metrics.get("memory_allocated"),
        "memory_reserved": metrics.get("peak_memory_reserved_mb") or metrics.get("memory_reserved"),
        "variance": metrics.get("variance") or metrics.get("latency_variance"),
        "std_latency": metrics.get("std_latency"),
        "p50_latency": metrics.get("p50_latency"),
        "p90_latency": metrics.get("p90_latency"),
        "coefficient_of_variation": metrics.get("coefficient_of_variation"),
        "input_shape": copy.deepcopy(manifest.get("input_shapes") or payload.get("input_shapes")),
        "dtype": manifest.get("dtype") or payload.get("dtype"),
        "benchmark_protocol": copy.deepcopy(manifest.get("benchmark_protocol") or payload.get("benchmark_protocol")),
        "latency_stat": benchmark.get("latency_stat"),
    }


def _fingerprint_id(fingerprint):
    serialized = json.dumps(fingerprint, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()


def _code_hash(code):
    if code is None:
        return None
    return hashlib.sha1(str(code).encode("utf-8")).hexdigest()


def build_environment_fingerprint(extra=None):
    try:
        platform_name = platform.platform()
    except Exception:
        platform_name = None

    try:
        processor_name = platform.processor() or None
    except Exception:
        processor_name = None

    fingerprint = {
        "captured_at": _utc_now_iso(),
        "python_version": sys.version.split()[0],
        "platform": platform_name,
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": processor_name,
        "cwd": os.getcwd(),
        "env": {
            "CUDA_HOME": os.environ.get("CUDA_HOME"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
        },
    }

    try:
        import torch

        torch_version = getattr(torch, "__version__", None)
        cuda_version = getattr(torch.version, "cuda", None)
        cudnn_version = None
        if hasattr(torch.backends, "cudnn"):
            try:
                cudnn_version = torch.backends.cudnn.version()
            except Exception:
                cudnn_version = None

        fingerprint["torch"] = {
            "version": torch_version,
            "cuda_version": cuda_version,
            "cudnn_version": cudnn_version,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
    except Exception:
        fingerprint["torch"] = None

    if extra:
        fingerprint["extra"] = _safe_json_copy(extra)

    return fingerprint


def _infer_task_family(task_name=None, category=None, task_family=None):
    resolved = _normalize_optional_str(task_family)
    if resolved:
        return resolved

    resolved = _normalize_optional_str(category)
    if resolved:
        return resolved

    task_name = _normalize_optional_str(task_name)
    if not task_name:
        return "unknown"

    prefix = task_name.split("_", 1)[0]
    return prefix or "unknown"


def _infer_error_type(status=None, failure_summary=None):
    if isinstance(failure_summary, dict):
        error_type = _normalize_optional_str(failure_summary.get("error_type"))
        if error_type:
            return error_type

    status = _normalize_optional_str(status)
    if status and status in DEFAULT_FAILURE_TYPE_BY_STATUS:
        return DEFAULT_FAILURE_TYPE_BY_STATUS[status]
    return None


def _build_base_record(
    *,
    kind,
    task_name,
    task_family=None,
    category=None,
    candidate_id=None,
    generation_round=None,
    status=None,
    stage_reached=None,
    error_type=None,
    error_message=None,
    failure_summary=None,
    lesson=None,
    note=None,
    environment_fingerprint_id=None,
    environment_fingerprint=None,
    metadata=None,
    source=None,
):
    record = {
        "record_id": None,
        "kind": kind,
        "task_name": _normalize_optional_str(task_name),
        "task_family": _infer_task_family(task_name, category, task_family),
        "category": _normalize_optional_str(category),
        "candidate_id": _normalize_optional_str(candidate_id),
        "generation_round": _normalize_int(generation_round, default=0),
        "status": _normalize_optional_str(status),
        "stage_reached": _normalize_optional_str(stage_reached),
        "error_type": _normalize_optional_str(error_type),
        "error_message": _normalize_optional_str(error_message),
        "failure_summary": copy.deepcopy(failure_summary) if isinstance(failure_summary, dict) else None,
        "lesson": _normalize_optional_str(lesson),
        "note": _normalize_optional_str(note),
        "environment_fingerprint_id": _normalize_optional_str(environment_fingerprint_id),
        "environment_fingerprint": copy.deepcopy(environment_fingerprint) if isinstance(environment_fingerprint, dict) else None,
        "metadata": copy.deepcopy(metadata) if isinstance(metadata, dict) else {},
        "source": _normalize_optional_str(source) or "manual",
        "created_at": _utc_now_iso(),
    }

    if record["error_type"] is None:
        record["error_type"] = _infer_error_type(status=record["status"], failure_summary=record["failure_summary"])

    if record["kind"] == "success":
        record["status"] = record["status"] or "success"
        record["error_type"] = None
        record["error_message"] = None
        record["failure_summary"] = None

    if record["kind"] == "lesson":
        record["status"] = record["status"] or "prompt_lesson"
        record["error_type"] = None
        record["error_message"] = None
        record["failure_summary"] = None

    if record["kind"] == "optimization_lesson":
        record["status"] = record["status"] or "optimization_lesson"
        record["error_type"] = None
        record["error_message"] = None
        record["failure_summary"] = None

    return record


def _extract_attempt_facts(evaluation_payload=None):
    payload = evaluation_payload if isinstance(evaluation_payload, dict) else {}
    correctness = payload.get("correctness") if isinstance(payload.get("correctness"), dict) else {}
    benchmark = payload.get("benchmark") if isinstance(payload.get("benchmark"), dict) else {}
    failure_summary = payload.get("failure_summary") if isinstance(payload.get("failure_summary"), dict) else None
    compiled = payload.get("compiled")
    status = _normalize_optional_str(payload.get("status"))
    if isinstance(compiled, bool):
        compile_passed = compiled
    elif status in {"compile_failed", "precheck_failed"}:
        compile_passed = False
    elif status:
        compile_passed = True
    else:
        compile_passed = None
    return {
        "status": status,
        "correctness_passed": correctness.get("passed") if isinstance(correctness.get("passed"), bool) else None,
        "compile_passed": compile_passed,
        "benchmark_executed": benchmark.get("executed") if isinstance(benchmark.get("executed"), bool) else None,
        "failure_summary": copy.deepcopy(failure_summary),
    }


def _extract_failure_analysis_fields(critic_feedback=None):
    feedback = critic_feedback if isinstance(critic_feedback, dict) else {}
    return {
        "error_type": _normalize_optional_str(feedback.get("error_type")),
        "error_message": _normalize_optional_str(feedback.get("error_message")),
        "failure_stage": _normalize_optional_str(feedback.get("failure_stage")),
        "root_cause_hypotheses": _copy_list(feedback.get("root_cause_hypotheses")),
        "broken_invariant": _normalize_optional_str(feedback.get("broken_invariant")),
        "violated_contract": _normalize_optional_str(feedback.get("violated_contract")),
        "likely_fix_direction": _normalize_optional_str(feedback.get("likely_fix_direction")),
    }


def _extract_optimization_metadata(
    optimization_plan=None,
    optimization_feedback=None,
    *,
    optimization_knobs=None,
    resource_profile=None,
    bottleneck_profile=None,
    hardware_scope=None,
    fusion_stage=None,
    primitive_ids=None,
):
    metadata = {}
    if isinstance(optimization_plan, dict):
        metadata["optimization_plan"] = copy.deepcopy(optimization_plan)
    if isinstance(optimization_feedback, dict):
        metadata["optimization_feedback"] = copy.deepcopy(optimization_feedback)
    if isinstance(optimization_knobs, dict):
        metadata["optimization_knobs"] = copy.deepcopy(optimization_knobs)
    if isinstance(resource_profile, dict):
        metadata["resource_profile"] = copy.deepcopy(resource_profile)
    if isinstance(bottleneck_profile, dict):
        metadata["bottleneck_profile"] = copy.deepcopy(bottleneck_profile)
    if isinstance(hardware_scope, dict):
        metadata["hardware_scope"] = copy.deepcopy(hardware_scope)
    if fusion_stage:
        metadata["fusion_stage"] = fusion_stage
    if isinstance(primitive_ids, list):
        metadata["primitive_ids"] = copy.deepcopy(primitive_ids)
    return metadata


def _matches_record(record, task_family=None, error_type=None, kind=None):
    if task_family is not None and record.get("task_family") != task_family:
        return False
    if error_type is not None and record.get("error_type") != error_type:
        return False
    if kind is not None and record.get("kind") != kind:
        return False
    return True


def _summarize_records(records):
    summary = {
        "record_count": len(records),
        "success_count": 0,
        "failure_count": 0,
        "lesson_count": 0,
        "raw_attempt_count": 0,
        "performance_count": 0,
        "failure_analysis_count": 0,
        "optimization_count": 0,
        "optimization_lesson_count": 0,
        "task_family_breakdown": {},
        "error_type_breakdown": {},
        "status_breakdown": {},
        "kind_breakdown": {},
        "latest_created_at": None,
        "recent_records": [],
    }

    family_summary = defaultdict(
        lambda: {
            "total": 0,
            "success": 0,
            "failure": 0,
            "lesson": 0,
            "raw_attempt": 0,
            "performance": 0,
            "failure_analysis": 0,
            "optimization": 0,
            "optimization_lesson": 0,
            "error_type_breakdown": Counter(),
        }
    )
    error_type_breakdown = Counter()
    status_breakdown = Counter()
    kind_breakdown = Counter()

    latest_created_at = None
    for record in records:
        family = record.get("task_family") or "unknown"
        kind = record.get("kind") or "unknown"
        status = record.get("status") or "unknown"
        error_type = record.get("error_type")

        family_entry = family_summary[family]
        family_entry["total"] += 1
        family_entry["kind"] = family_entry.get("kind", Counter())
        if kind == "success":
            family_entry["success"] += 1
        elif kind == "lesson":
            family_entry["lesson"] += 1
        elif kind == "raw_attempt":
            family_entry["raw_attempt"] += 1
        elif kind == "performance":
            family_entry["performance"] += 1
        elif kind == "failure_analysis":
            family_entry["failure_analysis"] += 1
        elif kind == "optimization":
            family_entry["optimization"] += 1
        elif kind == "optimization_lesson":
            family_entry["optimization_lesson"] += 1
        else:
            family_entry["failure"] += 1
            if error_type:
                family_entry["error_type_breakdown"][error_type] += 1

        kind_breakdown[kind] += 1
        status_breakdown[status] += 1
        if kind == "success":
            summary["success_count"] += 1
        elif kind == "lesson":
            summary["lesson_count"] += 1
        elif kind == "raw_attempt":
            summary["raw_attempt_count"] += 1
        elif kind == "performance":
            summary["performance_count"] += 1
        elif kind == "failure_analysis":
            summary["failure_analysis_count"] += 1
        elif kind == "optimization":
            summary["optimization_count"] += 1
        elif kind == "optimization_lesson":
            summary["optimization_lesson_count"] += 1
        else:
            summary["failure_count"] += 1
            if error_type:
                error_type_breakdown[error_type] += 1

        created_at = record.get("created_at")
        if isinstance(created_at, str):
            if latest_created_at is None or created_at > latest_created_at:
                latest_created_at = created_at

    summary["task_family_breakdown"] = {
        family: {
            "total": data["total"],
            "success": data["success"],
            "failure": data["failure"],
            "lesson": data["lesson"],
            "raw_attempt": data["raw_attempt"],
            "performance": data["performance"],
            "failure_analysis": data["failure_analysis"],
            "optimization": data["optimization"],
            "optimization_lesson": data["optimization_lesson"],
            "error_type_breakdown": dict(sorted(data["error_type_breakdown"].items())),
        }
        for family, data in sorted(family_summary.items())
    }
    summary["error_type_breakdown"] = dict(sorted(error_type_breakdown.items()))
    summary["status_breakdown"] = dict(sorted(status_breakdown.items()))
    summary["kind_breakdown"] = dict(sorted(kind_breakdown.items()))
    summary["latest_created_at"] = latest_created_at
    summary["recent_records"] = records[-5:]
    return summary


class ExperienceStore:
    def __init__(self, path=None, *, payload=None):
        self.path = Path(path) if path is not None else None
        self._state = {
            "schema_version": SCHEMA_VERSION,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
            "environment_fingerprints": [],
            "records": [],
        }
        self._fingerprint_index = {}
        self._record_counter = 0

        if payload is not None:
            self._load_payload(payload)
        elif self.path is not None and self.path.exists():
            self._load_payload(_load_json_object_from_path(self.path))

    @classmethod
    def load(cls, path):
        return cls(path=path)

    def _load_payload(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dict")

        self._state["schema_version"] = payload.get("schema_version", SCHEMA_VERSION)
        self._state["created_at"] = payload.get("created_at", self._state["created_at"])
        self._state["updated_at"] = payload.get("updated_at", self._state["updated_at"])
        self._state["environment_fingerprints"] = []
        self._state["records"] = []
        self._fingerprint_index = {}
        self._record_counter = 0

        for fingerprint in payload.get("environment_fingerprints", []) or []:
            if not isinstance(fingerprint, dict):
                continue
            fingerprint = copy.deepcopy(fingerprint)
            fingerprint_id = fingerprint.get("fingerprint_id")
            if not fingerprint_id:
                fingerprint_id = _fingerprint_id(fingerprint.get("fingerprint") or fingerprint)
                fingerprint["fingerprint_id"] = fingerprint_id
            self._fingerprint_index[fingerprint_id] = fingerprint
            self._state["environment_fingerprints"].append(fingerprint)

        for record in payload.get("records", []) or []:
            if not isinstance(record, dict):
                continue
            normalized = copy.deepcopy(record)
            normalized["generation_round"] = _normalize_int(normalized.get("generation_round"), default=0)
            normalized["task_family"] = _infer_task_family(
                normalized.get("task_name"),
                normalized.get("category"),
                normalized.get("task_family"),
            )
            normalized["error_type"] = _normalize_optional_str(normalized.get("error_type"))
            normalized["candidate_id"] = _normalize_optional_str(normalized.get("candidate_id"))
            normalized["status"] = _normalize_optional_str(normalized.get("status"))
            normalized["stage_reached"] = _normalize_optional_str(normalized.get("stage_reached"))
            normalized["lesson"] = _normalize_optional_str(normalized.get("lesson"))
            normalized["note"] = _normalize_optional_str(normalized.get("note"))
            normalized["record_id"] = _normalize_optional_str(normalized.get("record_id")) or self._make_record_id()
            normalized["created_at"] = normalized.get("created_at") or _utc_now_iso()
            self._state["records"].append(normalized)
            self._record_counter += 1

    def _make_record_id(self):
        self._record_counter += 1
        return f"exp-{self._record_counter:06d}"

    def _attach_environment(self, environment=None, extra=None):
        fingerprint = environment if isinstance(environment, dict) else build_environment_fingerprint(extra=extra)
        fingerprint = copy.deepcopy(fingerprint)
        fingerprint_id = fingerprint.get("fingerprint_id") or _fingerprint_id(fingerprint)
        fingerprint["fingerprint_id"] = fingerprint_id

        if fingerprint_id not in self._fingerprint_index:
            self._fingerprint_index[fingerprint_id] = fingerprint
            self._state["environment_fingerprints"].append(fingerprint)
        return fingerprint_id, fingerprint

    def add_environment_fingerprint(self, environment=None, *, extra=None):
        fingerprint_id, fingerprint = self._attach_environment(environment=environment, extra=extra)
        self._state["updated_at"] = _utc_now_iso()
        return {"fingerprint_id": fingerprint_id, "fingerprint": fingerprint}

    def record_success_case(
        self,
        task_name,
        *,
        task_family=None,
        category=None,
        candidate_id=None,
        parent_candidate_id=None,
        baseline_candidate_id=None,
        generation_round=None,
        stage_reached=None,
        fusion_stage=None,
        mutation_intent=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        record = _build_base_record(
            kind="success",
            task_name=task_name,
            task_family=task_family,
            category=category,
            candidate_id=candidate_id,
            generation_round=generation_round,
            status="success",
            stage_reached=stage_reached,
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=metadata,
            source=source,
        )
        record["record_id"] = self._make_record_id()
        record["parent_candidate_id"] = _normalize_optional_str(parent_candidate_id)
        record["baseline_candidate_id"] = _normalize_optional_str(baseline_candidate_id)
        record["fusion_stage"] = _normalize_optional_str(fusion_stage)
        record["mutation_intent"] = _normalize_optional_str(mutation_intent)
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_failure_case(
        self,
        task_name,
        *,
        task_family=None,
        category=None,
        candidate_id=None,
        parent_candidate_id=None,
        baseline_candidate_id=None,
        generation_round=None,
        status=None,
        stage_reached=None,
        fusion_stage=None,
        mutation_intent=None,
        error_type=None,
        error_message=None,
        failure_summary=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        inferred_error_type = error_type
        if inferred_error_type is None:
            inferred_error_type = _infer_error_type(status=status, failure_summary=failure_summary)

        record = _build_base_record(
            kind="failure",
            task_name=task_name,
            task_family=task_family,
            category=category,
            candidate_id=candidate_id,
            generation_round=generation_round,
            status=status,
            stage_reached=stage_reached,
            error_type=inferred_error_type,
            error_message=error_message,
            failure_summary=failure_summary,
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=metadata,
            source=source,
        )
        record["record_id"] = self._make_record_id()
        record["parent_candidate_id"] = _normalize_optional_str(parent_candidate_id)
        record["baseline_candidate_id"] = _normalize_optional_str(baseline_candidate_id)
        record["fusion_stage"] = _normalize_optional_str(fusion_stage)
        record["mutation_intent"] = _normalize_optional_str(mutation_intent)
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_prompt_lesson(
        self,
        *,
        task_family,
        lesson,
        note=None,
        category=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        record = _build_base_record(
            kind="lesson",
            task_name=task_family,
            task_family=task_family,
            category=category,
            status="prompt_lesson",
            lesson=lesson,
            note=note,
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=metadata,
            source=source,
        )
        record["record_id"] = self._make_record_id()
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_raw_attempt(
        self,
        task_name,
        *,
        task_family=None,
        category=None,
        attempt_id=None,
        fusion_stage=None,
        candidate_id=None,
        parent_candidate_id=None,
        baseline_candidate_id=None,
        generation_round=None,
        strategy=None,
        next_action=None,
        mutation_intent=None,
        source_role=None,
        code=None,
        code_hash=None,
        status=None,
        correctness_passed=None,
        compile_passed=None,
        benchmark_executed=None,
        failure_summary=None,
        evaluation_payload=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        facts = _extract_attempt_facts(evaluation_payload)
        resolved_failure_summary = failure_summary if isinstance(failure_summary, dict) else facts.get("failure_summary")
        record = _build_base_record(
            kind="raw_attempt",
            task_name=task_name,
            task_family=task_family,
            category=category,
            candidate_id=candidate_id,
            generation_round=generation_round,
            status=status or facts.get("status") or "attempt_recorded",
            stage_reached=fusion_stage,
            failure_summary=resolved_failure_summary,
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=metadata,
            source=source,
        )
        record["record_id"] = self._make_record_id()
        record["attempt_id"] = _normalize_optional_str(attempt_id) or record["record_id"]
        record["fusion_stage"] = _normalize_optional_str(fusion_stage)
        record["parent_candidate_id"] = _normalize_optional_str(parent_candidate_id)
        record["baseline_candidate_id"] = _normalize_optional_str(baseline_candidate_id)
        record["strategy"] = _normalize_optional_str(strategy)
        record["next_action"] = _normalize_optional_str(next_action)
        record["mutation_intent"] = _normalize_optional_str(mutation_intent)
        record["source_role"] = _normalize_optional_str(source_role)
        record["code_hash"] = _normalize_optional_str(code_hash) or _code_hash(code)
        record["correctness_passed"] = (
            correctness_passed if isinstance(correctness_passed, bool) else facts.get("correctness_passed")
        )
        record["compile_passed"] = compile_passed if isinstance(compile_passed, bool) else facts.get("compile_passed")
        record["benchmark_executed"] = (
            benchmark_executed if isinstance(benchmark_executed, bool) else facts.get("benchmark_executed")
        )
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_performance_result(
        self,
        task_name,
        *,
        task_family=None,
        category=None,
        candidate_id=None,
        baseline_candidate_id=None,
        parent_candidate_id=None,
        generation_round=None,
        fusion_stage=None,
        evaluation_payload=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        fields = _extract_performance_record_fields(evaluation_payload)
        merged_metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
        if isinstance(evaluation_payload, dict):
            merged_metadata["evaluation_status"] = evaluation_payload.get("status")

        record = _build_base_record(
            kind="performance",
            task_name=task_name,
            task_family=task_family,
            category=category,
            candidate_id=candidate_id,
            generation_round=generation_round,
            status=(evaluation_payload or {}).get("status") if isinstance(evaluation_payload, dict) else None,
            stage_reached=fusion_stage,
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=merged_metadata,
            source=source,
        )
        record["baseline_candidate_id"] = _normalize_optional_str(baseline_candidate_id)
        record["parent_candidate_id"] = _normalize_optional_str(parent_candidate_id)
        record["fusion_stage"] = _normalize_optional_str(fusion_stage)
        record["benchmark_executed"] = fields["benchmark_executed"]
        record["latency"] = fields["latency"]
        record["baseline_latency"] = fields["baseline_latency"]
        record["speedup"] = fields["speedup"]
        record["speedup_delta"] = fields["speedup_delta"]
        record["throughput"] = fields["throughput"]
        record["effective_bandwidth_gbps"] = fields["effective_bandwidth_gbps"]
        record["memory_allocated"] = fields["memory_allocated"]
        record["memory_reserved"] = fields["memory_reserved"]
        record["variance"] = fields["variance"]
        record["std_latency"] = fields["std_latency"]
        record["p50_latency"] = fields["p50_latency"]
        record["p90_latency"] = fields["p90_latency"]
        record["coefficient_of_variation"] = fields["coefficient_of_variation"]
        record["hardware_fingerprint"] = env_id
        record["input_shape"] = fields["input_shape"]
        record["dtype"] = fields["dtype"]
        record["benchmark_protocol"] = fields["benchmark_protocol"]
        record["latency_stat"] = fields["latency_stat"]
        record["record_id"] = self._make_record_id()
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_failure_analysis(
        self,
        task_name,
        *,
        task_family=None,
        category=None,
        attempt_id=None,
        candidate_id=None,
        parent_candidate_id=None,
        generation_round=None,
        fusion_stage=None,
        status=None,
        critic_feedback=None,
        error_type=None,
        error_message=None,
        failure_stage=None,
        root_cause_hypotheses=None,
        broken_invariant=None,
        violated_contract=None,
        likely_fix_direction=None,
        created_by=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        fields = _extract_failure_analysis_fields(critic_feedback)
        resolved_error_type = _normalize_optional_str(error_type) or fields["error_type"]
        resolved_error_message = _normalize_optional_str(error_message) or fields["error_message"]
        resolved_stage = _normalize_optional_str(failure_stage) or fields["failure_stage"]
        resolved_hypotheses = _copy_list(root_cause_hypotheses) or fields["root_cause_hypotheses"]
        resolved_broken_invariant = _normalize_optional_str(broken_invariant) or fields["broken_invariant"]
        resolved_violated_contract = _normalize_optional_str(violated_contract) or fields["violated_contract"]
        resolved_likely_fix = _normalize_optional_str(likely_fix_direction) or fields["likely_fix_direction"]

        merged_metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
        if isinstance(critic_feedback, dict):
            merged_metadata["critic_feedback"] = copy.deepcopy(critic_feedback)

        record = _build_base_record(
            kind="failure_analysis",
            task_name=task_name,
            task_family=task_family,
            category=category,
            candidate_id=candidate_id,
            generation_round=generation_round,
            status=status or "failure_analysis",
            stage_reached=fusion_stage,
            error_type=resolved_error_type,
            error_message=resolved_error_message,
            failure_summary={
                "error_type": resolved_error_type,
                "error_message": resolved_error_message,
                "failure_stage": resolved_stage,
            },
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=merged_metadata,
            source=source,
        )
        record["attempt_id"] = _normalize_optional_str(attempt_id)
        record["parent_candidate_id"] = _normalize_optional_str(parent_candidate_id)
        record["fusion_stage"] = _normalize_optional_str(fusion_stage)
        record["failure_stage"] = resolved_stage
        record["root_cause_hypotheses"] = resolved_hypotheses
        record["broken_invariant"] = resolved_broken_invariant
        record["violated_contract"] = resolved_violated_contract
        record["likely_fix_direction"] = resolved_likely_fix
        record["created_by"] = _normalize_optional_str(created_by) or "critic"
        record["record_id"] = self._make_record_id()
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_optimization_lesson(
        self,
        *,
        task_family,
        lesson,
        applies_to=None,
        avoid_when=None,
        confidence=None,
        scope=None,
        evidence_strength=None,
        operator_family=None,
        bottleneck_type=None,
        supporting_attempt_ids=None,
        contradicting_attempt_ids=None,
        contradicted_by=None,
        hardware_scope=None,
        shape_scope=None,
        task_scope=None,
        fusion_stage_scope=None,
        category=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        merged_metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
        if isinstance(hardware_scope, dict):
            merged_metadata["hardware_scope"] = copy.deepcopy(hardware_scope)
        if isinstance(shape_scope, dict):
            merged_metadata["shape_scope"] = copy.deepcopy(shape_scope)
        if isinstance(task_scope, dict):
            merged_metadata["task_scope"] = copy.deepcopy(task_scope)
        if fusion_stage_scope:
            merged_metadata["fusion_stage_scope"] = _normalize_optional_str(fusion_stage_scope)
        normalized_scope = _normalize_optional_str(scope)
        normalized_confidence = _normalize_confidence(confidence)
        normalized_evidence_strength = _normalize_optional_str(evidence_strength)
        normalized_operator_family = _normalize_optional_str(operator_family)
        normalized_bottleneck_type = _normalize_optional_str(bottleneck_type)
        if normalized_scope:
            merged_metadata["scope"] = normalized_scope
        if normalized_confidence:
            merged_metadata["confidence"] = normalized_confidence
        if normalized_evidence_strength:
            merged_metadata["evidence_strength"] = normalized_evidence_strength
        if normalized_operator_family:
            merged_metadata["operator_family"] = normalized_operator_family
        if normalized_bottleneck_type:
            merged_metadata["bottleneck_type"] = normalized_bottleneck_type

        record = _build_base_record(
            kind="optimization_lesson",
            task_name=task_family,
            task_family=task_family,
            category=category,
            status="optimization_lesson",
            lesson=lesson,
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=merged_metadata,
            source=source,
        )
        record["applies_to"] = _copy_list(applies_to)
        record["avoid_when"] = _copy_list(avoid_when)
        record["confidence"] = normalized_confidence
        record["scope"] = normalized_scope
        record["evidence_strength"] = normalized_evidence_strength
        record["operator_family"] = normalized_operator_family
        record["bottleneck_type"] = normalized_bottleneck_type
        record["supporting_attempt_ids"] = _copy_list(supporting_attempt_ids)
        record["contradicting_attempt_ids"] = _copy_list(contradicting_attempt_ids) or _copy_list(contradicted_by)
        record["contradicted_by"] = _copy_list(contradicted_by) or _copy_list(contradicting_attempt_ids)
        record["hardware_scope"] = _copy_dict(hardware_scope)
        record["shape_scope"] = _copy_dict(shape_scope)
        record["task_scope"] = _copy_dict(task_scope)
        record["fusion_stage_scope"] = _normalize_optional_str(fusion_stage_scope)
        record["record_id"] = self._make_record_id()
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_optimization_attempt(
        self,
        task_name,
        *,
        task_family=None,
        category=None,
        candidate_id=None,
        generation_round=None,
        status=None,
        baseline_candidate_id=None,
        rollback_candidate_id=None,
        parent_candidate_id=None,
        optimization_plan=None,
        optimization_feedback=None,
        optimization_knobs=None,
        resource_profile=None,
        bottleneck_profile=None,
        hardware_scope=None,
        fusion_stage=None,
        primitive_ids=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        env_id = None
        env_snapshot = None
        if environment is not None:
            env_id, env_snapshot = self._attach_environment(environment=environment)

        merged_metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
        feedback = optimization_feedback if isinstance(optimization_feedback, dict) else {}
        plan = optimization_plan if isinstance(optimization_plan, dict) else {}
        resolved_knobs = _first_dict(optimization_knobs, plan.get("optimization_knobs"), feedback.get("optimization_knobs"))
        resolved_resource_profile = _first_dict(
            resource_profile,
            plan.get("resource_profile"),
            feedback.get("resource_profile"),
        )
        resolved_bottleneck_profile = _first_dict(
            bottleneck_profile,
            feedback.get("bottleneck_profile"),
            plan.get("bottleneck_profile"),
        )
        resolved_hardware_scope = _first_dict(hardware_scope, plan.get("hardware_scope"), feedback.get("hardware_scope"))
        resolved_fusion_stage = _normalize_optional_str(
            fusion_stage or plan.get("fusion_stage") or feedback.get("fusion_stage")
        )
        resolved_primitive_ids = _first_list(primitive_ids, plan.get("primitive_ids"), feedback.get("primitive_ids"))
        merged_metadata.update(
            _extract_optimization_metadata(
                optimization_plan,
                optimization_feedback,
                optimization_knobs=resolved_knobs,
                resource_profile=resolved_resource_profile,
                bottleneck_profile=resolved_bottleneck_profile,
                hardware_scope=resolved_hardware_scope,
                fusion_stage=resolved_fusion_stage,
                primitive_ids=resolved_primitive_ids,
            )
        )

        record = _build_base_record(
            kind="optimization",
            task_name=task_name,
            task_family=task_family,
            category=category,
            candidate_id=feedback.get("candidate_id") or candidate_id,
            generation_round=generation_round,
            status=status or feedback.get("status") or "optimization_attempt",
            stage_reached="optimization",
            environment_fingerprint_id=env_id,
            environment_fingerprint=env_snapshot,
            metadata=merged_metadata,
            source=source,
        )
        record["baseline_candidate_id"] = _normalize_optional_str(
            plan.get("baseline_candidate_id") or baseline_candidate_id
        )
        record["rollback_candidate_id"] = _normalize_optional_str(
            feedback.get("rollback_candidate_id") or plan.get("rollback_candidate_id") or rollback_candidate_id
        )
        record["parent_candidate_id"] = _normalize_optional_str(parent_candidate_id)
        record["primary_metric"] = _normalize_optional_str(feedback.get("primary_metric") or plan.get("primary_metric"))
        record["direction"] = _normalize_optional_str(feedback.get("direction") or plan.get("direction"))
        record["mutation_intent"] = _normalize_optional_str(plan.get("mutation_intent"))
        record["accepted"] = feedback.get("accepted") if isinstance(feedback.get("accepted"), bool) else None
        record["improved"] = feedback.get("improved") if isinstance(feedback.get("improved"), bool) else None
        record["rejection_reason"] = _normalize_optional_str(feedback.get("rejection_reason"))
        record["candidate_metric"] = feedback.get("candidate_metric")
        record["baseline_metric"] = feedback.get("baseline_metric")
        record["optimization_plan"] = copy.deepcopy(optimization_plan) if isinstance(optimization_plan, dict) else {}
        record["optimization_feedback"] = copy.deepcopy(optimization_feedback) if isinstance(optimization_feedback, dict) else {}
        record["optimization_knobs"] = resolved_knobs
        record["resource_profile"] = resolved_resource_profile
        record["bottleneck_profile"] = resolved_bottleneck_profile
        record["bottleneck_type"] = _normalize_optional_str(resolved_bottleneck_profile.get("bottleneck_type"))
        record["hardware_scope"] = resolved_hardware_scope
        record["fusion_stage"] = resolved_fusion_stage
        record["primitive_ids"] = resolved_primitive_ids
        record["record_id"] = self._make_record_id()
        self._state["records"].append(record)
        self._state["updated_at"] = _utc_now_iso()
        return copy.deepcopy(record)

    def record_evaluation_result(
        self,
        evaluation_result,
        *,
        task_family=None,
        candidate_id=None,
        parent_candidate_id=None,
        baseline_candidate_id=None,
        generation_round=None,
        fusion_stage=None,
        mutation_intent=None,
        metadata=None,
        environment=None,
        source=None,
    ):
        if not isinstance(evaluation_result, dict):
            raise ValueError("evaluation_result must be a dict")

        task_name = evaluation_result.get("task_name")
        category = evaluation_result.get("category")
        status = evaluation_result.get("status")
        stage_reached = evaluation_result.get("stage_reached")
        failure_summary = evaluation_result.get("failure_summary")
        error_message = None
        error_type = None
        if isinstance(failure_summary, dict):
            error_message = failure_summary.get("error_message")
            error_type = failure_summary.get("error_type")
        if error_type is None:
            error_type = _infer_error_type(status=status, failure_summary=failure_summary)

        merged_metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
        performance_summary = _extract_performance_metadata(evaluation_result)
        if performance_summary is not None:
            merged_metadata["performance"] = performance_summary

        if status in DEFAULT_SUCCESS_STATUSES:
            return self.record_success_case(
                task_name,
                task_family=task_family,
                category=category,
                candidate_id=candidate_id,
                parent_candidate_id=parent_candidate_id,
                baseline_candidate_id=baseline_candidate_id,
                generation_round=generation_round,
                stage_reached=stage_reached,
                fusion_stage=fusion_stage,
                mutation_intent=mutation_intent,
                metadata=merged_metadata,
                environment=environment,
                source=source,
            )

        return self.record_failure_case(
            task_name,
            task_family=task_family,
            category=category,
            candidate_id=candidate_id,
            parent_candidate_id=parent_candidate_id,
            baseline_candidate_id=baseline_candidate_id,
            generation_round=generation_round,
            status=status,
            stage_reached=stage_reached,
            fusion_stage=fusion_stage,
            mutation_intent=mutation_intent,
            error_type=error_type,
            error_message=error_message,
            failure_summary=failure_summary,
            metadata=merged_metadata,
            environment=environment,
            source=source,
        )

    def extend_from_evaluation_results(self, evaluation_results, *, task_family=None, environment=None, source=None):
        records = []
        for item in evaluation_results or []:
            records.append(
                self.record_evaluation_result(
                    item,
                    task_family=task_family,
                    environment=environment,
                    source=source,
                )
            )
        return records

    def iter_records(self, *, task_family=None, error_type=None, kind=None):
        for record in self._state["records"]:
            if _matches_record(record, task_family=task_family, error_type=error_type, kind=kind):
                yield copy.deepcopy(record)

    def select_examples(self, *, task_family=None, error_type=None, kind=None, limit=5):
        limit = _normalize_int(limit, default=5)
        if limit <= 0:
            limit = 5
        filtered = [
            copy.deepcopy(record)
            for record in self._state["records"]
            if _matches_record(record, task_family=task_family, error_type=error_type, kind=kind)
        ]
        return list(reversed(filtered[-limit:]))

    def summarize(self, *, task_family=None, error_type=None, kind=None, limit=5):
        filtered = [
            record
            for record in self._state["records"]
            if _matches_record(record, task_family=task_family, error_type=error_type, kind=kind)
        ]
        summary = _summarize_records(filtered)
        summary["filter"] = {
            "task_family": task_family,
            "error_type": error_type,
            "kind": kind,
            "limit": limit,
        }
        summary["recent_records"] = filtered[-_normalize_int(limit, default=5) :]
        return summary

    def to_dict(self):
        payload = copy.deepcopy(self._state)
        payload["record_count"] = len(payload["records"])
        payload["environment_fingerprint_count"] = len(payload["environment_fingerprints"])
        return payload

    def save(self, path=None):
        target_path = Path(path) if path is not None else self.path
        if target_path is None:
            raise ValueError("A save path must be provided")

        payload = self.to_dict()
        payload["updated_at"] = _utc_now_iso()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, ensure_ascii=False)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(target_path)
        self.path = target_path
        self._state["updated_at"] = payload["updated_at"]
        return str(target_path)

    def refresh_from_disk(self):
        if self.path is None:
            raise ValueError("No path is associated with this store")
        self._load_payload(_load_json_object_from_path(self.path))
        return self


def load_experience_store(path):
    return ExperienceStore.load(path)
