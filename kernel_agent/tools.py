from __future__ import annotations

from pathlib import Path

from kernel_agent.agent_runtime import AgentRuntimeError
from kernel_agent.llm_executor import generate_candidate_with_llm, is_llm_model
from kernel_agent.optimization_reflection import build_optimization_reflection
from kernel_agent.schemas import ToolResult
from kernel_agent.primitive_catalog import build_primitive_catalog_view, get_fusion_task_profile, get_primitive, list_primitives_for_stage
from kernel_agent.target_contract import build_target_contract
from prompt_generators.prompt_utils import read_relavant_files
from utils.evaluator import evaluate_single_task
from utils.experience_store import ExperienceStore
from utils.task_manifest import get_task_definition, resolve_correctness_case
from dataset import dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_PATH = PROJECT_ROOT / "artifacts" / "experience" / "experience_store.json"


EXPERIENCE_CAPABILITIES = {
    "schema_version": "experience_capabilities_v1",
    "record_kinds": [
        "raw_attempt",
        "performance",
        "success",
        "failure",
        "failure_analysis",
        "lesson",
        "optimization",
        "optimization_lesson",
    ],
    "read_tools": ["query_experience"],
    "write_tools": [
        "record_attempt_result",
        "record_performance_result",
        "record_failure_analysis_result",
        "record_result",
        "record_optimization_result",
    ],
    "raw_attempt_fields": [
        "attempt_id",
        "task_name",
        "task_family",
        "fusion_stage",
        "candidate_id",
        "parent_candidate_id",
        "baseline_candidate_id",
        "generation_round",
        "strategy",
        "next_action",
        "mutation_intent",
        "source_role",
        "code_hash",
        "status",
        "correctness_passed",
        "compile_passed",
        "benchmark_executed",
        "failure_summary",
    ],
    "performance_fields": [
        "candidate_id",
        "baseline_candidate_id",
        "generation_round",
        "fusion_stage",
        "latency",
        "baseline_latency",
        "speedup",
        "speedup_delta",
        "throughput",
        "effective_bandwidth_gbps",
        "memory_allocated",
        "memory_reserved",
        "variance",
        "std_latency",
        "p50_latency",
        "p90_latency",
        "hardware_fingerprint",
        "input_shape",
        "dtype",
        "benchmark_protocol",
    ],
    "failure_analysis_fields": [
        "attempt_id",
        "candidate_id",
        "generation_round",
        "fusion_stage",
        "status",
        "error_type",
        "error_message",
        "failure_stage",
        "root_cause_hypotheses",
        "broken_invariant",
        "violated_contract",
        "likely_fix_direction",
        "created_by",
    ],
    "optimization_fields": [
        "baseline_candidate_id",
        "rollback_candidate_id",
        "parent_candidate_id",
        "primary_metric",
        "direction",
        "mutation_intent",
        "accepted",
        "improved",
        "rejection_reason",
        "candidate_metric",
        "baseline_metric",
        "optimization_knobs",
        "resource_profile",
        "bottleneck_profile",
        "bottleneck_type",
        "hardware_scope",
        "fusion_stage",
        "primitive_ids",
    ],
        "optimization_lesson_fields": [
            "lesson",
            "applies_to",
            "avoid_when",
            "confidence",
            "supporting_attempt_ids",
            "contradicting_attempt_ids",
            "optimization_reflection",
            "suspected_bottleneck",
            "recommended_next_operator",
            "rejection_reason",
            "operator_id",
            "hardware_scope",
            "task_scope",
            "fusion_stage_scope",
        ],
}


def _tool_result(ok, stage, payload=None, error=None):
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


def _task_family_for_op(task_name):
    category = dataset.get(task_name, {}).get("category")
    if category:
        return category
    if not task_name:
        return "unknown"
    return str(task_name).split("_", 1)[0] or "unknown"


def _optimization_lesson_scope_score(scope):
    scores = {
        "task_local": 3.0,
        "task_family": 2.0,
        "cross_task": 1.0,
    }
    return scores.get(str(scope or ""), 0.0)


def _optimization_lesson_confidence_score(confidence):
    scores = {
        "high": 2.0,
        "medium": 1.0,
        "low": 0.25,
    }
    return scores.get(str(confidence or ""), 0.0)


def _optimization_lesson_evidence_score(evidence_strength):
    evidence = str(evidence_strength or "")
    if evidence.startswith("single_task_local"):
        return 1.0
    if evidence:
        return 0.5
    return 0.0


def _optimization_lesson_retrieval_score(record):
    score = (
        _optimization_lesson_scope_score(record.get("scope"))
        + _optimization_lesson_confidence_score(record.get("confidence"))
        + _optimization_lesson_evidence_score(record.get("evidence_strength"))
    )
    if record.get("contradicted_by") or record.get("contradicting_attempt_ids"):
        score -= 5.0
    return float(score)


def _optimization_lesson_payload(record):
    optimization_reflection = (record.get("metadata") or {}).get("optimization_reflection") or {}
    return {
        "task_family": record.get("task_family"),
        "lesson": record.get("lesson"),
        "retrieval_score": _optimization_lesson_retrieval_score(record),
        "applies_to": list(record.get("applies_to") or []),
        "avoid_when": list(record.get("avoid_when") or []),
        "confidence": record.get("confidence"),
        "scope": record.get("scope"),
        "evidence_strength": record.get("evidence_strength"),
        "operator_family": record.get("operator_family"),
        "bottleneck_type": record.get("bottleneck_type"),
        "supporting_attempt_ids": list(record.get("supporting_attempt_ids") or []),
        "contradicting_attempt_ids": list(record.get("contradicting_attempt_ids") or []),
        "contradicted_by": list(record.get("contradicted_by") or []),
        "hardware_scope": record.get("hardware_scope") or {},
        "shape_scope": record.get("shape_scope") or {},
        "task_scope": record.get("task_scope") or {},
        "fusion_stage_scope": record.get("fusion_stage_scope"),
        "optimization_reflection": optimization_reflection,
        "optimization_hypothesis": optimization_reflection.get("optimization_hypothesis"),
        "hypothesis_ledger": optimization_reflection.get("hypothesis_ledger"),
        "operator_ledger": optimization_reflection.get("operator_ledger"),
        "search_hypothesis_outcome": optimization_reflection.get("search_hypothesis_outcome"),
        "suspected_bottleneck": optimization_reflection.get("suspected_bottleneck"),
        "recommended_next_operator": optimization_reflection.get("recommended_next_operator"),
        "rejection_reason": optimization_reflection.get("rejection_reason"),
        "operator_id": optimization_reflection.get("operator_id"),
        "source": record.get("source"),
    }


def _string_list(value):
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _memory_write_decision_from_reflection(reflection):
    proposal = reflection.get("agent_memory_proposal") if isinstance(reflection.get("agent_memory_proposal"), dict) else {}
    if proposal:
        should_write = bool(proposal.get("should_remember", reflection.get("should_write_to_experience", True)))
        memory_type = _memory_type_from_agent_proposal(proposal, should_write=should_write)
        return {
            "schema_version": "memory_write_decision_v1",
            "source": "harness_normalized_agent_proposal",
            "should_write": memory_type != "skip",
            "memory_type": memory_type,
            "write_reason": str(proposal.get("why_this_matters") or ""),
            "lesson_summary": str(proposal.get("raw_lesson") or ""),
            "retrieval_keys": _string_list(proposal.get("retrieval_hints")),
            "reuse_when": _string_list(proposal.get("reuse_when")),
            "avoid_when": _string_list(proposal.get("avoid_when")),
            "rebenchmark_when": _string_list(proposal.get("rebenchmark_when")),
        }
    decision = reflection.get("memory_write_decision") if isinstance(reflection.get("memory_write_decision"), dict) else {}
    explicit_should_write = decision.get("should_write")
    if explicit_should_write is None:
        explicit_should_write = reflection.get("should_write_to_experience")
    decision_missing = explicit_should_write is None
    should_write = bool(False if decision_missing else explicit_should_write)
    memory_type = str(decision.get("memory_type") or ("skip" if decision_missing else "hypothesis_update"))
    if not should_write:
        memory_type = "skip"
    return {
        "schema_version": "memory_write_decision_v1",
        "source": "missing_agent_memory_decision" if decision_missing else "agent_reflection_lesson",
        "should_write": should_write,
        "memory_type": memory_type,
        "write_reason": str(decision.get("write_reason") or ("agent did not request memory write" if decision_missing else "")),
        "lesson_summary": str(decision.get("lesson_summary") or ""),
        "retrieval_keys": _string_list(decision.get("retrieval_keys")),
        "reuse_when": _string_list(decision.get("reuse_when")),
        "avoid_when": _string_list(decision.get("avoid_when")),
        "rebenchmark_when": _string_list(decision.get("rebenchmark_when")),
    }


def _memory_type_from_agent_proposal(proposal, *, should_write):
    if not should_write:
        return "skip"
    text = " ".join(
        str(proposal.get(key) or "").lower()
        for key in ("memory_kind", "raw_lesson", "why_this_matters", "hypothesis_interpretation")
    )
    if "noise" in text or "unstable" in text or "inconclusive" in text:
        return "measurement_noise"
    if "rebenchmark" in text or "repeat" in text:
        return "rebenchmark_request"
    if "success" in text or "supported" in text:
        return "success"
    if "failure" in text or "rejected" in text:
        return "failure"
    if "operator" in text:
        return "operator_note"
    if "hypothesis" in text:
        return "hypothesis_update"
    return "hypothesis_update"


def _memory_lesson_text(reflection, memory_write_decision):
    return (
        memory_write_decision.get("lesson_summary")
        or reflection.get("lesson")
        or reflection.get("claim")
        or memory_write_decision.get("write_reason")
    )


def _memory_applies_to(task_name, reflection, memory_write_decision):
    values = [
        task_name,
        reflection.get("operator_id"),
        reflection.get("suspected_bottleneck"),
    ]
    values.extend(memory_write_decision.get("retrieval_keys") or [])
    seen = set()
    applies_to = []
    for item in values:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        applies_to.append(text)
    return applies_to


def _memory_avoid_when(reflection, memory_write_decision):
    values = list(reflection.get("avoid_repeating") or [])
    values.extend(memory_write_decision.get("avoid_when") or [])
    seen = set()
    avoid_when = []
    for item in values:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        avoid_when.append(text)
    return avoid_when


def _memory_lesson_metadata(reflection, memory_write_decision):
    metadata = {"optimization_reflection": reflection, "memory_write_decision": memory_write_decision}
    if isinstance(reflection.get("agent_memory_proposal"), dict):
        metadata["agent_memory_proposal"] = reflection["agent_memory_proposal"]
    for key in ("memory_type", "write_reason", "retrieval_keys", "reuse_when", "avoid_when", "rebenchmark_when"):
        metadata[key] = memory_write_decision.get(key)
    return metadata


def _rank_optimization_lesson_records(records, *, limit):
    try:
        resolved_limit = int(limit)
    except (TypeError, ValueError):
        resolved_limit = 5
    if resolved_limit <= 0:
        resolved_limit = 5
    ranked = sorted(
        records,
        key=lambda record: (
            _optimization_lesson_retrieval_score(record),
            str(record.get("created_at") or ""),
        ),
        reverse=True,
    )
    return ranked[:resolved_limit]


def read_reference(task_name, language="cuda"):
    try:
        task_definition = get_task_definition(task_name)
        category = task_definition["category"]
        task_src, example_task_src, example_solution_src = read_relavant_files(language, task_name, "add")
        return _tool_result(
            True,
            "read_reference",
            {
                "task_name": task_name,
                "category": category,
                "language": language,
                "task_source": task_src,
                "example_task_source": example_task_src,
                "example_solution_source": example_solution_src,
            },
        )
    except Exception as exc:
        return _tool_result(False, "read_reference", error=str(exc))


def read_manifest(task_name, tier="smoke"):
    try:
        if tier != "smoke":
            return _tool_result(
                False,
                "read_manifest",
                error=f"Unsupported tier '{tier}'. read_manifest only supports tier='smoke' in Task 2.",
            )
        task_definition = get_task_definition(task_name)
        resolved_manifest = resolve_correctness_case(task_definition["manifest"], case_tier=tier)
        if resolved_manifest is None:
            raise ValueError(f"Unable to resolve manifest for task '{task_name}'")
        baseline = resolved_manifest.get("baseline") if isinstance(resolved_manifest.get("baseline"), dict) else {}
        required_interface = (
            resolved_manifest.get("required_interface")
            or resolved_manifest.get("candidate_eval_target")
            or resolved_manifest.get("candidate_interface")
            or "ModelNew"
        )
        reference_interface = resolved_manifest.get("reference_interface") or baseline.get("eval_target") or "Model"
        target_contract = build_target_contract(resolved_manifest, tier=tier)

        payload = {
            "task_name": task_definition["task_name"],
            "category": task_definition["category"],
            "tier": tier,
            "input_shapes": resolved_manifest.get("input_shapes", []),
            "dtype": resolved_manifest.get("dtype"),
            "init_args": resolved_manifest.get("init_args", []),
            "baseline": resolved_manifest.get("baseline"),
            "tolerance": resolved_manifest.get("tolerance"),
            "benchmark_protocol": resolved_manifest.get("benchmark_protocol"),
            "required_interface": required_interface,
            "reference_interface": reference_interface,
            "target_contract": target_contract,
            "performance_hints": resolved_manifest.get("performance_hints", {}),
            "allowed_libs": resolved_manifest.get("allowed_libs", []),
            "disallowed_patterns": resolved_manifest.get("disallowed_patterns", []),
        }
        return _tool_result(True, "read_manifest", payload)
    except Exception as exc:
        return _tool_result(False, "read_manifest", error=str(exc))


def _string_set(values):
    if values is None:
        return set()
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        return set()
    return {str(value) for value in values if str(value).strip()}


def _record_nested_values(record, *paths):
    values = []
    for path in paths:
        current = record
        for part in path:
            if not isinstance(current, dict):
                current = None
                break
            current = current.get(part)
        if current is not None:
            values.append(current)
    return values


def _record_matches_optional_filters(
    record,
    *,
    task_name=None,
    operator_id=None,
    outcome=None,
    bottleneck_type=None,
    candidate_id=None,
    baseline_candidate_id=None,
    metric_context=None,
):
    if task_name and record.get("kind") not in {"optimization_lesson", "lesson"} and record.get("task_name") != task_name:
        return False
    if candidate_id and record.get("candidate_id") != candidate_id:
        return False
    if baseline_candidate_id and record.get("baseline_candidate_id") != baseline_candidate_id:
        return False

    if operator_id:
        operator_values = _record_nested_values(
            record,
            ("operator_id",),
            ("operator_family",),
            ("optimization_reflection", "operator_id"),
            ("metadata", "optimization_reflection", "operator_id"),
            ("optimization_plan", "variation_operator_id"),
            ("optimization_plan", "operator_application", "operator_id"),
            ("optimization_plan", "variation_operator", "operator_id"),
            ("optimization_plan", "operator_id"),
            ("metadata", "operator_family"),
        )
        operator_text = str(operator_id)
        normalized_values = {str(value) for value in operator_values if value is not None}
        if operator_text not in normalized_values and not any(
            value and (operator_text in value or value in operator_text) for value in normalized_values
        ):
            return False

    if outcome:
        text = str(outcome)
        if record.get("kind") in {"optimization_lesson", "lesson"}:
            return True
        if text == "correct_but_slower":
            improved = record.get("improved")
            accepted = record.get("accepted")
            speedup_delta = record.get("speedup_delta")
            if improved is False or accepted is False:
                return True
            if isinstance(speedup_delta, (int, float)) and speedup_delta < 0:
                return True
            return str(record.get("status") or "") in {"correct_but_slower", "success_slower"}
        if str(record.get("status") or "") != text and str(record.get("rejection_reason") or "") != text:
            return False

    if bottleneck_type:
        bottleneck_values = _record_nested_values(
            record,
            ("bottleneck_type",),
            ("metadata", "bottleneck_type"),
            ("bottleneck_profile", "bottleneck_type"),
            ("metadata", "bottleneck_profile", "bottleneck_type"),
            ("optimization_reflection", "suspected_bottleneck"),
            ("metadata", "optimization_reflection", "suspected_bottleneck"),
        )
        if str(bottleneck_type) not in {str(value) for value in bottleneck_values if value is not None}:
            return False

    if isinstance(metric_context, dict):
        requested_delta = metric_context.get("speedup_delta")
        if isinstance(requested_delta, (int, float)) and requested_delta < 0:
            record_delta = record.get("speedup_delta")
            if record_delta is not None and not (isinstance(record_delta, (int, float)) and record_delta < 0):
                return False
    return True


def _select_filtered_records(
    store,
    *,
    task_family,
    error_type=None,
    kind,
    limit,
    task_name=None,
    operator_id=None,
    outcome=None,
    bottleneck_type=None,
    candidate_id=None,
    baseline_candidate_id=None,
    metric_context=None,
):
    filtered = [
        record
        for record in store.iter_records(task_family=task_family, error_type=error_type, kind=kind)
        if _record_matches_optional_filters(
            record,
            task_name=task_name,
            operator_id=operator_id,
            outcome=outcome,
            bottleneck_type=bottleneck_type,
            candidate_id=candidate_id,
            baseline_candidate_id=baseline_candidate_id,
            metric_context=metric_context,
        )
    ]
    return list(reversed(filtered[-limit:]))


def query_experience(
    task_family,
    error_type=None,
    limit=5,
    store_path=None,
    task_name=None,
    operator_id=None,
    outcome=None,
    record_kinds=None,
    bottleneck_type=None,
    candidate_id=None,
    baseline_candidate_id=None,
    metric_context=None,
):
    try:
        store = ExperienceStore(path=store_path or STORE_PATH)
        selected_kinds = _string_set(record_kinds)
        if not selected_kinds:
            selected_kinds = {
                "raw_attempt",
                "performance",
                "failure_analysis",
                "success",
                "failure",
                "lesson",
                "optimization",
                "optimization_lesson",
            }
        query_filter = {
            "task_name": task_name,
            "operator_id": operator_id,
            "outcome": outcome,
            "record_kinds": sorted(selected_kinds),
            "bottleneck_type": bottleneck_type,
            "candidate_id": candidate_id,
            "baseline_candidate_id": baseline_candidate_id,
            "metric_context": metric_context if isinstance(metric_context, dict) else {},
        }

        def records(kind):
            if kind not in selected_kinds:
                return []
            return _select_filtered_records(
                store,
                task_family=task_family,
                error_type=error_type,
                kind=kind,
                limit=limit,
                task_name=task_name,
                operator_id=operator_id,
                outcome=outcome,
                bottleneck_type=bottleneck_type,
                candidate_id=candidate_id,
                baseline_candidate_id=baseline_candidate_id,
                metric_context=metric_context,
            )

        payload = {
            "task_family": task_family,
            "error_type": error_type,
            "limit": limit,
            "query_filter": query_filter,
            "raw_attempts": [
                {
                    "attempt_id": record.get("attempt_id"),
                    "task_name": record.get("task_name"),
                    "task_family": record.get("task_family"),
                    "fusion_stage": record.get("fusion_stage"),
                    "candidate_id": record.get("candidate_id"),
                    "parent_candidate_id": record.get("parent_candidate_id"),
                    "baseline_candidate_id": record.get("baseline_candidate_id"),
                    "generation_round": record.get("generation_round"),
                    "strategy": record.get("strategy"),
                    "next_action": record.get("next_action"),
                    "mutation_intent": record.get("mutation_intent"),
                    "source_role": record.get("source_role"),
                    "code_hash": record.get("code_hash"),
                    "status": record.get("status"),
                    "correctness_passed": record.get("correctness_passed"),
                    "compile_passed": record.get("compile_passed"),
                    "benchmark_executed": record.get("benchmark_executed"),
                    "failure_summary": record.get("failure_summary"),
                    "source": record.get("source"),
                }
                for record in records("raw_attempt")
            ],
            "performance_records": [
                {
                    "task_name": record.get("task_name"),
                    "candidate_id": record.get("candidate_id"),
                    "baseline_candidate_id": record.get("baseline_candidate_id"),
                    "parent_candidate_id": record.get("parent_candidate_id"),
                    "generation_round": record.get("generation_round"),
                    "fusion_stage": record.get("fusion_stage"),
                    "benchmark_executed": record.get("benchmark_executed"),
                    "latency": record.get("latency"),
                    "baseline_latency": record.get("baseline_latency"),
                    "speedup": record.get("speedup"),
                    "speedup_delta": record.get("speedup_delta"),
                    "throughput": record.get("throughput"),
                    "effective_bandwidth_gbps": record.get("effective_bandwidth_gbps"),
                    "memory_allocated": record.get("memory_allocated"),
                    "memory_reserved": record.get("memory_reserved"),
                    "variance": record.get("variance"),
                    "std_latency": record.get("std_latency"),
                    "p50_latency": record.get("p50_latency"),
                    "p90_latency": record.get("p90_latency"),
                    "coefficient_of_variation": record.get("coefficient_of_variation"),
                    "hardware_fingerprint": record.get("hardware_fingerprint"),
                    "input_shape": record.get("input_shape"),
                    "dtype": record.get("dtype"),
                    "benchmark_protocol": record.get("benchmark_protocol"),
                    "source": record.get("source"),
                }
                for record in records("performance")
            ],
            "failure_analyses": [
                {
                    "attempt_id": record.get("attempt_id"),
                    "task_name": record.get("task_name"),
                    "candidate_id": record.get("candidate_id"),
                    "parent_candidate_id": record.get("parent_candidate_id"),
                    "generation_round": record.get("generation_round"),
                    "fusion_stage": record.get("fusion_stage"),
                    "status": record.get("status"),
                    "error_type": record.get("error_type"),
                    "error_message": record.get("error_message"),
                    "failure_stage": record.get("failure_stage"),
                    "root_cause_hypotheses": list(record.get("root_cause_hypotheses") or []),
                    "broken_invariant": record.get("broken_invariant"),
                    "violated_contract": record.get("violated_contract"),
                    "likely_fix_direction": record.get("likely_fix_direction"),
                    "created_by": record.get("created_by"),
                    "source": record.get("source"),
                }
                for record in records("failure_analysis")
            ],
            "successes": [
                {
                    "task_name": record.get("task_name"),
                    "candidate_id": record.get("candidate_id"),
                    "generation_round": record.get("generation_round"),
                    "status": record.get("status"),
                    "source": record.get("source"),
                    "performance": (record.get("metadata") or {}).get("performance"),
                }
                for record in records("success")
            ],
            "failures": [
                {
                    "task_name": record.get("task_name"),
                    "candidate_id": record.get("candidate_id"),
                    "generation_round": record.get("generation_round"),
                    "status": record.get("status"),
                    "error_type": record.get("error_type"),
                    "error_message": record.get("error_message"),
                    "failure_summary": record.get("failure_summary"),
                    "source": record.get("source"),
                    "performance": (record.get("metadata") or {}).get("performance"),
                }
                for record in records("failure")
            ],
            "lessons": [
                {
                    "task_family": record.get("task_family"),
                    "lesson": record.get("lesson"),
                    "note": record.get("note"),
                    "source": record.get("source"),
                }
                for record in records("lesson")
            ],
            "optimizations": [
                {
                    "task_name": record.get("task_name"),
                    "candidate_id": record.get("candidate_id"),
                    "baseline_candidate_id": record.get("baseline_candidate_id"),
                    "rollback_candidate_id": record.get("rollback_candidate_id"),
                    "generation_round": record.get("generation_round"),
                    "status": record.get("status"),
                    "primary_metric": record.get("primary_metric"),
                    "direction": record.get("direction"),
                    "mutation_intent": record.get("mutation_intent"),
                    "accepted": record.get("accepted"),
                    "improved": record.get("improved"),
                    "rejection_reason": record.get("rejection_reason"),
                    "candidate_metric": record.get("candidate_metric"),
                    "baseline_metric": record.get("baseline_metric"),
                    "optimization_knobs": record.get("optimization_knobs") or {},
                    "resource_profile": record.get("resource_profile") or {},
                    "bottleneck_profile": record.get("bottleneck_profile") or {},
                    "bottleneck_type": record.get("bottleneck_type"),
                    "hardware_scope": record.get("hardware_scope") or {},
                    "fusion_stage": record.get("fusion_stage"),
                    "primitive_ids": list(record.get("primitive_ids") or []),
                    "optimization_plan": record.get("optimization_plan"),
                    "optimization_feedback": record.get("optimization_feedback"),
                    "source": record.get("source"),
                }
                for record in records("optimization")
            ],
            "optimization_lessons": [
                _optimization_lesson_payload(record)
                for record in _rank_optimization_lesson_records(
                    records("optimization_lesson"),
                    limit=limit,
                )
            ],
            "experience_capabilities": dict(EXPERIENCE_CAPABILITIES),
        }
        return _tool_result(True, "query_experience", payload)
    except Exception as exc:
        return _tool_result(False, "query_experience", error=str(exc))


def query_primitive_catalog(task_name=None, language="cuda", fusion_stage=None, primitive_ids=None):
    try:
        profile = get_fusion_task_profile(task_name or "", language=language)
        resolved_stage = fusion_stage or profile.get("fusion_stage")
        if primitive_ids:
            primitives = [get_primitive(primitive_id) for primitive_id in primitive_ids]
            primitives = [primitive for primitive in primitives if primitive is not None]
        elif task_name:
            primitives = build_primitive_catalog_view(task_name, language=language).get("task_primitives", [])
        else:
            primitives = list_primitives_for_stage(resolved_stage)
        return _tool_result(
            True,
            "query_primitive_catalog",
            {
                "task_name": task_name,
                "language": language,
                "fusion_stage": resolved_stage,
                "fusion_profile": profile,
                "primitive_ids": [primitive.get("primitive_id") for primitive in primitives],
                "primitives": primitives,
            },
        )
    except Exception as exc:
        return _tool_result(False, "query_primitive_catalog", error=str(exc))


def generate_candidate(task_name, strategy, model, feedback=None, language="cuda"):
    try:
        if not is_llm_model(model):
            return _tool_result(
                False,
                "generate_candidate",
                error="Only the project LLM agent runtime is supported for candidate generation.",
            )
        payload = generate_candidate_with_llm(
            task_name,
            strategy,
            feedback=feedback,
            language=language,
            cwd=PROJECT_ROOT,
        )
        agent_runtime = payload.get("agent_runtime") if isinstance(payload.get("agent_runtime"), dict) else None
        agent_role = {"role": "generator", "backend": "llm", "status": "invoked"}
        if agent_runtime is not None:
            agent_role["runtime"] = agent_runtime
        tool_payload = {
            "task_name": task_name,
            "strategy": strategy,
            "model": model,
            "language": language,
            "feedback": feedback,
            "prompt": None,
            "response_content": payload.get("response_content", ""),
            "code": payload.get("code", ""),
            "reasoning_content": payload.get("reasoning_content", ""),
            "agent_role": agent_role,
        }
        if agent_runtime is not None:
            tool_payload["agent_runtime"] = agent_runtime
        return _tool_result(
            True,
            "generate_candidate",
            tool_payload,
        )
    except AgentRuntimeError as exc:
        status = "external_service_failed" if exc.category == "external_service" else "agent_runtime_failed"
        agent_role = {"role": "generator", "backend": "llm", "status": status}
        if exc.metadata:
            agent_role["runtime"] = dict(exc.metadata)
        return _tool_result(
            False,
            "generate_candidate",
            payload={
                "task_name": task_name,
                "strategy": strategy,
                "model": model,
                "language": language,
                "status": status,
                "error_category": exc.category,
                "status_code": exc.status_code,
                "retryable": exc.retryable,
                "agent_runtime": dict(exc.metadata or {}),
                "agent_role": agent_role,
            },
            error=str(exc),
        )
    except Exception as exc:
        return _tool_result(False, "generate_candidate", error=str(exc))


def evaluate_candidate(task_name, code, tier="smoke", language="cuda"):
    try:
        if tier != "smoke":
            return _tool_result(
                False,
                "evaluate_candidate",
                error=f"Unsupported tier '{tier}'. evaluate_candidate only supports tier='smoke'.",
            )

        evaluation = evaluate_single_task(code, task_name, language)
        payload = dict(evaluation)
        payload["tier"] = tier
        payload["language"] = language
        return _tool_result(True, "evaluate_candidate", payload)
    except Exception as exc:
        return _tool_result(False, "evaluate_candidate", error=str(exc))


def record_result(
    task_name,
    evaluation_payload,
    source="kernel_agent",
    *,
    candidate_id=None,
    generation_round=None,
    parent_candidate_id=None,
    baseline_candidate_id=None,
    fusion_stage=None,
    mutation_intent=None,
):
    try:
        if not isinstance(evaluation_payload, dict):
            raise ValueError("evaluation_payload must be a dict")

        store = ExperienceStore(path=STORE_PATH)
        task_family = _task_family_for_op(task_name)
        record = store.record_evaluation_result(
            evaluation_payload,
            task_family=task_family,
            candidate_id=candidate_id,
            generation_round=generation_round,
            parent_candidate_id=parent_candidate_id,
            baseline_candidate_id=baseline_candidate_id,
            fusion_stage=fusion_stage,
            mutation_intent=mutation_intent,
            source=source,
        )
        store.save()
        return _tool_result(
            True,
            "record_result",
            {
                "task_name": task_name,
                "task_family": task_family,
                "source": source,
                "candidate_id": candidate_id,
                "generation_round": generation_round,
                "parent_candidate_id": parent_candidate_id,
                "baseline_candidate_id": baseline_candidate_id,
                "record": record,
            },
        )
    except Exception as exc:
        return _tool_result(False, "record_result", error=str(exc))


def record_attempt_result(
    task_name,
    *,
    candidate_id=None,
    generation_round=None,
    strategy=None,
    next_action=None,
    source_role=None,
    code=None,
    evaluation_payload=None,
    parent_candidate_id=None,
    baseline_candidate_id=None,
    fusion_stage=None,
    mutation_intent=None,
    source="kernel_agent",
):
    try:
        store = ExperienceStore(path=STORE_PATH)
        task_family = _task_family_for_op(task_name)
        evaluation_payload = evaluation_payload if isinstance(evaluation_payload, dict) else {}
        record = store.record_raw_attempt(
            task_name,
            task_family=task_family,
            fusion_stage=fusion_stage,
            candidate_id=candidate_id,
            parent_candidate_id=parent_candidate_id,
            baseline_candidate_id=baseline_candidate_id,
            generation_round=generation_round,
            strategy=strategy,
            next_action=next_action,
            mutation_intent=mutation_intent,
            source_role=source_role,
            code=code,
            evaluation_payload=evaluation_payload,
            source=source,
        )
        store.save()
        return _tool_result(
            True,
            "record_attempt_result",
            {
                "task_name": task_name,
                "task_family": task_family,
                "source": source,
                "record": record,
            },
        )
    except Exception as exc:
        return _tool_result(False, "record_attempt_result", error=str(exc))


def record_performance_result(
    task_name,
    *,
    candidate_id=None,
    baseline_candidate_id=None,
    parent_candidate_id=None,
    generation_round=None,
    fusion_stage=None,
    evaluation_payload=None,
    source="kernel_agent",
):
    try:
        store = ExperienceStore(path=STORE_PATH)
        task_family = _task_family_for_op(task_name)
        evaluation_payload = evaluation_payload if isinstance(evaluation_payload, dict) else {}
        record = store.record_performance_result(
            task_name,
            task_family=task_family,
            candidate_id=candidate_id,
            baseline_candidate_id=baseline_candidate_id,
            parent_candidate_id=parent_candidate_id,
            generation_round=generation_round,
            fusion_stage=fusion_stage,
            evaluation_payload=evaluation_payload,
            source=source,
        )
        store.save()
        return _tool_result(
            True,
            "record_performance_result",
            {
                "task_name": task_name,
                "task_family": task_family,
                "source": source,
                "record": record,
            },
        )
    except Exception as exc:
        return _tool_result(False, "record_performance_result", error=str(exc))


def record_failure_analysis_result(
    task_name,
    *,
    candidate_id=None,
    attempt_id=None,
    parent_candidate_id=None,
    generation_round=None,
    fusion_stage=None,
    status=None,
    critic_feedback=None,
    source="kernel_agent",
):
    try:
        store = ExperienceStore(path=STORE_PATH)
        task_family = _task_family_for_op(task_name)
        critic_feedback = critic_feedback if isinstance(critic_feedback, dict) else {}
        record = store.record_failure_analysis(
            task_name,
            task_family=task_family,
            attempt_id=attempt_id,
            candidate_id=candidate_id,
            parent_candidate_id=parent_candidate_id,
            generation_round=generation_round,
            fusion_stage=fusion_stage,
            status=status or critic_feedback.get("status"),
            critic_feedback=critic_feedback,
            created_by="critic",
            source=source,
        )
        store.save()
        return _tool_result(
            True,
            "record_failure_analysis_result",
            {
                "task_name": task_name,
                "task_family": task_family,
                "source": source,
                "record": record,
            },
        )
    except Exception as exc:
        return _tool_result(False, "record_failure_analysis_result", error=str(exc))


def record_optimization_result(
    task_name,
    optimization_plan,
    optimization_feedback,
    evaluation_payload=None,
    candidate_id=None,
    generation_round=None,
    parent_candidate_id=None,
    optimization_knobs=None,
    resource_profile=None,
    bottleneck_profile=None,
    hardware_scope=None,
    fusion_stage=None,
    primitive_ids=None,
    optimization_reflection=None,
    source="kernel_agent",
):
    try:
        if not isinstance(optimization_plan, dict):
            raise ValueError("optimization_plan must be a dict")
        if not isinstance(optimization_feedback, dict):
            raise ValueError("optimization_feedback must be a dict")

        store = ExperienceStore(path=STORE_PATH)
        task_family = _task_family_for_op(task_name)
        evaluation_payload = evaluation_payload if isinstance(evaluation_payload, dict) else {}
        reflection = (
            optimization_reflection
            if isinstance(optimization_reflection, dict)
            else build_optimization_reflection(
                task_name=task_name,
                task_family=task_family,
                optimization_plan=optimization_plan,
                optimization_feedback=optimization_feedback,
                evaluation_payload=evaluation_payload,
                candidate_id=candidate_id,
                generation_round=generation_round,
                parent_candidate_id=parent_candidate_id,
            )
        )
        record = store.record_optimization_attempt(
            task_name,
            task_family=task_family,
            candidate_id=optimization_feedback.get("candidate_id") or candidate_id,
            generation_round=generation_round,
            status=evaluation_payload.get("status") or "optimization_attempt",
            baseline_candidate_id=optimization_plan.get("baseline_candidate_id"),
            rollback_candidate_id=optimization_plan.get("rollback_candidate_id"),
            parent_candidate_id=parent_candidate_id,
            optimization_plan=optimization_plan,
            optimization_feedback=optimization_feedback,
            optimization_knobs=optimization_knobs,
            resource_profile=resource_profile,
            bottleneck_profile=bottleneck_profile,
            hardware_scope=hardware_scope,
            fusion_stage=fusion_stage,
            primitive_ids=primitive_ids,
            metadata={
                "evaluation_status": evaluation_payload.get("status"),
                "performance": (evaluation_payload.get("benchmark") or {}),
                "optimization_reflection": reflection,
            },
            source=source,
        )
        memory_write_decision = _memory_write_decision_from_reflection(reflection)
        lesson_record = None
        if memory_write_decision["should_write"]:
            lesson_record = store.record_optimization_lesson(
                task_family=task_family,
                lesson=_memory_lesson_text(reflection, memory_write_decision),
                applies_to=_memory_applies_to(task_name, reflection, memory_write_decision),
                avoid_when=_memory_avoid_when(reflection, memory_write_decision),
                confidence=reflection.get("confidence") or "medium",
                scope=reflection.get("scope"),
                evidence_strength=reflection.get("evidence_strength"),
                operator_family=reflection.get("operator_family"),
                bottleneck_type=reflection.get("bottleneck_type") or reflection.get("suspected_bottleneck"),
                supporting_attempt_ids=[item for item in (reflection.get("candidate_id"), record.get("record_id")) if item],
                contradicted_by=list(reflection.get("contradicted_by") or []),
                hardware_scope=hardware_scope if isinstance(hardware_scope, dict) else {},
                shape_scope=reflection.get("shape_scope") if isinstance(reflection.get("shape_scope"), dict) else {},
                task_scope={
                    "task_name": task_name,
                    "candidate_id": reflection.get("candidate_id"),
                    "baseline_candidate_id": reflection.get("baseline_candidate_id"),
                    "parent_candidate_id": reflection.get("parent_candidate_id"),
                },
                fusion_stage_scope=fusion_stage,
                metadata=_memory_lesson_metadata(reflection, memory_write_decision),
                source=source,
            )
        store.save()
        return _tool_result(
            True,
            "record_optimization_result",
            {
                "task_name": task_name,
                "task_family": task_family,
                "source": source,
                "record": record,
                "optimization_reflection": reflection,
                "lesson_record": lesson_record,
                "memory_write_decision": memory_write_decision,
            },
        )
    except Exception as exc:
        return _tool_result(False, "record_optimization_result", error=str(exc))
