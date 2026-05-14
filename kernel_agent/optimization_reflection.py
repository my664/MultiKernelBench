from __future__ import annotations

from copy import deepcopy
from typing import Any


OPTIMIZATION_REFLECTION_SCHEMA_VERSION = "optimization_reflection_v1"


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _operator_family(operator_id: str | None) -> str | None:
    operator = _text(operator_id)
    if not operator:
        return None
    if operator.startswith("triton_local_reduce_pack_"):
        return "triton_local_reduce_pack"
    if operator.endswith("_mutation"):
        return operator[: -len("_mutation")]
    return operator


def _first_dict(*values: Any) -> dict[str, Any]:
    for value in values:
        if isinstance(value, dict):
            return deepcopy(value)
    return {}


def _shape_scope(plan: dict[str, Any], feedback: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    explicit = _first_dict(plan.get("shape_scope"), feedback.get("shape_scope"), evaluation.get("shape_scope"))
    if explicit:
        return explicit
    manifest = evaluation.get("manifest") if isinstance(evaluation.get("manifest"), dict) else {}
    scope = {}
    if manifest.get("input_shapes") is not None:
        scope["input_shapes"] = deepcopy(manifest.get("input_shapes"))
    if manifest.get("dtype") is not None:
        scope["dtype"] = manifest.get("dtype")
    return scope


def _hardware_scope(plan: dict[str, Any], feedback: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    explicit = _first_dict(plan.get("hardware_scope"), feedback.get("hardware_scope"), evaluation.get("hardware_scope"))
    if explicit:
        return explicit
    benchmark = evaluation.get("benchmark") if isinstance(evaluation.get("benchmark"), dict) else {}
    hardware = benchmark.get("hardware")
    return {"hardware": hardware} if hardware else {}


def _operator_application(plan: dict[str, Any], feedback: dict[str, Any]) -> dict[str, Any]:
    for source in (feedback, plan):
        application = source.get("operator_application") if isinstance(source.get("operator_application"), dict) else None
        if application:
            return deepcopy(application)
    return {}


def _operator_id(plan: dict[str, Any], feedback: dict[str, Any], application: dict[str, Any]) -> str | None:
    return _text(
        application.get("operator_id")
        or feedback.get("variation_operator_id")
        or plan.get("variation_operator_id")
    )


def _correctness_passed(feedback: dict[str, Any], evaluation_payload: dict[str, Any]) -> bool | None:
    if isinstance(feedback.get("correctness_passed"), bool):
        return feedback["correctness_passed"]
    correctness = evaluation_payload.get("correctness") if isinstance(evaluation_payload.get("correctness"), dict) else {}
    if isinstance(correctness.get("passed"), bool):
        return correctness["passed"]
    status = _text(feedback.get("status") or evaluation_payload.get("status"))
    if status == "success":
        return True
    if status in {"correctness_failed", "compile_failed", "benchmark_failed"}:
        return False
    return None


def _suspected_bottleneck(
    *,
    rejection_reason: str | None,
    correctness_passed: bool | None,
    candidate_metric: float | None,
    baseline_metric: float | None,
) -> str:
    if rejection_reason == "correctness_failed" or correctness_passed is False:
        return "correctness_regression"
    if rejection_reason == "missing_comparison_metric":
        return "missing_comparison_metric"
    if rejection_reason == "performance_not_improved":
        if candidate_metric is not None and baseline_metric is not None and candidate_metric > baseline_metric:
            return "candidate_slower_than_safe_baseline"
        return "no_measured_primary_metric_gain"
    if rejection_reason:
        return rejection_reason
    return "optimization_success"


def _lesson_text(
    *,
    task_name: str | None,
    candidate_id: str | None,
    operator_id: str | None,
    rejection_reason: str | None,
    accepted: bool,
    improved: bool,
    candidate_metric: float | None,
    baseline_metric: float | None,
    suspected_bottleneck: str,
    scope: str,
) -> str:
    subject = f"{task_name or 'task'} candidate {candidate_id or '<unknown>'}"
    operator = operator_id or "unknown_operator"
    if accepted or improved:
        return (
            f"{subject} using {operator} improved the primary metric "
            f"from {baseline_metric} to {candidate_metric}; scope={scope}; "
            "keep this operator family when the same contract and hardware scope apply."
        )
    return (
        f"{subject} using {operator} was rejected with {rejection_reason or 'not_accepted'}; "
        f"suspected bottleneck is {suspected_bottleneck}; scope={scope}. "
        "Avoid repeating the same operator/params without new evidence."
    )


def build_optimization_reflection(
    *,
    task_name: str | None,
    task_family: str | None = None,
    optimization_plan: dict[str, Any] | None = None,
    optimization_feedback: dict[str, Any] | None = None,
    evaluation_payload: dict[str, Any] | None = None,
    candidate_id: str | None = None,
    generation_round: int | None = None,
    parent_candidate_id: str | None = None,
) -> dict[str, Any]:
    plan = optimization_plan if isinstance(optimization_plan, dict) else {}
    feedback = optimization_feedback if isinstance(optimization_feedback, dict) else {}
    evaluation = evaluation_payload if isinstance(evaluation_payload, dict) else {}
    application = _operator_application(plan, feedback)
    resolved_candidate_id = _text(feedback.get("candidate_id") or candidate_id)
    operator_id = _operator_id(plan, feedback, application)
    rejection_reason = _text(feedback.get("rejection_reason"))
    accepted = bool(feedback.get("accepted") is True)
    improved = bool(feedback.get("improved") is True)
    candidate_metric = _number(feedback.get("candidate_metric"))
    baseline_metric = _number(feedback.get("baseline_metric"))
    correctness = _correctness_passed(feedback, evaluation)
    suspected = _suspected_bottleneck(
        rejection_reason=rejection_reason,
        correctness_passed=correctness,
        candidate_metric=candidate_metric,
        baseline_metric=baseline_metric,
    )
    avoid_repeating = []
    if not accepted:
        if rejection_reason:
            avoid_repeating.append(rejection_reason)
        if operator_id:
            avoid_repeating.append(operator_id)
        if suspected:
            avoid_repeating.append(suspected)

    success_points = []
    if correctness is True:
        success_points.append("candidate_preserved_correctness")
    if accepted:
        success_points.append("candidate_accepted")
    if improved:
        success_points.append("primary_metric_improved")

    failure_points = []
    if correctness is False:
        failure_points.append("candidate_broke_correctness_or_runtime")
    if rejection_reason:
        failure_points.append(rejection_reason)
    if suspected and suspected != "optimization_success":
        failure_points.append(suspected)

    recommended_next_operator = (
        "continue_operator_family"
        if accepted or improved
        else "switch_operator_or_params_from_safe_baseline"
    )
    if rejection_reason == "missing_comparison_metric":
        recommended_next_operator = "rebenchmark_before_mutation"
    scope = "task_local"
    confidence = "medium"
    evidence_strength = (
        "single_task_local_improvement"
        if accepted or improved
        else "single_task_local_rejection"
        if rejection_reason
        else "single_task_local_observation"
    )
    operator_family = _operator_family(operator_id)
    hardware_scope = _hardware_scope(plan, feedback, evaluation)
    shape_scope = _shape_scope(plan, feedback, evaluation)
    search_hypothesis_outcome = (
        deepcopy(feedback.get("search_hypothesis_outcome"))
        if isinstance(feedback.get("search_hypothesis_outcome"), dict)
        else {}
    )
    optimization_hypothesis = (
        deepcopy(feedback.get("optimization_hypothesis"))
        if isinstance(feedback.get("optimization_hypothesis"), dict)
        else {}
    )
    hypothesis_ledger = (
        deepcopy(feedback.get("hypothesis_ledger"))
        if isinstance(feedback.get("hypothesis_ledger"), dict)
        else {}
    )
    operator_ledger = (
        deepcopy(feedback.get("operator_ledger"))
        if isinstance(feedback.get("operator_ledger"), dict)
        else {}
    )

    lesson = _lesson_text(
        task_name=task_name,
        candidate_id=resolved_candidate_id,
        operator_id=operator_id,
        rejection_reason=rejection_reason,
        accepted=accepted,
        improved=improved,
        candidate_metric=candidate_metric,
        baseline_metric=baseline_metric,
        suspected_bottleneck=suspected,
        scope=scope,
    )

    return {
        "schema_version": OPTIMIZATION_REFLECTION_SCHEMA_VERSION,
        "task_name": _text(task_name),
        "task_family": _text(task_family),
        "candidate_id": resolved_candidate_id,
        "generation_round": generation_round,
        "parent_candidate_id": _text(parent_candidate_id),
        "baseline_candidate_id": _text(feedback.get("baseline_candidate_id") or plan.get("baseline_candidate_id")),
        "rollback_candidate_id": _text(feedback.get("rollback_candidate_id") or plan.get("rollback_candidate_id")),
        "operator_id": operator_id,
        "operator_family": operator_family,
        "operator_params": deepcopy(application.get("operator_params") or plan.get("operator_params") or {}),
        "scope": scope,
        "confidence": confidence,
        "evidence_strength": evidence_strength,
        "hardware_scope": hardware_scope,
        "shape_scope": shape_scope,
        "contradicted_by": [],
        "accepted": accepted,
        "improved": improved,
        "correctness_passed": correctness,
        "rejection_reason": rejection_reason,
        "candidate_metric": candidate_metric,
        "baseline_metric": baseline_metric,
        "performance_hypothesis": _text(plan.get("mutation_intent") or plan.get("strategy")),
        "optimization_hypothesis": optimization_hypothesis,
        "hypothesis_ledger": hypothesis_ledger,
        "operator_ledger": operator_ledger,
        "search_hypothesis_outcome": search_hypothesis_outcome,
        "suspected_bottleneck": suspected,
        "bottleneck_type": suspected,
        "recommended_next_operator": recommended_next_operator,
        "avoid_repeating": avoid_repeating,
        "success_points": success_points,
        "failure_points": failure_points,
        "lesson": lesson,
        "evidence_refs": [
            ref
            for ref in (
                resolved_candidate_id,
                _text(parent_candidate_id),
                _text(feedback.get("baseline_candidate_id") or plan.get("baseline_candidate_id")),
            )
            if ref
        ],
    }
