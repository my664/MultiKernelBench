from __future__ import annotations

from copy import deepcopy
from typing import Any


SEARCH_HYPOTHESIS_OUTCOME_SCHEMA_VERSION = "search_hypothesis_outcome_v1"


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _selected_hypothesis(search_hypotheses: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    search_hypotheses = _as_dict(search_hypotheses)
    policy = _as_dict(search_hypotheses.get("search_policy"))
    selected_id = str(policy.get("next_hypothesis_id") or "").strip() or None
    hypotheses = [item for item in _as_list(search_hypotheses.get("hypotheses")) if isinstance(item, dict)]
    if selected_id:
        for hypothesis in hypotheses:
            if str(hypothesis.get("hypothesis_id") or "") == selected_id:
                return hypothesis, selected_id
    if hypotheses:
        fallback_id = str(hypotheses[0].get("hypothesis_id") or "").strip() or None
        return hypotheses[0], selected_id or fallback_id
    return {}, selected_id


def _search_hypotheses_from_optimization_hypothesis(optimization_hypothesis: dict[str, Any]) -> dict[str, Any]:
    state = _as_dict(optimization_hypothesis)
    hypothesis = _as_dict(state.get("selected_hypothesis"))
    selected_id = str(state.get("selected_hypothesis_id") or hypothesis.get("hypothesis_id") or "").strip()
    if not hypothesis and not selected_id:
        return {}
    if selected_id and not hypothesis.get("hypothesis_id"):
        hypothesis = deepcopy(hypothesis)
        hypothesis["hypothesis_id"] = selected_id
    policy = deepcopy(_as_dict(state.get("search_policy")))
    if selected_id:
        policy.setdefault("next_hypothesis_id", selected_id)
    return {
        "schema_version": "search_hypotheses_from_optimization_hypothesis_v1",
        "hypotheses": [hypothesis] if hypothesis else [],
        "search_policy": policy,
    }


def _compact_optimization_hypothesis(state: dict[str, Any]) -> dict[str, Any]:
    state = _as_dict(state)
    if not state:
        return {}
    return {
        "schema_version": state.get("schema_version"),
        "source": state.get("source"),
        "lifecycle_state": state.get("lifecycle_state"),
        "selected_hypothesis_id": state.get("selected_hypothesis_id"),
        "selected_hypothesis": deepcopy(_as_dict(state.get("selected_hypothesis"))),
        "selected_operator_candidate": deepcopy(_as_dict(state.get("selected_operator_candidate"))),
        "search_policy": deepcopy(_as_dict(state.get("search_policy"))),
        "prior_outcomes": deepcopy(_as_list(state.get("prior_outcomes"))[:8]),
    }


def _outcome_status(feedback: dict[str, Any]) -> tuple[str, str]:
    correctness = feedback.get("correctness_passed")
    accepted = feedback.get("accepted") is True
    improved = feedback.get("improved") is True
    rejection = str(feedback.get("rejection_reason") or "").strip()
    benchmark_stability = _benchmark_stability(feedback)
    if correctness is False:
        return "implementation_failed", rejection or "correctness_failed"
    if accepted or improved:
        if benchmark_stability["requires_rebenchmark"]:
            return "inconclusive", "metric_improved_but_measurement_unstable"
        return "supported", "candidate_improved_primary_metric"
    if rejection == "performance_not_improved":
        return "rejected", "correct_but_not_faster_than_safe_baseline"
    if rejection == "missing_comparison_metric":
        return "inconclusive", "missing_comparison_metric"
    return "inconclusive", rejection or "insufficient_evaluator_signal"


def _benchmark_stability(feedback: dict[str, Any]) -> dict[str, Any]:
    profile = _as_dict(feedback.get("performance_profile"))
    promotion = _as_dict(profile.get("promotion_readiness"))
    relative = _as_dict(profile.get("relative_to_safe_baseline"))
    paired = _as_dict(profile.get("paired_comparison"))
    blockers = [str(item) for item in _as_list(promotion.get("blockers")) if str(item).strip()]
    reasons = [str(item) for item in _as_list(paired.get("relative_improvement_reasons")) if str(item).strip()]
    unstable_markers = {
        "paired_measurement_unstable",
        "reference_baseline_claim_not_ready",
        "workload_too_tiny_for_stable_promotion",
        "parent_measurement_not_stable",
        "candidate_measurement_not_stable",
        "pairwise_win_rate_below_threshold",
        "pairwise_relative_speedup_lower_bound_below_threshold",
    }
    explicit_unstable = (
        relative.get("stable_measurement_ready") is False
        or paired.get("stable_relative_measurement_ready") is False
        or bool(set(blockers).intersection(unstable_markers))
        or bool(set(reasons).intersection(unstable_markers))
    )
    stable_measurement_ready = None
    if relative.get("stable_measurement_ready") is not None:
        stable_measurement_ready = relative.get("stable_measurement_ready")
    if paired.get("stable_relative_measurement_ready") is not None:
        stable_measurement_ready = paired.get("stable_relative_measurement_ready")
    return {
        "stable_measurement_ready": stable_measurement_ready,
        "stable_improved": relative.get("stable_improved")
        if relative.get("stable_improved") is not None
        else paired.get("stable_relative_improved"),
        "promotion_ready": promotion.get("ready"),
        "blockers": blockers,
        "relative_improvement_reasons": reasons,
        "requires_rebenchmark": bool(explicit_unstable),
    }


def build_search_hypothesis_outcome(
    *,
    search_hypotheses: dict[str, Any] | None = None,
    optimization_hypothesis: dict[str, Any] | None = None,
    optimization_feedback: dict[str, Any] | None,
    candidate_id: str | None = None,
    parent_candidate_id: str | None = None,
) -> dict[str, Any] | None:
    optimization_hypothesis = _as_dict(optimization_hypothesis)
    search_hypotheses = _as_dict(search_hypotheses) or _search_hypotheses_from_optimization_hypothesis(optimization_hypothesis)
    if not search_hypotheses:
        return None
    feedback = _as_dict(optimization_feedback)
    if not feedback:
        return None
    hypothesis, selected_id = _selected_hypothesis(search_hypotheses)
    if not hypothesis and not selected_id:
        return None
    outcome, reason = _outcome_status(feedback)
    policy = _as_dict(search_hypotheses.get("search_policy"))
    benchmark_stability = _benchmark_stability(feedback)
    provisional_support = bool((feedback.get("accepted") is True or feedback.get("improved") is True) and outcome == "inconclusive")
    requires_rebenchmark = bool(benchmark_stability.get("requires_rebenchmark"))
    return {
        "schema_version": SEARCH_HYPOTHESIS_OUTCOME_SCHEMA_VERSION,
        "hypothesis_id": selected_id,
        "candidate_id": feedback.get("candidate_id") or candidate_id,
        "parent_candidate_id": parent_candidate_id,
        "baseline_candidate_id": feedback.get("baseline_candidate_id"),
        "claim": str(hypothesis.get("claim") or ""),
        "selected_experiments": [str(item) for item in _as_list(hypothesis.get("proposed_experiments"))],
        "exploration_mode": str(policy.get("exploration_mode") or ""),
        "outcome": outcome,
        "reason": reason,
        "correctness_passed": feedback.get("correctness_passed"),
        "accepted": feedback.get("accepted"),
        "improved": feedback.get("improved"),
        "rejection_reason": feedback.get("rejection_reason"),
        "candidate_metric": feedback.get("candidate_metric"),
        "baseline_metric": feedback.get("baseline_metric"),
        "relative_speedup": feedback.get("relative_to_parent_speedup"),
        "benchmark_stability": benchmark_stability,
        "provisional_support": provisional_support,
        "requires_rebenchmark": requires_rebenchmark,
        "prune_next": outcome == "rejected",
        "expand_next": outcome == "supported",
        "implementation_failed": outcome == "implementation_failed",
        "prune_when": deepcopy(_as_list(hypothesis.get("prune_when"))),
        "expand_when": deepcopy(_as_list(hypothesis.get("expand_when"))),
        "new_operator_candidates": deepcopy(_as_list(hypothesis.get("new_operator_candidates"))),
        "optimization_hypothesis": _compact_optimization_hypothesis(optimization_hypothesis),
    }
