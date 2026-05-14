from __future__ import annotations

from copy import deepcopy
from typing import Any


LINEAGE_STATE_MACHINE_SCHEMA_VERSION = "lineage_state_machine_v1"


def _candidate_ids(values: Any) -> set[str]:
    return {str(value) for value in (values or []) if value}


def _nearest_blocking_ancestor(candidate_id: str, parent_by_id: dict[str, str | None], blocked_ids: set[str]) -> str | None:
    parent_id = parent_by_id.get(candidate_id)
    while parent_id:
        if parent_id in blocked_ids:
            return parent_id
        parent_id = parent_by_id.get(parent_id)
    return None


def _correctness_state(candidate: dict[str, Any]) -> str:
    summary = candidate.get("evaluation_summary") if isinstance(candidate.get("evaluation_summary"), dict) else {}
    status = summary.get("status") or candidate.get("status")
    if summary.get("correctness_passed") is True:
        return "correct"
    if status in {"compile_failed", "precheck_failed"}:
        return "compile_failed"
    if status == "correctness_failed":
        return "correctness_failed"
    return str(status or "unknown")


def _benchmark_executed(candidate: dict[str, Any]) -> bool:
    summary = candidate.get("evaluation_summary") if isinstance(candidate.get("evaluation_summary"), dict) else {}
    benchmark = summary.get("benchmark") if isinstance(summary.get("benchmark"), dict) else {}
    return benchmark.get("executed") is True


def _promotion_history_by_candidate(rebenchmark_history: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    ledgers: dict[str, dict[str, Any]] = {}
    historical_latency_by_candidate: dict[str, float] = {}

    def numeric(value: Any) -> float | None:
        if isinstance(value, (int, float)):
            return float(value)
        return None

    for entry in rebenchmark_history or []:
        if not isinstance(entry, dict):
            continue
        paired = entry.get("paired_comparison") if isinstance(entry.get("paired_comparison"), dict) else {}
        candidate_id = str(paired.get("candidate_id") or entry.get("candidate_id") or "")
        if not candidate_id:
            continue
        summary = entry.get("summary") if isinstance(entry.get("summary"), dict) else {}
        candidate_latency = numeric(summary.get("latency_mean"))
        if candidate_latency is None and paired:
            candidate_latency = numeric(paired.get("candidate_latency_mean"))
        ledger = ledgers.setdefault(
            candidate_id,
            {
                "promotion_evidence_event_count": 0,
                "paired_improved_count": 0,
                "paired_rejected_count": 0,
                "paired_unconfirmed_count": 0,
                "baseline_claim_ready_count": 0,
                "promotion_contradiction_reasons": [],
                "latest_rebenchmark_iteration": None,
                "latest_rebenchmark_summary_path": None,
                "latest_relative_speedup_mean": None,
                "latest_pairwise_win_rate": None,
                "candidate_latency_mean": None,
                "historical_parent_candidate_id": None,
                "historical_parent_latency_mean": None,
            },
        )
        ledger["promotion_evidence_event_count"] += 1
        ledger["latest_rebenchmark_iteration"] = entry.get("iteration")
        ledger["latest_rebenchmark_summary_path"] = entry.get("summary_path")
        if summary.get("performance_claim_ready") is True:
            ledger["baseline_claim_ready_count"] += 1
        if candidate_latency is not None:
            ledger["candidate_latency_mean"] = round(candidate_latency, 6)
        if not paired:
            if candidate_latency is not None:
                prior_latency = historical_latency_by_candidate.get(candidate_id)
                if prior_latency is None or candidate_latency < prior_latency:
                    historical_latency_by_candidate[candidate_id] = candidate_latency
            continue
        ledger["latest_relative_speedup_mean"] = paired.get("relative_speedup_mean")
        ledger["latest_pairwise_win_rate"] = paired.get("pairwise_win_rate")
        paired_ready = paired.get("stable_relative_measurement_ready")
        paired_improved = paired.get("stable_relative_improved")
        parent_candidate_id = str(paired.get("parent_candidate_id") or "")
        historical_parent_latency = historical_latency_by_candidate.get(parent_candidate_id)
        if (
            paired_ready is True
            and paired_improved is True
            and candidate_latency is not None
            and historical_parent_latency is not None
            and candidate_latency > historical_parent_latency
        ):
            ledger["promotion_contradiction_reasons"].append("slower_than_historical_parent_latency")
            ledger["historical_parent_candidate_id"] = parent_candidate_id
            ledger["historical_parent_latency_mean"] = round(historical_parent_latency, 6)
        if paired_ready is True and paired_improved is True:
            ledger["paired_improved_count"] += 1
        elif paired_ready is True and paired_improved is False:
            ledger["paired_rejected_count"] += 1
            if ledger["paired_improved_count"] > 0:
                ledger["promotion_contradiction_reasons"].append("later_paired_rejected_after_improvement")
            for reason in paired.get("relative_improvement_reasons") or []:
                ledger["promotion_contradiction_reasons"].append(str(reason))
        else:
            ledger["paired_unconfirmed_count"] += 1
        if candidate_latency is not None:
            prior_latency = historical_latency_by_candidate.get(candidate_id)
            if prior_latency is None or candidate_latency < prior_latency:
                historical_latency_by_candidate[candidate_id] = candidate_latency
    for ledger in ledgers.values():
        ledger["promotion_contradiction_reasons"] = sorted(set(ledger["promotion_contradiction_reasons"]))
    return ledgers


def _history_evidence_state(history: dict[str, Any]) -> str | None:
    if not history:
        return None
    if history.get("promotion_contradiction_reasons"):
        return "contradicted_by_later_rebench"
    if int(history.get("baseline_claim_ready_count") or 0) > 0:
        return "baseline_claim_ready"
    if int(history.get("paired_improved_count") or 0) >= 2:
        return "multi_paired_improved"
    if int(history.get("paired_improved_count") or 0) == 1:
        return "single_paired_improved"
    if int(history.get("paired_rejected_count") or 0) > 0:
        return "paired_rejected"
    if int(history.get("paired_unconfirmed_count") or 0) > 0:
        return "paired_unconfirmed"
    return None


def unsafe_promotion_evidence_candidate_ids(
    store,
    *,
    optimization_feedback_by_candidate_id: dict[str, Any] | None = None,
    rebenchmark_history: list[dict[str, Any]] | None = None,
) -> list[str]:
    unsafe_states = {"paired_rejected", "contradicted_by_later_rebench"}
    feedback_by_id = (
        optimization_feedback_by_candidate_id
        if isinstance(optimization_feedback_by_candidate_id, dict)
        else {}
    )
    history_by_id = _promotion_history_by_candidate(rebenchmark_history)
    excluded = []
    for candidate in store.list_candidates():
        candidate_id = str(candidate.get("candidate_id") or "")
        if not candidate_id:
            continue
        evidence = _promotion_evidence(
            candidate,
            feedback_by_id.get(candidate_id),
            history_by_id.get(candidate_id),
        )
        if evidence.get("promotion_evidence_state") in unsafe_states:
            excluded.append(candidate_id)
    return excluded


def _promotion_evidence(
    candidate: dict[str, Any],
    feedback: dict[str, Any] | None,
    history: dict[str, Any] | None,
) -> dict[str, Any]:
    feedback = feedback if isinstance(feedback, dict) else {}
    history = history if isinstance(history, dict) else {}
    profile = feedback.get("performance_profile") if isinstance(feedback.get("performance_profile"), dict) else {}
    candidate_metrics = (
        profile.get("candidate_metrics") if isinstance(profile.get("candidate_metrics"), dict) else {}
    )
    promotion = (
        profile.get("promotion_readiness") if isinstance(profile.get("promotion_readiness"), dict) else {}
    )
    paired = profile.get("paired_comparison") if isinstance(profile.get("paired_comparison"), dict) else {}
    baseline_claim_ready = candidate_metrics.get("performance_claim_ready") is True
    promotion_ready = promotion.get("ready")
    blockers = [str(blocker) for blocker in (promotion.get("blockers") or [])]
    paired_ready = paired.get("stable_relative_measurement_ready")
    paired_improved = paired.get("stable_relative_improved")

    history_state = _history_evidence_state(history)
    if history_state:
        evidence_state = history_state
    elif feedback.get("contradicted_by_later_rebench") is True:
        evidence_state = "contradicted_by_later_rebench"
    elif baseline_claim_ready:
        evidence_state = "baseline_claim_ready"
    elif paired_ready is True and paired_improved is True:
        evidence_state = "single_paired_improved"
    elif paired_ready is True and paired_improved is False:
        evidence_state = "paired_rejected"
    elif paired:
        evidence_state = "paired_unconfirmed"
    elif _benchmark_executed(candidate):
        evidence_state = "single_benchmarked"
    elif _correctness_state(candidate) == "correct":
        evidence_state = "correct_only"
    else:
        evidence_state = "unbenchmarked"

    return {
        "promotion_evidence_state": evidence_state,
        "promotion_ready": promotion_ready if promotion_ready is not None else baseline_claim_ready,
        "promotion_blockers": blockers,
        "baseline_claim_ready": baseline_claim_ready,
        "paired_stable_relative_measurement_ready": paired_ready,
        "paired_stable_relative_improved": paired_improved,
        "relative_speedup_mean": history.get("latest_relative_speedup_mean", paired.get("relative_speedup_mean")),
        "pairwise_win_rate": history.get("latest_pairwise_win_rate", paired.get("pairwise_win_rate")),
        "promotion_evidence_event_count": int(history.get("promotion_evidence_event_count") or 0),
        "paired_improved_count": int(history.get("paired_improved_count") or 0),
        "paired_rejected_count": int(history.get("paired_rejected_count") or 0),
        "paired_unconfirmed_count": int(history.get("paired_unconfirmed_count") or 0),
        "baseline_claim_ready_count": int(history.get("baseline_claim_ready_count") or 0),
        "promotion_contradiction_reasons": list(history.get("promotion_contradiction_reasons") or []),
        "latest_rebenchmark_iteration": history.get("latest_rebenchmark_iteration"),
        "latest_rebenchmark_summary_path": history.get("latest_rebenchmark_summary_path"),
        "candidate_latency_mean": history.get("candidate_latency_mean"),
        "historical_parent_candidate_id": history.get("historical_parent_candidate_id"),
        "historical_parent_latency_mean": history.get("historical_parent_latency_mean"),
    }


def build_lineage_state_machine(
    store,
    *,
    active_candidate_ids: list[str] | None = None,
    survivor_candidate_ids: list[str] | None = None,
    archived_candidate_ids: list[str] | None = None,
    promoted_candidate_ids: list[str] | None = None,
    discarded_candidate_ids: list[str] | None = None,
    held_candidate_ids: list[str] | None = None,
    explicit_excluded_candidate_ids: list[str] | None = None,
    expanded_excluded_candidate_ids: list[str] | None = None,
    seed_candidate_ids: list[str] | None = None,
    best_candidate_id: str | None = None,
    latest_candidate_ids: list[str] | None = None,
    optimization_feedback_by_candidate_id: dict[str, Any] | None = None,
    rebenchmark_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    candidates = store.list_candidates()
    active_ids = _candidate_ids(active_candidate_ids)
    survivor_ids = _candidate_ids(survivor_candidate_ids)
    archived_ids = _candidate_ids(archived_candidate_ids)
    promoted_ids = _candidate_ids(promoted_candidate_ids)
    discarded_ids = _candidate_ids(discarded_candidate_ids)
    held_ids = _candidate_ids(held_candidate_ids)
    explicit_excluded_ids = _candidate_ids(explicit_excluded_candidate_ids)
    expanded_excluded_ids = _candidate_ids(expanded_excluded_candidate_ids)
    seed_ids = _candidate_ids(seed_candidate_ids)
    latest_ids = _candidate_ids(latest_candidate_ids)
    optimization_feedback_by_candidate_id = (
        optimization_feedback_by_candidate_id
        if isinstance(optimization_feedback_by_candidate_id, dict)
        else {}
    )
    promotion_history_by_candidate = _promotion_history_by_candidate(rebenchmark_history)
    parent_by_id = {
        str(candidate.get("candidate_id")): candidate.get("parent_candidate_id")
        for candidate in candidates
        if candidate.get("candidate_id")
    }
    candidate_states: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id"))
        parent_candidate_id = candidate.get("parent_candidate_id")
        blocked_by_candidate_id = None

        if candidate_id in explicit_excluded_ids:
            lineage_state = "excluded_branch_root"
            blocked_by_candidate_id = candidate_id
        elif candidate_id in expanded_excluded_ids:
            lineage_state = "excluded_descendant"
            blocked_by_candidate_id = _nearest_blocking_ancestor(candidate_id, parent_by_id, explicit_excluded_ids)
        elif candidate_id in discarded_ids:
            lineage_state = "rejected_branch_root"
            blocked_by_candidate_id = candidate_id
        elif candidate_id in held_ids:
            lineage_state = "held_for_rebenchmark"
        elif candidate_id in promoted_ids:
            lineage_state = "promoted"
        elif candidate_id in active_ids:
            lineage_state = "active_frontier"
        elif candidate_id in archived_ids:
            lineage_state = "archived"
        else:
            lineage_state = "observed"

        candidate_states[candidate_id] = {
            "candidate_id": candidate_id,
            "parent_candidate_id": parent_candidate_id,
            "generation_round": candidate.get("generation_round"),
            "origin": candidate.get("origin"),
            "strategy": candidate.get("strategy"),
            "lineage_state": lineage_state,
            "correctness_state": _correctness_state(candidate),
            "is_active": candidate_id in active_ids,
            "is_survivor": candidate_id in survivor_ids,
            "is_seed": candidate_id in seed_ids,
            "is_latest": candidate_id in latest_ids,
            "blocked_by_candidate_id": blocked_by_candidate_id,
            **_promotion_evidence(
                candidate,
                optimization_feedback_by_candidate_id.get(candidate_id),
                promotion_history_by_candidate.get(candidate_id),
            ),
        }

    best_to_continue_candidate_id = best_candidate_id if best_candidate_id in active_ids else None
    if best_to_continue_candidate_id is None:
        for candidate_id in seed_candidate_ids or []:
            if str(candidate_id) in active_ids:
                best_to_continue_candidate_id = str(candidate_id)
                break

    return {
        "schema_version": LINEAGE_STATE_MACHINE_SCHEMA_VERSION,
        "best_to_continue_candidate_id": best_to_continue_candidate_id,
        "active_frontier_candidate_ids": list(active_candidate_ids or []),
        "seed_candidate_ids": list(seed_candidate_ids or []),
        "candidates": candidate_states,
        "transition_summary": {
            "promoted_candidate_ids": list(promoted_candidate_ids or []),
            "discarded_candidate_ids": list(discarded_candidate_ids or []),
            "held_candidate_ids": list(held_candidate_ids or []),
            "explicit_excluded_candidate_ids": sorted(explicit_excluded_ids),
            "excluded_candidate_ids": sorted(expanded_excluded_ids),
            "archived_candidate_ids": list(archived_candidate_ids or []),
            "latest_candidate_ids": list(latest_candidate_ids or []),
        },
    }
