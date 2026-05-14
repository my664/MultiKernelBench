from __future__ import annotations

from typing import Any


def _latest_rebenchmark(run_state: dict[str, Any]) -> dict[str, Any]:
    latest = run_state.get("latest_rebenchmark")
    if isinstance(latest, dict):
        return latest
    state = run_state.get("optimization_state") if isinstance(run_state.get("optimization_state"), dict) else {}
    latest = state.get("latest_rebenchmark")
    if isinstance(latest, dict):
        return latest
    history = run_state.get("rebenchmark_history") if isinstance(run_state.get("rebenchmark_history"), list) else []
    if history and isinstance(history[-1], dict):
        return history[-1]
    return {}


def _best_correct_candidate_id(run_state: dict[str, Any]) -> str | None:
    for source in (
        run_state,
        run_state.get("active_selection_summary"),
        run_state.get("active_population_summary"),
        run_state.get("population_summary"),
    ):
        if isinstance(source, dict) and source.get("best_correct_candidate_id"):
            return str(source["best_correct_candidate_id"])
    return None


def _history(run_state: dict[str, Any]) -> list[dict[str, Any]]:
    return [entry for entry in run_state.get("history") or [] if isinstance(entry, dict)]


def _latest_hypothesis_outcome(run_state: dict[str, Any]) -> dict[str, Any]:
    for entry in reversed(_history(run_state)):
        outcome = entry.get("search_hypothesis_outcome")
        if isinstance(outcome, dict):
            return outcome
    ledger = run_state.get("hypothesis_ledger") if isinstance(run_state.get("hypothesis_ledger"), dict) else {}
    entries = ledger.get("entries") if isinstance(ledger.get("entries"), list) else []
    for entry in reversed(entries):
        if isinstance(entry, dict):
            return entry
    return {}


def _failure_count(run_state: dict[str, Any]) -> int:
    count = 0
    for entry in _history(run_state):
        status = str(entry.get("status") or "")
        if status and status != "success":
            count += 1
    return count


def _no_improvement_streak(run_state: dict[str, Any]) -> int:
    streak = 0
    for entry in reversed(_history(run_state)):
        outcome = entry.get("search_hypothesis_outcome")
        if not isinstance(outcome, dict):
            continue
        if outcome.get("outcome") == "supported":
            break
        if outcome.get("outcome") in {"rejected", "inconclusive"}:
            streak += 1
    return streak


def decide_rebenchmark(run_state: dict[str, Any], campaign_item: dict[str, Any]) -> dict[str, Any]:
    best_id = _best_correct_candidate_id(run_state)
    latest = _latest_rebenchmark(run_state)
    summary = latest.get("summary") if isinstance(latest.get("summary"), dict) else {}
    outcome = _latest_hypothesis_outcome(run_state)
    reasons: list[str] = []

    if outcome.get("requires_rebenchmark"):
        reasons.append("hypothesis_requires_rebenchmark")
    if outcome.get("provisional_support"):
        reasons.append("provisional_support_needs_stability")
    if best_id and latest.get("candidate_id") != best_id:
        reasons.append("best_correct_not_rebenchmarked")
    if summary and summary.get("stable_measurement_ready") is False:
        reasons.append("measurement_unstable")
    paired = latest.get("paired_comparison") if isinstance(latest.get("paired_comparison"), dict) else {}
    if paired and paired.get("stable_relative_measurement_ready") is False:
        reasons.append("paired_measurement_unstable")

    return {
        "schema_version": "campaign_rebenchmark_decision_v1",
        "should_rebenchmark": bool(reasons),
        "candidate_id": best_id,
        "latest_rebenchmark_candidate_id": latest.get("candidate_id"),
        "reasons": sorted(set(reasons)),
    }


def decide_stop(
    run_state: dict[str, Any],
    campaign_item: dict[str, Any],
    task_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    latest = _latest_rebenchmark(run_state)
    summary = latest.get("summary") if isinstance(latest.get("summary"), dict) else {}
    task_summary = task_summary if isinstance(task_summary, dict) else {}
    reasons: list[str] = []
    status = "continue"

    if summary.get("performance_claim_ready") is True and campaign_item.get("stable_claim_required", True):
        reasons.append("stable_performance_claim_ready")
        status = "claim_ready"
    if task_summary.get("session_status") in {"external_service_blocked", "no_correct_candidate"}:
        reasons.append(str(task_summary.get("session_status")))
        status = "blocked" if task_summary.get("session_status") == "external_service_blocked" else "failed"
    max_iterations = int(campaign_item.get("max_iterations") or 0)
    attempt_count = int(campaign_item.get("attempt_count") or 0)
    if max_iterations > 0 and attempt_count >= max_iterations and status == "continue":
        reasons.append("max_iterations_reached")
        status = "budget_exhausted"
    max_failures = int(campaign_item.get("max_failures") or 0)
    if max_failures > 0 and _failure_count(run_state) >= max_failures and status == "continue":
        reasons.append("failure_limit_reached")
        status = "failed"
    max_no_improve = int(campaign_item.get("max_no_improvement_streak") or 0)
    if max_no_improve > 0 and _no_improvement_streak(run_state) >= max_no_improve and status == "continue":
        reasons.append("no_improvement_streak_limit_reached")
        status = "plateau"

    return {
        "schema_version": "campaign_stop_decision_v1",
        "should_stop": status != "continue",
        "status": status,
        "reasons": reasons,
    }


def decide_expand(run_state: dict[str, Any], campaign_item: dict[str, Any]) -> dict[str, Any]:
    latest = _latest_rebenchmark(run_state)
    paired = latest.get("paired_comparison") if isinstance(latest.get("paired_comparison"), dict) else {}
    outcome = _latest_hypothesis_outcome(run_state)
    reasons: list[str] = []

    if outcome.get("outcome") == "supported" and outcome.get("expand_next"):
        reasons.append("supported_hypothesis_expand_next")
    if paired.get("stable_relative_improved") is True:
        reasons.append("stable_relative_improvement")
    summary = latest.get("summary") if isinstance(latest.get("summary"), dict) else {}
    if summary.get("performance_claim_ready") is True and summary.get("speedup_mean", 0) and float(summary.get("speedup_mean") or 0) > 1.0:
        reasons.append("claim_ready_speedup")

    return {
        "schema_version": "campaign_expand_decision_v1",
        "should_expand": bool(reasons),
        "reasons": sorted(set(reasons)),
        "source_task_name": campaign_item.get("task_name"),
        "source_item_id": campaign_item.get("item_id"),
    }
