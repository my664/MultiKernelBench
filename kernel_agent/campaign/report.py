from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any


def _history(run_state: dict[str, Any]) -> list[dict[str, Any]]:
    return [entry for entry in run_state.get("history") or [] if isinstance(entry, dict)]


def _latest_rebenchmark(run_state: dict[str, Any]) -> dict[str, Any]:
    latest = run_state.get("latest_rebenchmark")
    return latest if isinstance(latest, dict) else {}


def _operator_id(entry: dict[str, Any]) -> str | None:
    for source in (
        entry,
        entry.get("candidate_plan") if isinstance(entry.get("candidate_plan"), dict) else {},
        entry.get("agent_decision") if isinstance(entry.get("agent_decision"), dict) else {},
    ):
        if not isinstance(source, dict):
            continue
        application = source.get("operator_application")
        if isinstance(application, dict):
            return application.get("operator_id") or application.get("variation_operator_id")
        if source.get("operator_id"):
            return str(source.get("operator_id"))
    return None


def _failure_category(entry: dict[str, Any]) -> str | None:
    if str(entry.get("status") or "") == "success":
        return None
    candidate = entry.get("candidate") if isinstance(entry.get("candidate"), dict) else {}
    payload = candidate.get("payload") if isinstance(candidate.get("payload"), dict) else {}
    return (
        entry.get("error_category")
        or candidate.get("error_category")
        or payload.get("error_category")
        or entry.get("status")
        or "failed"
    )


def _hypothesis_outcomes(run_state: dict[str, Any]) -> Counter:
    counter: Counter = Counter()
    for entry in _history(run_state):
        outcome = entry.get("search_hypothesis_outcome")
        if isinstance(outcome, dict):
            counter[str(outcome.get("outcome") or "unknown")] += 1
    ledger = run_state.get("hypothesis_ledger") if isinstance(run_state.get("hypothesis_ledger"), dict) else {}
    for entry in ledger.get("entries") or []:
        if isinstance(entry, dict) and entry.get("status"):
            counter[str(entry.get("status"))] += 1
    return counter


def _task_report(item: dict[str, Any], run_state: dict[str, Any]) -> dict[str, Any]:
    history = _history(run_state)
    latest = _latest_rebenchmark(run_state)
    summary = latest.get("summary") if isinstance(latest.get("summary"), dict) else {}
    failure_counts = Counter(category for category in (_failure_category(entry) for entry in history) if category)
    operator_counts = Counter(operator for operator in (_operator_id(entry) for entry in history) if operator)
    item_summary = item.get("summary") if isinstance(item.get("summary"), dict) else {}
    return {
        "schema_version": "campaign_task_report_v1",
        "item_id": item.get("item_id"),
        "task_name": item.get("task_name"),
        "language": item.get("language"),
        "objective": item.get("objective"),
        "status": item.get("status"),
        "session_status": item_summary.get("session_status"),
        "best_correct_candidate_id": item_summary.get("best_correct_candidate_id")
        or (run_state.get("active_population_summary") or {}).get("best_correct_candidate_id")
        if isinstance(run_state.get("active_population_summary"), dict)
        else item_summary.get("best_correct_candidate_id"),
        "candidate_counts": {
            "history_entries": len(history),
            "success": sum(1 for entry in history if entry.get("status") == "success"),
            "failed": sum(1 for entry in history if entry.get("status") != "success"),
        },
        "failure_counts": dict(failure_counts),
        "hypothesis_outcomes": dict(_hypothesis_outcomes(run_state)),
        "operator_counts": dict(operator_counts),
        "rebenchmark_count": len(run_state.get("rebenchmark_history") or item_summary.get("benchmarks") or []),
        "latest_metrics": {
            "candidate_id": latest.get("candidate_id"),
            "latency_mean": summary.get("latency_mean"),
            "speedup_mean": summary.get("speedup_mean"),
            "effective_bandwidth_gbps_mean": summary.get("effective_bandwidth_gbps_mean"),
            "performance_claim_ready": summary.get("performance_claim_ready"),
            "stable_measurement_ready": summary.get("stable_measurement_ready"),
        },
        "claim_readiness": {
            "performance_claim_ready": summary.get("performance_claim_ready"),
            "reasons": list(summary.get("performance_claim_reasons") or []),
            "improvement_status": item_summary.get("performance_improvement_status"),
        },
    }


def build_campaign_report(
    campaign_state: dict[str, Any],
    queue: dict[str, Any],
    run_states: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    items = [item for item in queue.get("items") or [] if isinstance(item, dict)]
    task_reports = [_task_report(item, run_states.get(str(item.get("item_id")), {})) for item in items]
    totals = Counter(str(item.get("status") or "unknown") for item in items)
    claim_ready_count = sum(
        1 for report in task_reports if report.get("claim_readiness", {}).get("performance_claim_ready") is True
    )
    supported_hypotheses = sum(report.get("hypothesis_outcomes", {}).get("supported", 0) for report in task_reports)
    rejected_hypotheses = sum(report.get("hypothesis_outcomes", {}).get("rejected", 0) for report in task_reports)
    return {
        "schema_version": "campaign_report_v1",
        "campaign_id": campaign_state.get("campaign_id") or queue.get("campaign_id"),
        "campaign_status": campaign_state.get("status"),
        "totals": {
            "items": len(items),
            "pending": totals.get("pending", 0),
            "running": totals.get("running", 0),
            "completed": totals.get("completed", 0),
            "failed": totals.get("failed", 0),
            "paused": totals.get("paused", 0),
            "archived": totals.get("archived", 0),
        },
        "paper_summary": {
            "claim_ready_task_count": claim_ready_count,
            "supported_hypothesis_count": supported_hypotheses,
            "rejected_hypothesis_count": rejected_hypotheses,
            "tasks_with_correct_candidate": sum(1 for report in task_reports if report.get("best_correct_candidate_id")),
            "main_risks": _main_risks(task_reports),
        },
        "task_reports": task_reports,
        "raw_campaign_state": deepcopy(campaign_state),
    }


def _main_risks(task_reports: list[dict[str, Any]]) -> list[str]:
    risks: list[str] = []
    if any(report.get("candidate_counts", {}).get("success", 0) == 0 for report in task_reports):
        risks.append("some_tasks_have_no_correct_candidate")
    if any(report.get("latest_metrics", {}).get("stable_measurement_ready") is False for report in task_reports):
        risks.append("some_measurements_are_unstable")
    if not any(report.get("claim_readiness", {}).get("performance_claim_ready") is True for report in task_reports):
        risks.append("no_task_has_claim_ready_speedup")
    return risks
