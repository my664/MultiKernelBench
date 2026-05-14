from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any


OPTIMIZATION_STATE_MACHINE_SCHEMA_VERSION = "optimization_state_machine_v1"

STATE_DOMAINS = [
    "candidate_lineage",
    "promotion_evidence",
    "population_frontier",
    "continuation",
    "benchmark_gate",
    "agent_loop",
    "resource_request",
]

UNSAFE_PROMOTION_STATES = {"paired_rejected", "contradicted_by_later_rebench"}


def _lineage_candidates(lineage_state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(lineage_state, dict):
        return {}
    candidates = lineage_state.get("candidates")
    return candidates if isinstance(candidates, dict) else {}


def _state_counts(candidates: dict[str, dict[str, Any]], key: str) -> dict[str, int]:
    return dict(Counter(str(candidate.get(key) or "unknown") for candidate in candidates.values()))


def _unsafe_candidate_ids(candidates: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(
        str(candidate_id)
        for candidate_id, candidate in candidates.items()
        if candidate.get("promotion_evidence_state") in UNSAFE_PROMOTION_STATES
    )


def _population_state(active_candidate_ids: list[str], unsafe_candidate_ids: list[str]) -> str:
    if not active_candidate_ids:
        return "no_active_frontier"
    active_set = {str(candidate_id) for candidate_id in active_candidate_ids}
    unsafe_set = {str(candidate_id) for candidate_id in unsafe_candidate_ids}
    if active_set and active_set <= unsafe_set:
        return "active_frontier_blocked"
    return "has_active_frontier"


def _continuation_state(best_to_continue_candidate_id: Any, unsafe_candidate_ids: list[str], active_candidate_ids: list[str]) -> str:
    if not best_to_continue_candidate_id:
        return "no_safe_continuation"
    if str(best_to_continue_candidate_id) in {str(candidate_id) for candidate_id in unsafe_candidate_ids}:
        return "blocked_by_promotion_evidence"
    if best_to_continue_candidate_id in active_candidate_ids:
        return "continue_from_best_to_continue"
    return "continue_from_safe_checkpoint"


def _benchmark_gate_state(candidates: dict[str, dict[str, Any]]) -> str:
    promotion_states = {str(candidate.get("promotion_evidence_state") or "") for candidate in candidates.values()}
    if "contradicted_by_later_rebench" in promotion_states:
        return "contradicted_by_history"
    if "paired_rejected" in promotion_states:
        return "paired_rejected"
    if "paired_unconfirmed" in promotion_states:
        return "paired_unconfirmed"
    if "baseline_claim_ready" in promotion_states:
        return "claim_ready"
    if "multi_paired_improved" in promotion_states:
        return "multi_paired_improved"
    if "single_paired_improved" in promotion_states:
        return "single_paired_improved"
    if "single_benchmarked" in promotion_states:
        return "single_benchmarked"
    return "unbenchmarked"


def _resource_request_state(resource_execution: dict[str, Any] | None = None) -> str:
    if not isinstance(resource_execution, dict):
        return "not_requested"
    entries = resource_execution.get("entries")
    if not entries:
        return "not_requested"
    ok_values = [entry.get("ok") for entry in entries if isinstance(entry, dict)]
    if ok_values and all(value is True for value in ok_values):
        return "completed"
    if any(value is True for value in ok_values):
        return "partially_failed"
    return "failed"


def _agent_loop_state(*, terminal: bool | None = None, final_status: str | None = None, pending_origin: str | None = None) -> str:
    if terminal:
        if final_status == "success":
            return "terminal_success"
        if final_status == "external_service_failed":
            return "paused_external_service"
        return "terminal_stopped"
    if pending_origin == "optimize":
        return "ready_for_optimization_agent_step"
    return "ready_for_next_agent_step"


def build_optimization_state_machine(
    *,
    lineage_state: dict[str, Any] | None,
    active_candidate_ids: list[str] | None = None,
    excluded_candidate_ids: list[str] | None = None,
    held_candidate_ids: list[str] | None = None,
    promoted_candidate_ids: list[str] | None = None,
    discarded_candidate_ids: list[str] | None = None,
    resource_execution: dict[str, Any] | None = None,
    terminal: bool | None = None,
    final_status: str | None = None,
    pending_origin: str | None = None,
) -> dict[str, Any]:
    candidates = _lineage_candidates(lineage_state)
    active_candidate_ids = [str(candidate_id) for candidate_id in (active_candidate_ids or []) if candidate_id]
    unsafe_ids = sorted(set(_unsafe_candidate_ids(candidates)) | {str(value) for value in (excluded_candidate_ids or []) if value})
    best_to_continue_candidate_id = (
        lineage_state.get("best_to_continue_candidate_id") if isinstance(lineage_state, dict) else None
    )

    return {
        "schema_version": OPTIMIZATION_STATE_MACHINE_SCHEMA_VERSION,
        "state_domains": list(STATE_DOMAINS),
        "candidate_lineage_state_counts": _state_counts(candidates, "lineage_state"),
        "promotion_state_counts": _state_counts(candidates, "promotion_evidence_state"),
        "population_state": _population_state(active_candidate_ids, unsafe_ids),
        "continuation_state": _continuation_state(best_to_continue_candidate_id, unsafe_ids, active_candidate_ids),
        "benchmark_gate_state": _benchmark_gate_state(candidates),
        "agent_loop_state": _agent_loop_state(terminal=terminal, final_status=final_status, pending_origin=pending_origin),
        "resource_request_state": _resource_request_state(resource_execution),
        "best_to_continue_candidate_id": best_to_continue_candidate_id,
        "active_candidate_ids": active_candidate_ids,
        "unsafe_candidate_ids": unsafe_ids,
        "held_candidate_ids": list(held_candidate_ids or []),
        "promoted_candidate_ids": list(promoted_candidate_ids or []),
        "discarded_candidate_ids": list(discarded_candidate_ids or []),
        "transition_guards": {
            "unsafe_promotion_states": sorted(UNSAFE_PROMOTION_STATES),
            "exclude_unsafe_from_active_frontier": True,
            "fallback_to_best_to_continue": True,
        },
        "lineage_state_ref": {
            "schema_version": lineage_state.get("schema_version") if isinstance(lineage_state, dict) else None,
            "candidate_count": len(candidates),
        },
        "resource_execution": deepcopy(resource_execution) if isinstance(resource_execution, dict) else None,
    }
