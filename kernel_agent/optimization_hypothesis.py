from __future__ import annotations

from copy import deepcopy
from typing import Any


OPTIMIZATION_HYPOTHESIS_STATE_SCHEMA_VERSION = "optimization_hypothesis_state_v1"
HYPOTHESIS_LEDGER_SCHEMA_VERSION = "hypothesis_ledger_v1"


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _selected_hypothesis(search_hypotheses: dict[str, Any]) -> dict[str, Any]:
    policy = _as_dict(search_hypotheses.get("search_policy"))
    selected_id = str(policy.get("next_hypothesis_id") or "").strip()
    hypotheses = [item for item in _as_list(search_hypotheses.get("hypotheses")) if isinstance(item, dict)]
    if selected_id:
        for hypothesis in hypotheses:
            if str(hypothesis.get("hypothesis_id") or "").strip() == selected_id:
                return deepcopy(hypothesis)
    return deepcopy(hypotheses[0]) if hypotheses else {}


def _selected_operator_candidate(hypothesis: dict[str, Any]) -> dict[str, Any]:
    for candidate in _as_list(hypothesis.get("new_operator_candidates")):
        if isinstance(candidate, dict):
            return deepcopy(candidate)
    return {}


def _compact_prior_outcome(outcome: Any) -> dict[str, Any] | None:
    if not isinstance(outcome, dict):
        return None
    compact = {
        key: deepcopy(outcome[key])
        for key in (
            "hypothesis_id",
            "outcome",
            "reason",
            "influence",
            "candidate_id",
            "relative_speedup",
            "prune_next",
            "expand_next",
            "implementation_failed",
            "requires_rebenchmark",
            "provisional_support",
        )
        if key in outcome
    }
    return compact or None


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if str(item).strip()]


def _unique_append(values: list[Any], item: Any) -> list[Any]:
    if item is None:
        return values
    text = str(item).strip()
    if not text or text in {str(value) for value in values}:
        return values
    values.append(text)
    return values


def _compact_hypothesis_for_ledger(state: dict[str, Any]) -> dict[str, Any]:
    hypothesis = _as_dict(state.get("selected_hypothesis"))
    return {
        key: deepcopy(hypothesis[key])
        for key in (
            "hypothesis_id",
            "claim",
            "expected_signal",
            "prune_when",
            "expand_when",
            "risks",
            "proposed_experiments",
            "new_operator_candidates",
        )
        if key in hypothesis
    }


def _status_from_outcome(outcome: dict[str, Any] | None, *, has_selected_hypothesis: bool) -> str:
    outcome = _as_dict(outcome)
    value = str(outcome.get("outcome") or "").strip()
    if value == "supported":
        return "supported"
    if value == "rejected":
        return "rejected"
    if value == "implementation_failed":
        return "implementation_failed"
    if value == "inconclusive":
        return "inconclusive"
    return "selected" if has_selected_hypothesis else "unknown"


def _next_actions_for_status(status: str, outcome: dict[str, Any] | None) -> list[str]:
    outcome = _as_dict(outcome)
    if status == "supported":
        return ["expand", "branch"]
    if status == "rejected":
        return ["prune", "mutate", "abandon"]
    if status == "implementation_failed":
        return ["mutate", "abandon"]
    if status == "inconclusive":
        if outcome.get("requires_rebenchmark"):
            return ["rebenchmark", "branch"]
        if outcome.get("provisional_support"):
            return ["rebenchmark", "expand"]
        return ["branch", "mutate"]
    if status == "selected":
        return ["evaluate"]
    return ["branch"]


def _recommended_action(status: str, next_actions: list[str], outcome: dict[str, Any] | None) -> str:
    outcome = _as_dict(outcome)
    if status == "supported":
        return "expand"
    if status == "rejected":
        return "mutate"
    if status == "implementation_failed":
        return "mutate"
    if status == "inconclusive" and outcome.get("requires_rebenchmark"):
        return "rebenchmark"
    return next_actions[0] if next_actions else "branch"


def _new_ledger_entry(hypothesis_id: str, state: dict[str, Any]) -> dict[str, Any]:
    hypothesis = _compact_hypothesis_for_ledger(state)
    return {
        "schema_version": "hypothesis_ledger_entry_v1",
        "hypothesis_id": hypothesis_id,
        "claim": str(hypothesis.get("claim") or ""),
        "status": "selected",
        "selected_count": 0,
        "outcome_count": 0,
        "candidate_ids": [],
        "parent_candidate_ids": [],
        "operator_ids": [],
        "latest_outcome": None,
        "latest_reason": "",
        "requires_rebenchmark": False,
        "provisional_support": False,
        "next_allowed_actions": ["evaluate"],
        "recommended_action": "evaluate",
        "hypothesis": hypothesis,
        "events": [],
    }


def _hypothesis_id_from_state_or_outcome(state: dict[str, Any], outcome: dict[str, Any]) -> str:
    return str(
        outcome.get("hypothesis_id")
        or state.get("selected_hypothesis_id")
        or _as_dict(state.get("selected_hypothesis")).get("hypothesis_id")
        or ""
    ).strip()


def _ledger_summary(hypotheses: dict[str, Any]) -> dict[str, int]:
    summary = {
        "total": 0,
        "selected": 0,
        "supported": 0,
        "rejected": 0,
        "inconclusive": 0,
        "implementation_failed": 0,
        "abandoned": 0,
    }
    for entry in hypotheses.values():
        if not isinstance(entry, dict):
            continue
        summary["total"] += 1
        status = str(entry.get("status") or "")
        if status in summary:
            summary[status] += 1
    return summary


def build_hypothesis_ledger(
    *,
    previous_ledger: dict[str, Any] | None = None,
    optimization_hypothesis: dict[str, Any] | None = None,
    search_hypothesis_outcome: dict[str, Any] | None = None,
) -> dict[str, Any]:
    previous = _as_dict(previous_ledger)
    state = _as_dict(optimization_hypothesis)
    outcome = _as_dict(search_hypothesis_outcome)
    hypotheses = deepcopy(_as_dict(previous.get("hypotheses")))
    ordered_ids = _string_list(previous.get("ordered_hypothesis_ids"))
    hypothesis_id = _hypothesis_id_from_state_or_outcome(state, outcome)
    if not hypothesis_id:
        return {
            "schema_version": HYPOTHESIS_LEDGER_SCHEMA_VERSION,
            "active_hypothesis_id": previous.get("active_hypothesis_id"),
            "ordered_hypothesis_ids": ordered_ids,
            "hypotheses": hypotheses,
            "summary": _ledger_summary(hypotheses),
            "recommended_next": deepcopy(_as_dict(previous.get("recommended_next"))),
        }

    if hypothesis_id not in hypotheses:
        hypotheses[hypothesis_id] = _new_ledger_entry(hypothesis_id, state)
        ordered_ids.append(hypothesis_id)

    entry = hypotheses[hypothesis_id]
    if not isinstance(entry, dict):
        entry = _new_ledger_entry(hypothesis_id, state)
        hypotheses[hypothesis_id] = entry
    if state:
        entry["selected_count"] = int(entry.get("selected_count") or 0) + 1
        hypothesis = _compact_hypothesis_for_ledger(state)
        if hypothesis:
            entry["hypothesis"] = hypothesis
            entry["claim"] = str(hypothesis.get("claim") or entry.get("claim") or "")
    if outcome:
        entry["outcome_count"] = int(entry.get("outcome_count") or 0) + 1
        entry["latest_outcome"] = deepcopy(outcome)
        entry["latest_reason"] = str(outcome.get("reason") or "")
        entry["requires_rebenchmark"] = bool(outcome.get("requires_rebenchmark"))
        entry["provisional_support"] = bool(outcome.get("provisional_support"))
        _unique_append(entry.setdefault("candidate_ids", []), outcome.get("candidate_id"))
        _unique_append(entry.setdefault("parent_candidate_ids", []), outcome.get("parent_candidate_id"))
        for candidate in _as_list(outcome.get("new_operator_candidates")):
            if isinstance(candidate, dict):
                _unique_append(entry.setdefault("operator_ids", []), candidate.get("operator_id"))

    status = _status_from_outcome(outcome, has_selected_hypothesis=bool(state))
    entry["status"] = status
    next_actions = _next_actions_for_status(status, outcome)
    entry["next_allowed_actions"] = next_actions
    entry["recommended_action"] = _recommended_action(status, next_actions, outcome)
    event = {
        "status": status,
        "hypothesis_id": hypothesis_id,
        "candidate_id": outcome.get("candidate_id"),
        "outcome": outcome.get("outcome"),
        "reason": outcome.get("reason"),
        "recommended_action": entry["recommended_action"],
    }
    events = [item for item in _as_list(entry.get("events")) if isinstance(item, dict)]
    events.append(event)
    entry["events"] = events[-12:]

    return {
        "schema_version": HYPOTHESIS_LEDGER_SCHEMA_VERSION,
        "active_hypothesis_id": hypothesis_id,
        "ordered_hypothesis_ids": ordered_ids,
        "hypotheses": hypotheses,
        "summary": _ledger_summary(hypotheses),
        "recommended_next": {
            "hypothesis_id": hypothesis_id,
            "action": entry["recommended_action"],
            "allowed_actions": next_actions,
            "reason": entry.get("latest_reason") or status,
        },
    }


def build_optimization_hypothesis_state(
    *,
    search_hypotheses: dict[str, Any] | None,
    prior_outcomes: list[dict[str, Any]] | None = None,
    source: str = "optimization_explorer_agent",
) -> dict[str, Any]:
    search_hypotheses = _as_dict(search_hypotheses)
    hypothesis = _selected_hypothesis(search_hypotheses)
    policy = deepcopy(_as_dict(search_hypotheses.get("search_policy")))
    selected_id = str(hypothesis.get("hypothesis_id") or policy.get("next_hypothesis_id") or "").strip()
    prior = []
    for outcome in list(_as_list(search_hypotheses.get("prior_outcomes_used"))) + list(prior_outcomes or []):
        compact = _compact_prior_outcome(outcome)
        if compact is not None:
            prior.append(compact)
    return {
        "schema_version": OPTIMIZATION_HYPOTHESIS_STATE_SCHEMA_VERSION,
        "source": source,
        "lifecycle_state": "selected_for_generation" if selected_id else "missing_selected_hypothesis",
        "selected_hypothesis_id": selected_id,
        "selected_hypothesis": hypothesis,
        "selected_operator_candidate": _selected_operator_candidate(hypothesis),
        "search_policy": policy,
        "prior_outcomes": prior[:8],
        "all_hypothesis_ids": [
            str(item.get("hypothesis_id") or "")
            for item in _as_list(search_hypotheses.get("hypotheses"))
            if isinstance(item, dict) and str(item.get("hypothesis_id") or "").strip()
        ],
    }


def attach_optimization_hypothesis_to_feedback(
    feedback: dict[str, Any] | None,
    *,
    search_hypotheses: dict[str, Any] | None,
    prior_outcomes: list[dict[str, Any]] | None = None,
    source: str = "optimization_explorer_agent",
) -> dict[str, Any]:
    updated = deepcopy(feedback) if isinstance(feedback, dict) else {}
    state = build_optimization_hypothesis_state(
        search_hypotheses=search_hypotheses,
        prior_outcomes=prior_outcomes,
        source=source,
    )
    updated["optimization_hypothesis"] = deepcopy(state)
    evidence_packet = updated.get("evidence_packet")
    if isinstance(evidence_packet, dict):
        evidence_packet.setdefault("agent_trace", {})["optimization_hypothesis"] = deepcopy(state)
    return updated
