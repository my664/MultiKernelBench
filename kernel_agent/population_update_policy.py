from __future__ import annotations

from kernel_agent.population_view import PopulationView
from kernel_agent.selection_policy import rank_population_candidates, select_seed_candidates
from kernel_agent.lineage_state_machine import build_lineage_state_machine, unsafe_promotion_evidence_candidate_ids
from kernel_agent.optimization_state_machine import build_optimization_state_machine


def _normalized_survivor_limit(value, population_size):
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = min(3, population_size) if population_size > 0 else 0
    if population_size <= 0:
        return 0
    return max(1, min(value, population_size))


def _expand_excluded_candidate_ids(store, excluded_candidate_ids):
    excluded = {str(candidate_id) for candidate_id in (excluded_candidate_ids or []) if candidate_id}
    if not excluded:
        return set()
    candidates = store.list_candidates()
    parent_by_candidate_id = {
        candidate.get("candidate_id"): candidate.get("parent_candidate_id")
        for candidate in candidates
        if candidate.get("candidate_id")
    }

    changed = True
    while changed:
        changed = False
        for candidate_id, parent_candidate_id in parent_by_candidate_id.items():
            if candidate_id in excluded:
                continue
            if parent_candidate_id in excluded:
                excluded.add(candidate_id)
                changed = True
    return excluded


def update_population_state(
    store,
    *,
    island_id=None,
    survivor_limit=3,
    current_active_candidate_ids=None,
    latest_candidate_ids=None,
    optimization_feedback_by_candidate_id=None,
    excluded_candidate_ids=None,
    rebenchmark_history=None,
):
    global_population = PopulationView.from_store(store, island_id=island_id, label=island_id or "global")
    ranked_candidates = rank_population_candidates(global_population)
    optimization_feedback_by_candidate_id = (
        optimization_feedback_by_candidate_id if isinstance(optimization_feedback_by_candidate_id, dict) else {}
    )
    promoted_candidate_ids = []
    discarded_candidate_ids = []
    held_candidate_ids = []
    for candidate_id, feedback in optimization_feedback_by_candidate_id.items():
        if not isinstance(feedback, dict):
            continue
        policy = feedback.get("optimization_policy") if isinstance(feedback.get("optimization_policy"), dict) else {}
        candidate_action = policy.get("candidate_action")
        if candidate_action == "promote_candidate" and feedback.get("accepted") is True:
            promoted_candidate_ids.append(candidate_id)
        elif candidate_action == "hold_candidate_for_rebenchmark":
            held_candidate_ids.append(candidate_id)
        elif candidate_action == "discard_candidate" or feedback.get("accepted") is False:
            discarded_candidate_ids.append(candidate_id)

    discarded_candidate_id_set = set(discarded_candidate_ids)
    held_candidate_id_set = set(held_candidate_ids)
    explicit_excluded_candidate_ids = {str(candidate_id) for candidate_id in (excluded_candidate_ids or []) if candidate_id}
    promotion_excluded_candidate_ids = unsafe_promotion_evidence_candidate_ids(
        store,
        optimization_feedback_by_candidate_id=optimization_feedback_by_candidate_id,
        rebenchmark_history=rebenchmark_history,
    )
    explicit_excluded_candidate_ids.update(promotion_excluded_candidate_ids)
    excluded_candidate_id_set = _expand_excluded_candidate_ids(store, explicit_excluded_candidate_ids)
    ranked_survivor_candidates = [
        candidate
        for candidate in ranked_candidates
        if candidate["candidate_id"] not in discarded_candidate_id_set
        and candidate["candidate_id"] not in held_candidate_id_set
        and candidate["candidate_id"] not in excluded_candidate_id_set
    ]
    resolved_survivor_limit = _normalized_survivor_limit(survivor_limit, len(ranked_candidates))
    survivor_candidate_ids = [candidate["candidate_id"] for candidate in ranked_survivor_candidates[:resolved_survivor_limit]]
    active_population = PopulationView(
        store,
        candidate_ids=survivor_candidate_ids,
        island_id=island_id,
        label=f"{island_id or 'global'}-active",
    )
    best_candidate_id = survivor_candidate_ids[0] if survivor_candidate_ids else None
    seed_candidate_ids = [candidate["candidate_id"] for candidate in select_seed_candidates(active_population, limit=3)]
    all_candidate_ids = [candidate["candidate_id"] for candidate in global_population.list_candidates()]
    archived_candidate_ids = [candidate_id for candidate_id in all_candidate_ids if candidate_id not in set(survivor_candidate_ids)]

    lineage_state = build_lineage_state_machine(
        store,
        active_candidate_ids=survivor_candidate_ids,
        survivor_candidate_ids=survivor_candidate_ids,
        archived_candidate_ids=archived_candidate_ids,
        promoted_candidate_ids=promoted_candidate_ids,
        discarded_candidate_ids=discarded_candidate_ids,
        held_candidate_ids=held_candidate_ids,
        explicit_excluded_candidate_ids=sorted(explicit_excluded_candidate_ids),
        expanded_excluded_candidate_ids=sorted(excluded_candidate_id_set),
        seed_candidate_ids=seed_candidate_ids,
        best_candidate_id=best_candidate_id,
        latest_candidate_ids=latest_candidate_ids,
        optimization_feedback_by_candidate_id=optimization_feedback_by_candidate_id,
        rebenchmark_history=rebenchmark_history,
    )
    optimization_state_machine = build_optimization_state_machine(
        lineage_state=lineage_state,
        active_candidate_ids=survivor_candidate_ids,
        excluded_candidate_ids=sorted(excluded_candidate_id_set),
        held_candidate_ids=held_candidate_ids,
        promoted_candidate_ids=promoted_candidate_ids,
        discarded_candidate_ids=discarded_candidate_ids,
    )

    return {
        "island_id": island_id or "default",
        "survivor_limit": resolved_survivor_limit,
        "current_active_candidate_ids": list(current_active_candidate_ids or []),
        "latest_candidate_ids": list(latest_candidate_ids or []),
        "active_candidate_ids": survivor_candidate_ids,
        "survivor_candidate_ids": survivor_candidate_ids,
        "archived_candidate_ids": archived_candidate_ids,
        "promoted_candidate_ids": promoted_candidate_ids,
        "discarded_candidate_ids": discarded_candidate_ids,
        "held_candidate_ids": held_candidate_ids,
        "excluded_candidate_ids": sorted(excluded_candidate_id_set),
        "best_candidate_id": best_candidate_id,
        "seed_candidate_ids": seed_candidate_ids,
        "lineage_state": lineage_state,
        "optimization_state_machine": optimization_state_machine,
    }
