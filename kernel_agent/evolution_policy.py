from __future__ import annotations

from kernel_agent.variation_operators import normalize_operator_application, select_default_variation_operator_id


def _normalize_evolution_mode(value):
    text = str(value or "serial_train").strip().lower()
    if text not in {"serial_train", "island_optimize"}:
        return "serial_train"
    return text


def _normalized_expansion_factor(agent_decision):
    value = (agent_decision or {}).get("expansion_factor", 1)
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = 1
    return max(value, 1)


def _strategy_sequence(current_strategy, agent_decision, expansion_factor):
    strategies = list((agent_decision or {}).get("candidate_strategies") or [])
    if not strategies:
        return [current_strategy] * expansion_factor
    if len(strategies) >= expansion_factor:
        return strategies[:expansion_factor]
    sequence = list(strategies)
    while len(sequence) < expansion_factor:
        sequence.append(current_strategy)
    return sequence


def _parent_sequence(seed_candidate_ids, pending_parent_candidate_id, expansion_factor):
    if seed_candidate_ids:
        sequence = []
        while len(sequence) < expansion_factor:
            sequence.extend(seed_candidate_ids)
        return sequence[:expansion_factor]
    return [pending_parent_candidate_id] * expansion_factor


def plan_population_step(
    *,
    current_plan,
    agent_decision,
    pending_parent_candidate_id,
    pending_origin,
    island_id="default",
    evolution_mode="serial_train",
):
    agent_decision = agent_decision or {}
    evolution_mode = _normalize_evolution_mode(evolution_mode)
    expansion_factor = 1 if evolution_mode == "serial_train" else _normalized_expansion_factor(agent_decision)
    seed_candidate_ids = list(agent_decision.get("seed_candidate_ids") or [])
    strategies = _strategy_sequence(current_plan.strategy, agent_decision, expansion_factor)
    parent_candidate_ids = _parent_sequence(seed_candidate_ids, pending_parent_candidate_id, expansion_factor)

    candidate_plans = []
    optimization_plan = (agent_decision or {}).get("optimization_plan") if isinstance((agent_decision or {}).get("optimization_plan"), dict) else {}
    task_name = (agent_decision or {}).get("task_name") or optimization_plan.get("task_name") or current_plan.task_name
    agent_operator_application = (
        (agent_decision or {}).get("operator_application")
        if isinstance((agent_decision or {}).get("operator_application"), dict)
        else optimization_plan.get("operator_application")
    )
    for candidate_slot, strategy in enumerate(strategies):
        seed_candidate_id = parent_candidate_ids[candidate_slot]
        if str((agent_decision or {}).get("next_action") or "").strip() in {"optimize", "rewrite"}:
            candidate_plans.append(
                {
                    "candidate_slot": candidate_slot,
                    "strategy": strategy,
                    "parent_candidate_id": seed_candidate_id,
                    "origin": pending_origin,
                    "island_id": island_id,
                }
            )
            continue
        operator_id = (
            (agent_operator_application or {}).get("operator_id")
            or (agent_decision or {}).get("variation_operator_id")
            or optimization_plan.get("variation_operator_id")
            or select_default_variation_operator_id(
                next_action=(agent_decision or {}).get("next_action"),
                task_name=task_name,
                task_family=(agent_decision or {}).get("task_family"),
                language=(agent_decision or {}).get("language"),
                strategy=strategy,
            )
        )
        operator_application = normalize_operator_application(
            agent_operator_application,
            operator_id=operator_id,
            next_action=(agent_decision or {}).get("next_action"),
            task_name=task_name,
            task_family=(agent_decision or {}).get("task_family"),
            language=(agent_decision or {}).get("language"),
            strategy=strategy,
            target_candidate_ids=[seed_candidate_id] if seed_candidate_id else [],
            parent_candidate_id=seed_candidate_id,
            baseline_candidate_id=optimization_plan.get("baseline_candidate_id"),
        )
        candidate_plans.append(
            {
                "candidate_slot": candidate_slot,
                "strategy": strategy,
                "parent_candidate_id": seed_candidate_id,
                "origin": pending_origin,
                "island_id": island_id,
                "variation_operator_id": operator_id,
                "variation_operator": operator_application["variation_operator"],
                "operator_application": operator_application,
            }
        )

    return {
        "evolution_mode": evolution_mode,
        "island_id": island_id,
        "expansion_count": len(candidate_plans),
        "candidate_plans": candidate_plans,
    }
