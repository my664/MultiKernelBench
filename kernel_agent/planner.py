from __future__ import annotations

from copy import deepcopy

from kernel_agent.llm_executor import get_last_runtime_metadata, is_llm_model, plan_next_round_with_llm
from kernel_agent.optimization_protocol import build_optimization_plan, normalize_optimization_plan
from kernel_agent.repair_policy import select_repair_policy
from kernel_agent.role_contracts import PLANNER_ALLOWED_ACTIONS
from kernel_agent.schemas import PlanDecision
from kernel_agent.variation_operators import normalize_operator_application, select_default_variation_operator_id


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _infer_error_type(failure_summary: object) -> str:
    if isinstance(failure_summary, dict):
        return _normalize_text(failure_summary.get("error_type"))
    return _normalize_text(failure_summary)


def _deep_merge_dicts(base: object, overlay: object) -> dict:
    if not isinstance(base, dict):
        base = {}
    if not isinstance(overlay, dict):
        return deepcopy(base)
    merged = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _planner_generated_fusion_plan(
    optimization_plan: object,
    *,
    population_summary: object,
    critic_feedback: object,
    next_action: str | None,
    task_family: str | None,
    language: str | None,
    generation_source: str,
) -> dict | None:
    if not isinstance(optimization_plan, dict):
        return None
    if str(task_family or "").strip() != "communication" or str(language or "").strip() != "triton":
        return optimization_plan
    if str(next_action or "").strip() not in {"optimize", "rewrite"}:
        return optimization_plan

    population_summary = population_summary if isinstance(population_summary, dict) else {}
    critic_feedback = critic_feedback if isinstance(critic_feedback, dict) else {}
    tile_fusion_state = (
        population_summary.get("tile_fusion_state")
        if isinstance(population_summary.get("tile_fusion_state"), dict)
        else {}
    )
    focus_candidate = (
        tile_fusion_state.get("focus_candidate")
        if isinstance(tile_fusion_state.get("focus_candidate"), dict)
        else {}
    )
    safe_baseline_candidate = (
        tile_fusion_state.get("safe_baseline_candidate")
        if isinstance(tile_fusion_state.get("safe_baseline_candidate"), dict)
        else {}
    )
    source_candidate = focus_candidate if focus_candidate else safe_baseline_candidate
    tile_graph = source_candidate.get("tile_graph") if isinstance(source_candidate.get("tile_graph"), dict) else {}
    tile_community = (
        source_candidate.get("tile_community") if isinstance(source_candidate.get("tile_community"), dict) else {}
    )
    tile_nodes = tile_graph.get("nodes") if isinstance(tile_graph.get("nodes"), list) else []
    communities = tile_community.get("communities") if isinstance(tile_community.get("communities"), list) else []
    target_tile_ids = [
        str(node.get("tile_id"))
        for node in tile_nodes
        if isinstance(node, dict) and str(node.get("tile_id") or "").strip()
    ][:4]
    target_community_ids = [
        str(community.get("community_id"))
        for community in communities
        if isinstance(community, dict) and str(community.get("community_id") or "").strip()
    ][:4]
    if not target_tile_ids and not target_community_ids:
        return optimization_plan

    base_fusion_plan = (
        optimization_plan.get("fusion_plan")
        if isinstance(optimization_plan.get("fusion_plan"), dict)
        else {}
    )
    rejection_reason = _normalize_text(
        critic_feedback.get("rejection_reason")
        or (critic_feedback.get("optimization_feedback") or {}).get("rejection_reason")
        if isinstance(critic_feedback.get("optimization_feedback"), dict)
        else critic_feedback.get("rejection_reason")
    )
    if next_action == "rewrite":
        overlap_policy = "rebuild_overlap_from_safe_baseline"
        buffer_policy = "baseline_buffer_then_repack"
        tile_policy = "repartition_tile_boundary_from_safe_baseline"
    elif rejection_reason == "performance_not_improved":
        overlap_policy = "increase_comm_compute_overlap"
        buffer_policy = "double_buffer_shared_staging"
        tile_policy = "preserve_tile_shape_adjust_schedule"
    else:
        overlap_policy = "preserve_overlap_shape_tighten_schedule"
        buffer_policy = "preserve_buffer_shape_reduce_wait"
        tile_policy = "preserve_tile_partition_focus_hot_tiles"

    planner_delta = {
        "planner_generated": True,
        "planner_generation_source": generation_source,
        "planner_next_action": str(next_action or ""),
        "planner_reason": str(critic_feedback.get("next_action_reason") or ""),
        "target_tile_ids": target_tile_ids,
        "target_community_ids": target_community_ids,
        "tile_plan": {
            "planner_policy": tile_policy,
            "target_tile_ids": target_tile_ids,
        },
        "buffer_plan": {
            "planner_policy": buffer_policy,
            "target_community_ids": target_community_ids,
        },
        "overlap_schedule": {
            "planner_policy": overlap_policy,
            "target_community_ids": target_community_ids,
        },
    }
    optimization_plan = deepcopy(optimization_plan)
    optimization_plan["fusion_plan"] = _deep_merge_dicts(base_fusion_plan, planner_delta)
    return optimization_plan


def _requires_agent_fusion_plan(
    *,
    next_action: str | None,
    task_family: str | None,
    language: str | None,
    population_summary: object,
) -> bool:
    if not (
        str(next_action or "").strip() in {"optimize", "rewrite"}
        and str(task_family or "").strip() == "communication"
        and str(language or "").strip() == "triton"
    ):
        return False
    population_summary = population_summary if isinstance(population_summary, dict) else {}
    tile_fusion_state = (
        population_summary.get("tile_fusion_state")
        if isinstance(population_summary.get("tile_fusion_state"), dict)
        else {}
    )
    focus_candidate = (
        tile_fusion_state.get("focus_candidate")
        if isinstance(tile_fusion_state.get("focus_candidate"), dict)
        else {}
    )
    tile_graph = focus_candidate.get("tile_graph") if isinstance(focus_candidate.get("tile_graph"), dict) else {}
    tile_community = (
        focus_candidate.get("tile_community") if isinstance(focus_candidate.get("tile_community"), dict) else {}
    )
    return bool(tile_graph or tile_community)


def _validated_agent_fusion_plan(
    optimization_plan: object,
    *,
    next_action: str | None,
    task_family: str | None,
    language: str | None,
    population_summary: object,
) -> dict | None:
    if not isinstance(optimization_plan, dict):
        return None
    if not _requires_agent_fusion_plan(
        next_action=next_action,
        task_family=task_family,
        language=language,
        population_summary=population_summary,
    ):
        return optimization_plan
    fusion_plan = optimization_plan.get("fusion_plan")
    if not isinstance(fusion_plan, dict) or not fusion_plan:
        return None
    optimization_plan = deepcopy(optimization_plan)
    optimization_plan["fusion_plan"] = deepcopy(fusion_plan)
    optimization_plan["fusion_plan"].setdefault("plan_author", "agent")
    optimization_plan["fusion_plan"].setdefault("validated_by_harness", True)
    optimization_plan["fusion_plan"].setdefault("validation_source", "llm_output_contract")
    return optimization_plan


def choose_initial_plan(task_name, task_family, language="cuda"):
    task_key = _normalize_text(task_name)
    language_key = _normalize_text(language)

    if task_family == "communication" and language_key == "triton":
        if any(keyword in task_key for keyword in ("reduce", "sum")):
            strategy = "triton_comm_local_reduce_pack"
        elif any(keyword in task_key for keyword in ("scale", "scaled", "relu", "bias", "fused", "compute")):
            strategy = "triton_comm_fused_pack"
        else:
            strategy = "triton_comm_layout_transform"
    elif task_key == "relu":
        strategy = "inline_cuda_elementwise_kernel"
    elif task_key == "swish":
        strategy = "inline_cuda_elementwise_fused_kernel"
    else:
        strategy = "inline_cuda_softmax_kernel"

    notes = []
    if task_family:
        notes.append(f"task_family={task_family}")
    if language_key and language_key != "cuda":
        notes.append(f"language={language_key}")

    operator_application = normalize_operator_application(
        operator_id="generate_initial_candidate",
        next_action="generate",
        task_name=task_name,
        task_family=task_family,
        language=language,
        strategy=strategy,
        target_candidate_ids=[],
    )

    return PlanDecision(
        task_name=str(task_name),
        round_id=0,
        strategy=strategy,
        must_use_native_kernel=True,
        stop=False,
        notes=notes,
        variation_operator_id=operator_application["operator_id"],
        operator_params=dict(operator_application.get("operator_params") or {}),
        operator_application=operator_application,
    )


def choose_repair_plan(task_name, task_family, round_id, failure_summary, language="cuda"):
    error_type = _infer_error_type(failure_summary)
    language_key = _normalize_text(language)
    repair_policy = select_repair_policy(
        task_name=task_name,
        task_family=task_family,
        language=language_key or "cuda",
        round_id=round_id,
        critic_feedback={"error_type": error_type},
        selection_summary={},
    )
    strategy = repair_policy.get("operator") or "stop_non_repairable_phase1"
    stop = bool(repair_policy.get("stop", False))
    operator_application = None
    if not stop and not str(strategy).startswith("stop_"):
        operator_application = normalize_operator_application(
            operator_id=strategy,
            next_action="repair",
            task_name=task_name,
            task_family=task_family,
            language=language_key or "cuda",
            strategy=strategy,
            error_type=error_type,
            target_candidate_ids=list(repair_policy.get("target_candidate_ids") or []),
            parent_candidate_id=(repair_policy.get("target_candidate_ids") or [None])[0],
            baseline_candidate_id=(repair_policy.get("target_candidate_ids") or [None])[0],
        )

    notes = [f"error_type={error_type}" if error_type else "error_type=unknown"]
    if task_family:
        notes.append(f"task_family={task_family}")
    if language_key and language_key != "cuda":
        notes.append(f"language={language_key}")

    return PlanDecision(
        task_name=str(task_name),
        round_id=round_id,
        strategy=strategy,
        must_use_native_kernel=True,
        stop=stop,
        notes=notes,
        variation_operator_id=operator_application["operator_id"] if operator_application else None,
        operator_params=dict(operator_application.get("operator_params") or {}) if operator_application else {},
        operator_application=operator_application,
    )


def plan_initial_round(
    *,
    task_name,
    task_family,
    language="cuda",
    task_context=None,
):
    initial_plan = choose_initial_plan(task_name, task_family, language=language)
    return {
        "next_action": "generate",
        "strategy": initial_plan.strategy,
        "stop": bool(initial_plan.stop),
        "seed_candidate_ids": [],
        "retrieve_experience": False,
        "retrieve_knowledge": False,
        "use_resource_action_loop": False,
        "variation_operator_id": initial_plan.variation_operator_id,
        "operator_params": dict(initial_plan.operator_params or {}),
        "variation_operator": (initial_plan.operator_application or {}).get("variation_operator"),
        "operator_application": initial_plan.operator_application,
        "resource_requests": [],
        "agent_role": {"role": "planner", "backend": "heuristic", "status": "bootstrap_initial_plan"},
        "notes": list(initial_plan.notes),
        "round_id": 0,
        "task_context": task_context,
    }


def plan_next_round(
    *,
    task_name,
    task_family,
    round_id,
    model=None,
    language="cuda",
    critic_feedback=None,
    selection_summary=None,
    task_context=None,
    population_summary=None,
    agent_trajectory=None,
    evidence_packet=None,
):
    def fallback(status):
        decision = _plan_next_round_heuristic(
            task_name=task_name,
            task_family=task_family,
            round_id=round_id,
            model=model,
            language=language,
            critic_feedback=critic_feedback,
            selection_summary=selection_summary,
            task_context=task_context,
            population_summary=population_summary,
        )
        decision["agent_role"] = {"role": "planner", "backend": "llm" if is_llm_model(model) else "heuristic", "status": status}
        runtime = get_last_runtime_metadata() if is_llm_model(model) else {}
        if runtime:
            decision["agent_role"]["runtime"] = runtime
            decision["agent_runtime"] = runtime
        return decision

    if model is not None and is_llm_model(model):
        try:
            llm_decision = plan_next_round_with_llm(
                task_name=task_name,
                task_family=task_family,
                round_id=round_id,
                language=language,
                critic_feedback=critic_feedback,
                selection_summary=selection_summary,
                population_summary=population_summary,
                task_context=task_context,
                heuristic_decision=None,
                agent_trajectory=agent_trajectory,
                evidence_packet=evidence_packet,
            )
        except Exception:
            return fallback("fallback_after_error")
        merged = _llm_next_round_decision(
            llm_decision,
            task_name=task_name,
            task_family=task_family,
            language=language,
            task_context=task_context,
            population_summary=population_summary or {},
            round_id=round_id,
            critic_feedback=critic_feedback or {},
            evidence_packet=evidence_packet or {},
        )
        if merged is not None:
            merged["agent_role"] = {"role": "planner", "backend": "llm", "status": "invoked"}
            if isinstance(merged.get("agent_runtime"), dict):
                merged["agent_role"]["runtime"] = dict(merged["agent_runtime"])
            return merged
        return fallback("fallback_after_invalid_output")
    return fallback("fallback_no_llm_model")


def _plan_next_round_heuristic(
    *,
    task_name,
    task_family,
    round_id,
    model=None,
    language="cuda",
    critic_feedback=None,
    selection_summary=None,
    task_context=None,
    population_summary=None,
):
    critic_feedback = critic_feedback or {}
    selection_summary = selection_summary or {}
    population_summary = population_summary or {}
    next_action = _normalize_text(critic_feedback.get("next_action")) or "stop"
    recommended_strategy = critic_feedback.get("recommended_strategy")
    repair_policy = None
    strategy = recommended_strategy
    stop = next_action == "stop"
    operator_application = None
    should_query_experience = bool(
        critic_feedback.get("should_query_experience") or critic_feedback.get("should_retrieve_experience")
    )
    should_query_knowledge = bool(
        critic_feedback.get("should_query_knowledge") or critic_feedback.get("should_retrieve_knowledge")
    )
    error_type = _normalize_text(critic_feedback.get("error_type")) or None
    target_candidate_ids = critic_feedback.get("target_candidate_ids")
    selection_seed_candidate_ids = list(selection_summary.get("seed_candidate_ids") or [])
    if not isinstance(target_candidate_ids, list) or not target_candidate_ids:
        target_candidate_ids = list(selection_seed_candidate_ids)
    best_correct_candidate_id = selection_summary.get("best_correct_candidate_id") or population_summary.get("best_correct_candidate_id")
    has_correct_candidate = bool(population_summary.get("has_correct_candidate") or best_correct_candidate_id)
    target_candidate_id = target_candidate_ids[0] if target_candidate_ids else None

    notes = []
    if critic_feedback.get("next_action_reason"):
        notes.append(f"reason={critic_feedback['next_action_reason']}")
    if task_family:
        notes.append(f"task_family={task_family}")
    if language:
        notes.append(f"language={language}")

    if next_action == "repair":
        if has_correct_candidate and best_correct_candidate_id and best_correct_candidate_id != target_candidate_id:
            next_action = "rewrite"
            strategy = recommended_strategy or choose_initial_plan(task_name, task_family, language=language).strategy
            target_candidate_ids = [best_correct_candidate_id]
            should_query_experience = True
            should_query_knowledge = True
            stop = False
            notes.append(f"rollback_candidate_id={best_correct_candidate_id}")
            operator_application = normalize_operator_application(
                operator_id="rollback_and_mutate",
                next_action=next_action,
                task_name=task_name,
                task_family=task_family,
                language=language,
                strategy=strategy,
                target_candidate_ids=target_candidate_ids,
                parent_candidate_id=best_correct_candidate_id,
                baseline_candidate_id=best_correct_candidate_id,
            )
        else:
            repair_policy = select_repair_policy(
                task_name=task_name,
                task_family=task_family,
                language=language,
                round_id=round_id,
                model=model,
                critic_feedback=critic_feedback,
                selection_summary=selection_summary,
                task_context=task_context,
            )
            strategy = repair_policy.get("operator") or recommended_strategy
            target_candidate_ids = list(repair_policy.get("target_candidate_ids") or [])
            should_query_experience = bool(repair_policy.get("retrieve_experience"))
            should_query_knowledge = bool(repair_policy.get("retrieve_knowledge"))
            stop = bool(repair_policy.get("stop", False))
            if not stop and not str(strategy).startswith("stop_"):
                operator_application = normalize_operator_application(
                    operator_id=repair_policy.get("operator") or select_default_variation_operator_id(
                        next_action="repair",
                        task_name=task_name,
                        task_family=task_family,
                        language=language,
                        strategy=strategy,
                        error_type=error_type,
                    ),
                    next_action="repair",
                    task_name=task_name,
                    task_family=task_family,
                    language=language,
                    strategy=strategy,
                    error_type=error_type,
                    target_candidate_ids=target_candidate_ids or ([target_candidate_id] if target_candidate_id else []),
                    parent_candidate_id=target_candidate_id,
                    baseline_candidate_id=best_correct_candidate_id,
                )
    elif next_action == "rewrite":
        strategy = recommended_strategy or choose_initial_plan(task_name, task_family, language=language).strategy
        target_candidate_ids = list(selection_seed_candidate_ids) or list(target_candidate_ids)
        stop = False
        operator_application = None
    elif next_action == "optimize":
        strategy = recommended_strategy or choose_initial_plan(task_name, task_family, language=language).strategy
        target_candidate_ids = [best_correct_candidate_id] if best_correct_candidate_id else (list(selection_seed_candidate_ids) or list(target_candidate_ids))
        should_query_experience = True if has_correct_candidate else should_query_experience
        should_query_knowledge = True if has_correct_candidate else should_query_knowledge
        stop = False
        operator_application = None
    elif next_action == "retry_generation":
        strategy = recommended_strategy or choose_initial_plan(task_name, task_family, language=language).strategy
        stop = False
    elif next_action == "promote":
        strategy = None
        stop = True
    else:
        stop = True

    resource_requests = _build_resource_requests(
        task_name=task_name,
        task_family=task_family,
        language=language,
        next_action=next_action,
        error_type=error_type,
        retrieve_knowledge=should_query_knowledge,
        retrieve_experience=should_query_experience,
    )
    rollback_candidate_id = best_correct_candidate_id if next_action == "rewrite" and has_correct_candidate else None
    optimization_plan = build_optimization_plan(
        next_action=next_action,
        task_name=task_name,
        task_family=task_family,
        language=language,
        strategy=strategy,
        seed_candidate_ids=target_candidate_ids,
        population_summary=population_summary,
        rollback_candidate_id=rollback_candidate_id,
        variation_operator_id=(
            operator_application.get("operator_id") if isinstance(operator_application, dict) else None
        ),
        operator_params=(
            operator_application.get("operator_params") if isinstance(operator_application, dict) else None
        ),
    )
    if operator_application is None and isinstance(optimization_plan, dict):
        operator_application = optimization_plan.get("operator_application")
    if optimization_plan is not None and isinstance(operator_application, dict):
        optimization_plan["variation_operator"] = operator_application.get("variation_operator") or optimization_plan.get("variation_operator")
        optimization_plan["operator_application"] = operator_application
        optimization_plan["variation_operator_id"] = operator_application.get("operator_id") or optimization_plan.get("variation_operator_id")
        optimization_plan["operator_params"] = operator_application.get("operator_params") or optimization_plan.get("operator_params")
    optimization_plan = _planner_generated_fusion_plan(
        optimization_plan,
        population_summary=population_summary,
        critic_feedback=critic_feedback,
        next_action=next_action,
        task_family=task_family,
        language=language,
        generation_source="heuristic",
    )
    variation_operator_id = operator_application.get("operator_id") if isinstance(operator_application, dict) else None
    operator_params = operator_application.get("operator_params") if isinstance(operator_application, dict) else {}

    return {
        "next_action": next_action,
        "strategy": strategy,
        "stop": stop,
        "seed_candidate_ids": target_candidate_ids,
        "retrieve_experience": should_query_experience,
        "retrieve_knowledge": should_query_knowledge,
        "use_resource_action_loop": False,
        "use_episode_agent": next_action in {"optimize", "rewrite"},
        "variation_operator_id": variation_operator_id,
        "operator_params": operator_params,
        "variation_operator": operator_application.get("variation_operator") if isinstance(operator_application, dict) else None,
        "operator_application": operator_application,
        "resource_requests": resource_requests,
        "notes": notes,
        "round_id": round_id,
        "task_context": task_context,
        "population_summary": population_summary,
        "repair_policy": repair_policy,
        "rollback_candidate_id": rollback_candidate_id,
        "optimization_plan": optimization_plan,
    }


def _build_resource_requests(
    *,
    task_name,
    task_family,
    language,
    next_action,
    error_type,
    retrieve_knowledge,
    retrieve_experience,
):
    requests = []
    if retrieve_experience:
        requests.append(
            {
                "tool_name": "query_experience",
                "arguments": {"task_family": task_family, "error_type": error_type, "limit": 3},
            }
        )
    if retrieve_knowledge:
        requests.append(
            {
                "tool_name": "query_knowledge",
                "arguments": {"task_family": task_family, "language": language, "error_type": error_type, "limit": 3},
            }
        )
    if next_action == "repair" and error_type == "correctness_error":
        requests.append(
            {
                "tool_name": "read_reference",
                "arguments": {"task_name": task_name, "language": language},
            }
        )
    if next_action in {"optimize", "rewrite"} and task_family == "communication":
        requests.append(
            {
                "tool_name": "query_primitive_catalog",
                "arguments": {"task_name": task_name, "language": language},
            }
        )
    return requests


def _llm_next_round_decision(
    llm_decision,
    *,
    task_name=None,
    task_family=None,
    language=None,
    task_context=None,
    population_summary=None,
    round_id=None,
    critic_feedback=None,
    evidence_packet=None,
):
    allowed_actions = set(PLANNER_ALLOWED_ACTIONS)
    llm_decision = llm_decision or {}
    original_next_action = _normalize_text(llm_decision.get("next_action"))
    next_action = original_next_action
    if next_action not in allowed_actions:
        return None

    rollback_candidate_id = llm_decision.get("rollback_candidate_id")
    if rollback_candidate_id is not None:
        rollback_candidate_id = str(rollback_candidate_id)

    seed_candidate_ids = [
        str(candidate_id)
        for candidate_id in list(llm_decision.get("seed_candidate_ids") or [])
        if candidate_id
    ]
    if next_action == "rollback_to_last_correct":
        if not rollback_candidate_id:
            return None
        next_action = "rewrite"
        seed_candidate_ids = [rollback_candidate_id]

    semantic_guard = _llm_semantic_action_guard(
        next_action=next_action,
        llm_decision=llm_decision,
        critic_feedback=critic_feedback,
        evidence_packet=evidence_packet,
        population_summary=population_summary,
        task_name=task_name,
        task_family=task_family,
        language=language,
    )
    if semantic_guard:
        next_action = semantic_guard["next_action"]
        seed_candidate_ids = list(semantic_guard["seed_candidate_ids"])
        llm_decision = deepcopy(llm_decision)
        llm_decision["strategy"] = semantic_guard["strategy"]
        llm_decision["variation_operator_id"] = None
        llm_decision["operator_params"] = {}
        llm_decision["operator_application"] = None
        llm_decision["optimization_plan"] = semantic_guard["optimization_plan"]
        notes = list(llm_decision.get("notes") or [])
        notes.append("semantic_guard=performance_not_improved_requires_optimize")
        llm_decision["notes"] = notes

    operator_application = llm_decision.get("operator_application") if isinstance(llm_decision.get("operator_application"), dict) else None
    resolved_task_name = task_name or (task_context or {}).get("task_name") or (population_summary or {}).get("task_name")
    if next_action in {"optimize", "rewrite"}:
        operator_application = None
    elif operator_application is None and next_action != "stop":
        resolved_task_family = task_family or (task_context or {}).get("task_family") or (population_summary or {}).get("task_family")
        operator_application = normalize_operator_application(
            None,
            operator_id="rollback_and_mutate" if original_next_action == "rollback_to_last_correct" else llm_decision.get("variation_operator_id"),
            next_action=next_action,
            task_name=resolved_task_name,
            task_family=resolved_task_family,
            language=language or (task_context or {}).get("language") or "",
            strategy=llm_decision.get("strategy") or None,
            target_candidate_ids=seed_candidate_ids,
            parent_candidate_id=seed_candidate_ids[0] if seed_candidate_ids else None,
            baseline_candidate_id=rollback_candidate_id if next_action == "rewrite" else (population_summary or {}).get("best_correct_candidate_id"),
            operator_params=llm_decision.get("operator_params") if isinstance(llm_decision.get("operator_params"), dict) else None,
        )

    optimization_plan = normalize_optimization_plan(
        llm_decision.get("optimization_plan"),
        next_action=next_action,
        task_name=resolved_task_name or "",
        task_family=task_family or (task_context or {}).get("task_family") or (population_summary or {}).get("task_family"),
        language=language or (task_context or {}).get("language") or "",
        strategy=llm_decision.get("strategy") or None,
        seed_candidate_ids=seed_candidate_ids,
        population_summary=population_summary or {},
        rollback_candidate_id=rollback_candidate_id if next_action == "rewrite" else None,
        variation_operator_id=(operator_application or {}).get("operator_id") or llm_decision.get("variation_operator_id"),
        operator_params=(operator_application or {}).get("operator_params") or llm_decision.get("operator_params"),
    )
    optimization_plan = _validated_agent_fusion_plan(
        optimization_plan,
        next_action=next_action,
        task_family=task_family or (task_context or {}).get("task_family") or (population_summary or {}).get("task_family"),
        language=language or (task_context or {}).get("language") or "",
        population_summary=population_summary,
    )
    if _requires_agent_fusion_plan(
        next_action=next_action,
        task_family=task_family or (task_context or {}).get("task_family") or (population_summary or {}).get("task_family"),
        language=language or (task_context or {}).get("language") or "",
        population_summary=population_summary,
    ) and optimization_plan is None:
        return None

    return {
        "next_action": next_action,
        "strategy": llm_decision.get("strategy") or None,
        "stop": next_action == "stop",
        "seed_candidate_ids": seed_candidate_ids,
        "retrieve_experience": bool(llm_decision.get("retrieve_experience")),
        "retrieve_knowledge": bool(llm_decision.get("retrieve_knowledge")),
        "use_resource_action_loop": bool(llm_decision.get("use_resource_action_loop")),
        "use_episode_agent": True if next_action in {"optimize", "rewrite"} else bool(llm_decision.get("use_episode_agent")),
        "variation_operator_id": (operator_application or {}).get("operator_id") if operator_application else None,
        "operator_params": dict((operator_application or {}).get("operator_params") or {}) if operator_application else {},
        "variation_operator": (operator_application or {}).get("variation_operator") if operator_application else None,
        "operator_application": operator_application,
        "resource_requests": list(llm_decision.get("resource_requests") or []),
        "notes": list(llm_decision.get("notes") or []),
        "round_id": round_id,
        "task_context": task_context,
        "population_summary": population_summary or {},
        "repair_policy": None,
        "rollback_candidate_id": rollback_candidate_id if next_action == "rewrite" else None,
        "optimization_plan": optimization_plan,
        "agent_runtime": llm_decision.get("agent_runtime") if isinstance(llm_decision.get("agent_runtime"), dict) else None,
    }


def _optimization_feedback_from(*, critic_feedback=None, evidence_packet=None, llm_decision=None):
    for source in (
        ((evidence_packet or {}).get("agent_trace") or {}).get("optimization_feedback")
        if isinstance((evidence_packet or {}).get("agent_trace"), dict)
        else None,
        (critic_feedback or {}).get("optimization_feedback") if isinstance(critic_feedback, dict) else None,
        (llm_decision or {}).get("optimization_feedback") if isinstance(llm_decision, dict) else None,
    ):
        if isinstance(source, dict):
            return source
    return {}


def _llm_semantic_action_guard(
    *,
    next_action,
    llm_decision,
    critic_feedback=None,
    evidence_packet=None,
    population_summary=None,
    task_name=None,
    task_family=None,
    language=None,
):
    if next_action != "repair":
        return None

    critic_error_type = _normalize_text((critic_feedback or {}).get("error_type") if isinstance(critic_feedback, dict) else None)
    if critic_error_type in {"compile_error", "correctness_error", "tool_error", "harness_error", "bookkeeping_error"}:
        return None

    optimization_feedback = _optimization_feedback_from(
        critic_feedback=critic_feedback,
        evidence_packet=evidence_packet,
        llm_decision=llm_decision,
    )
    if _normalize_text(optimization_feedback.get("rejection_reason")) != "performance_not_improved":
        return None
    if optimization_feedback.get("correctness_passed") is False:
        return None
    if optimization_feedback.get("baseline_metric") is None:
        return None

    population_summary = population_summary if isinstance(population_summary, dict) else {}
    baseline_candidate_id = (
        optimization_feedback.get("rollback_candidate_id")
        or optimization_feedback.get("baseline_candidate_id")
        or population_summary.get("best_correct_candidate_id")
    )
    if not baseline_candidate_id:
        return None

    strategy = choose_initial_plan(
        task_name or population_summary.get("task_name") or "",
        task_family or population_summary.get("task_family"),
        language=language or population_summary.get("language") or "cuda",
    ).strategy
    optimization_plan = build_optimization_plan(
        next_action="optimize",
        task_name=task_name or population_summary.get("task_name") or "",
        task_family=task_family or population_summary.get("task_family"),
        language=language or population_summary.get("language") or "cuda",
        strategy=strategy,
        seed_candidate_ids=[str(baseline_candidate_id)],
        population_summary=population_summary,
        rollback_candidate_id=str(baseline_candidate_id),
    )
    if isinstance(optimization_plan, dict) and not optimization_plan.get("baseline_metrics"):
        primary_metric = optimization_feedback.get("primary_metric") or optimization_plan.get("primary_metric") or "latency"
        optimization_plan["baseline_metrics"] = {str(primary_metric): optimization_feedback.get("baseline_metric")}
        if optimization_feedback.get("baseline_speedup") is not None:
            optimization_plan["baseline_metrics"]["speedup"] = optimization_feedback.get("baseline_speedup")

    return {
        "next_action": "optimize",
        "seed_candidate_ids": [str(baseline_candidate_id)],
        "strategy": strategy,
        "optimization_plan": optimization_plan,
    }
