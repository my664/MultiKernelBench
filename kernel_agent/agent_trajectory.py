from __future__ import annotations

from copy import deepcopy
from typing import Any


def _compact_task(task_name, task_family, language, task_context):
    task_context = task_context if isinstance(task_context, dict) else {}
    task = {
        "task_name": task_name,
        "task_family": task_family or task_context.get("task_family"),
        "language": language,
    }
    for key in ("stage", "tier", "fusion_goal", "fusion_profile"):
        if key in task_context:
            task[key] = deepcopy(task_context[key])
    return task


def _phase(objective, population_summary):
    population_summary = population_summary if isinstance(population_summary, dict) else {}
    has_correct = bool(
        population_summary.get("has_correct_candidate")
        or population_summary.get("best_correct_candidate_id")
        or population_summary.get("correct_candidate_ids")
    )
    if str(objective or "") != "train_until_correct" and has_correct:
        return "optimizing"
    return "training"


def _current_goal(phase, agent_decision):
    agent_decision = agent_decision if isinstance(agent_decision, dict) else {}
    next_action = str(agent_decision.get("next_action") or "").strip().lower()
    if phase == "optimizing":
        if next_action in {"repair", "rollback_to_last_correct", "rewrite"}:
            return "recover_correctness_then_improve_performance"
        return "improve_performance_while_preserving_correctness"
    return "produce_first_correct_candidate"


def _compact_critic(critic_feedback):
    if not isinstance(critic_feedback, dict):
        return {}
    return {
        key: deepcopy(critic_feedback.get(key))
        for key in (
            "status",
            "severity",
            "next_action",
            "next_action_reason",
            "error_type",
            "failure_stage",
            "target_candidate_ids",
            "root_cause_hypotheses",
            "analysis_notes",
        )
        if key in critic_feedback
    }


def _compact_planner(agent_decision):
    if not isinstance(agent_decision, dict):
        return {}
    resource_requests = list(agent_decision.get("resource_requests") or [])
    compact = {
        "next_action": agent_decision.get("next_action"),
        "strategy": agent_decision.get("strategy"),
        "seed_candidate_ids": list(agent_decision.get("seed_candidate_ids") or []),
        "rollback_candidate_id": agent_decision.get("rollback_candidate_id"),
        "retrieve_knowledge": bool(agent_decision.get("retrieve_knowledge")),
        "retrieve_experience": bool(agent_decision.get("retrieve_experience")),
        "resource_request_count": len(resource_requests),
        "resource_requests": deepcopy(resource_requests),
        "notes": list(agent_decision.get("notes") or []),
    }
    if isinstance(agent_decision.get("optimization_plan"), dict):
        compact["optimization_plan"] = deepcopy(agent_decision["optimization_plan"])
    return compact


def _compact_retrieval(retrieval_phase):
    if not isinstance(retrieval_phase, dict):
        return {}
    payload = retrieval_phase.get("payload") if isinstance(retrieval_phase.get("payload"), dict) else {}
    tool_calls = list(payload.get("tool_calls") or [])
    compact = {
        "stage": retrieval_phase.get("stage"),
        "ok": retrieval_phase.get("ok"),
        "executed": bool(retrieval_phase.get("executed")),
        "resource_request_count": len(tool_calls),
        "notes": list(payload.get("notes") or []),
        "retrieved": {
            "knowledge": bool(retrieval_phase.get("retrieved_knowledge")),
            "experience": bool(retrieval_phase.get("retrieved_experience")),
            "primitive_catalog": bool(retrieval_phase.get("retrieved_primitive_catalog")),
            "manifest": bool(retrieval_phase.get("retrieved_manifest")),
        },
    }
    execution = retrieval_phase.get("resource_execution") if isinstance(retrieval_phase.get("resource_execution"), dict) else None
    if execution is not None:
        failures = []
        for entry in execution.get("entries") or []:
            if not isinstance(entry, dict) or entry.get("ok") is True:
                continue
            failures.append(
                {
                    "request_index": entry.get("request_index"),
                    "tool_name": entry.get("tool_name"),
                    "status": entry.get("status"),
                    "failure_reason": entry.get("failure_reason"),
                    "error": entry.get("error"),
                }
            )
        compact["resource_execution"] = {
            "schema_version": execution.get("schema_version"),
            "requested_count": execution.get("requested_count"),
            "success_count": execution.get("success_count"),
            "failure_count": execution.get("failure_count"),
            "failures": failures,
        }
    return compact


def _round_count(history):
    if not isinstance(history, list):
        return 0
    return len({entry.get("round") for entry in history if isinstance(entry, dict) and "round" in entry})


def build_agent_trajectory(
    *,
    task_name: str,
    task_family: str | None = None,
    language: str = "cuda",
    objective: str = "train_until_correct",
    round_id: int = 0,
    loop_stage: str,
    task_context: dict[str, Any] | None = None,
    population_summary: dict[str, Any] | None = None,
    selection_summary: dict[str, Any] | None = None,
    critic_feedback: dict[str, Any] | None = None,
    agent_decision: dict[str, Any] | None = None,
    retrieval_phase: dict[str, Any] | None = None,
    latest_candidate_id: str | None = None,
    latest_rollback_candidate_id: str | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    population_summary = population_summary if isinstance(population_summary, dict) else {}
    selection_summary = selection_summary if isinstance(selection_summary, dict) else {}
    agent_decision = agent_decision if isinstance(agent_decision, dict) else {}
    phase = _phase(objective, population_summary)

    best_correct_candidate_id = (
        selection_summary.get("best_correct_candidate_id")
        or population_summary.get("best_correct_candidate_id")
    )
    best_candidate_id = selection_summary.get("best_candidate_id") or population_summary.get("best_candidate_id")
    seed_candidate_ids = list(agent_decision.get("seed_candidate_ids") or selection_summary.get("seed_candidate_ids") or [])

    return {
        "schema_version": "agent_trajectory_v1",
        "loop_stage": loop_stage,
        "round_id": round_id,
        "objective": objective,
        "phase": phase,
        "current_goal": _current_goal(phase, agent_decision),
        "task": _compact_task(task_name, task_family, language, task_context),
        "candidate_lineage": {
            "active_candidate_ids": list(population_summary.get("active_candidate_ids") or []),
            "seed_candidate_ids": seed_candidate_ids,
            "best_candidate_id": best_candidate_id,
            "best_correct_candidate_id": best_correct_candidate_id,
            "safe_baseline_candidate_id": best_correct_candidate_id,
            "correct_candidate_ids": list(population_summary.get("correct_candidate_ids") or []),
            "latest_candidate_id": latest_candidate_id,
            "latest_rollback_candidate_id": latest_rollback_candidate_id,
            "latest_generation_round": population_summary.get("latest_generation_round"),
        },
        "last_critic": _compact_critic(critic_feedback),
        "last_planner": _compact_planner(agent_decision),
        "last_retrieval": _compact_retrieval(retrieval_phase),
        "history": {
            "round_count": _round_count(history),
            "event_count": len(history or []),
        },
        "next_loop_order": ["critic", "planner", "resource_requests", "generator", "bench"],
    }
