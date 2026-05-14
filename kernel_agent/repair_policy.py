from __future__ import annotations

from kernel_agent.llm_executor import get_last_runtime_metadata, is_llm_model, select_repair_policy_with_llm
from kernel_agent.role_contracts import (
    REPAIR_POLICY_ALLOWED_FEEDBACK_MODES,
    REPAIR_POLICY_ALLOWED_LINEAGE_ACTIONS,
    REPAIR_POLICY_ALLOWED_MODES,
    REPAIR_POLICY_ALLOWED_OPERATORS,
)


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _default_targets(critic_feedback=None, selection_summary=None):
    critic_feedback = critic_feedback or {}
    selection_summary = selection_summary or {}
    target_candidate_ids = critic_feedback.get("target_candidate_ids")
    if isinstance(target_candidate_ids, list) and target_candidate_ids:
        return list(target_candidate_ids)
    return list(selection_summary.get("seed_candidate_ids") or [])


def _operator_for(error_type: str, task_family: str, language: str):
    if task_family == "communication" and language == "triton":
        if error_type == "compile_error":
            return "local_patch", "repair_compile_triton_comm"
        if error_type == "correctness_error":
            return "reference_guided_patch", "repair_correctness_triton_comm"
    else:
        if error_type == "compile_error":
            return "local_patch", "repair_compile_native_cuda"
        if error_type == "correctness_error":
            return "reference_guided_patch", "repair_correctness_native_cuda"
    return "stop", None


def _infer_from_recommended_strategy(recommended_strategy: object):
    strategy = _normalize_text(recommended_strategy)
    if not strategy:
        return "stop", None
    if "correctness" in strategy:
        return "reference_guided_patch", str(recommended_strategy)
    if "compile" in strategy:
        return "local_patch", str(recommended_strategy)
    return "stop", None


def select_repair_policy(
    *,
    task_name,
    task_family,
    language="cuda",
    round_id=0,
    model=None,
    critic_feedback=None,
    selection_summary=None,
    task_context=None,
):
    def fallback(status):
        policy = _select_repair_policy_heuristic(
            task_name=task_name,
            task_family=task_family,
            language=language,
            round_id=round_id,
            critic_feedback=critic_feedback,
            selection_summary=selection_summary,
            task_context=task_context,
        )
        policy["agent_role"] = {
            "role": "repair_policy",
            "backend": "llm" if is_llm_model(model) else "heuristic",
            "status": status,
        }
        runtime = get_last_runtime_metadata() if is_llm_model(model) else {}
        if runtime:
            policy["agent_role"]["runtime"] = runtime
            policy["agent_runtime"] = runtime
        return policy

    if model is not None and is_llm_model(model):
        try:
            llm_policy = select_repair_policy_with_llm(
                task_name=task_name,
                task_family=task_family,
                language=language,
                round_id=round_id,
                critic_feedback=critic_feedback,
                selection_summary=selection_summary,
                task_context=task_context,
                heuristic_policy=None,
            )
        except Exception:
            return fallback("fallback_after_error")
        normalized = _normalize_llm_repair_policy(
            llm_policy,
            task_name=task_name,
            task_family=task_family,
            language=language,
            round_id=round_id,
            critic_feedback=critic_feedback,
            selection_summary=selection_summary,
            task_context=task_context,
        )
        if normalized is not None:
            normalized["agent_role"] = {"role": "repair_policy", "backend": "llm", "status": "invoked"}
            if isinstance(normalized.get("agent_runtime"), dict):
                normalized["agent_role"]["runtime"] = dict(normalized["agent_runtime"])
            return normalized
        return fallback("fallback_after_invalid_output")
    return fallback("fallback_no_llm_model")


def _select_repair_policy_heuristic(
    *,
    task_name,
    task_family,
    language="cuda",
    round_id=0,
    critic_feedback=None,
    selection_summary=None,
    task_context=None,
):
    critic_feedback = critic_feedback or {}
    selection_summary = selection_summary or {}
    error_type = _normalize_text(critic_feedback.get("error_type"))
    task_family_key = _normalize_text(task_family)
    language_key = _normalize_text(language) or "cuda"
    mode, operator = _operator_for(error_type, task_family_key, language_key)
    if operator is None:
        inferred_mode, inferred_operator = _infer_from_recommended_strategy(critic_feedback.get("recommended_strategy"))
        mode = inferred_mode
        operator = inferred_operator
    targets = _default_targets(critic_feedback=critic_feedback, selection_summary=selection_summary)
    stop = operator is None
    feedback_mode = "reuse_failure_feedback" if not stop else "clear_feedback"

    policy = {
        "task_name": str(task_name),
        "task_family": task_family,
        "language": language,
        "round_id": round_id,
        "mode": mode,
        "operator": operator,
        "target_candidate_ids": targets,
        "feedback_mode": feedback_mode,
        "retrieve_experience": bool(
            critic_feedback.get("should_retrieve_experience") or critic_feedback.get("should_query_experience")
        ),
        "retrieve_knowledge": bool(
            critic_feedback.get("should_retrieve_knowledge") or critic_feedback.get("should_query_knowledge")
        ),
        "lineage_action": "continue_lineage" if not stop else "stop_lineage",
        "task_context": task_context,
        "stop": stop,
        "notes": [f"error_type={error_type or 'unknown'}", f"mode={mode}"],
    }
    return policy


def _normalize_llm_repair_policy(
    llm_policy,
    *,
    task_name,
    task_family,
    language,
    round_id,
    critic_feedback=None,
    selection_summary=None,
    task_context=None,
):
    allowed_modes = set(REPAIR_POLICY_ALLOWED_MODES)
    allowed_feedback_modes = set(REPAIR_POLICY_ALLOWED_FEEDBACK_MODES)
    allowed_lineage_actions = set(REPAIR_POLICY_ALLOWED_LINEAGE_ACTIONS)
    allowed_operators = set(REPAIR_POLICY_ALLOWED_OPERATORS)
    compile_operators = {"repair_compile_native_cuda", "repair_compile_triton_comm"}
    correctness_operators = {"repair_correctness_native_cuda", "repair_correctness_triton_comm"}
    mode = _normalize_text((llm_policy or {}).get("mode"))
    feedback_mode = _normalize_text((llm_policy or {}).get("feedback_mode"))
    lineage_action = _normalize_text((llm_policy or {}).get("lineage_action"))
    if mode not in allowed_modes or feedback_mode not in allowed_feedback_modes or lineage_action not in allowed_lineage_actions:
        return None

    operator = (llm_policy or {}).get("operator")
    operator = str(operator).strip() if operator not in (None, "") else None
    if mode == "stop":
        if operator is not None:
            return None
    elif mode == "rewrite_from_last_correct":
        if operator is not None and operator not in allowed_operators:
            return None
    else:
        if operator not in allowed_operators:
            return None
        if mode == "local_patch" and operator not in compile_operators:
            return None
        if mode == "reference_guided_patch" and operator not in correctness_operators:
            return None

    requested_targets = [str(candidate_id) for candidate_id in list((llm_policy or {}).get("target_candidate_ids") or []) if candidate_id]
    targets = requested_targets or _default_targets(critic_feedback=critic_feedback, selection_summary=selection_summary)
    stop = mode == "stop" or (mode in {"local_patch", "reference_guided_patch"} and operator is None)

    return {
        "task_name": str(task_name),
        "task_family": task_family,
        "language": language,
        "round_id": round_id,
        "mode": mode,
        "operator": operator,
        "target_candidate_ids": targets,
        "feedback_mode": feedback_mode,
        "retrieve_experience": bool((llm_policy or {}).get("retrieve_experience")),
        "retrieve_knowledge": bool((llm_policy or {}).get("retrieve_knowledge")),
        "lineage_action": lineage_action,
        "task_context": task_context,
        "stop": stop,
        "notes": list((llm_policy or {}).get("notes") or []),
        "agent_runtime": (llm_policy or {}).get("agent_runtime") if isinstance((llm_policy or {}).get("agent_runtime"), dict) else None,
    }
