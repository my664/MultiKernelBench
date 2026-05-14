from __future__ import annotations

from typing import Any

from kernel_agent.llm_executor import analyze_round_outcome_with_llm, get_last_runtime_metadata, is_llm_model


def _payload(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(snapshot, dict):
        payload = snapshot.get("payload")
        if isinstance(payload, dict):
            return payload
    return {}


def _error_message(*snapshots: dict[str, Any] | None) -> str | None:
    for snapshot in snapshots:
        payload = _payload(snapshot)
        failure_summary = payload.get("failure_summary")
        if isinstance(failure_summary, dict) and failure_summary.get("error_message"):
            return str(failure_summary["error_message"])
        for key in ("error_message", "failure_summary_text", "compile_info", "correctness_info"):
            if payload.get(key):
                return str(payload[key])
        if isinstance(snapshot, dict) and snapshot.get("error"):
            return str(snapshot["error"])
    return None


def _infer_error_type(final_status: str | None, *snapshots: dict[str, Any] | None) -> str | None:
    for snapshot in snapshots:
        payload = _payload(snapshot)
        failure_summary = payload.get("failure_summary")
        if isinstance(failure_summary, dict) and failure_summary.get("error_type"):
            return str(failure_summary["error_type"])
        if payload.get("error_type"):
            return str(payload["error_type"])

    if final_status in {"generate_failed", "evaluate_failed", "record_failed"}:
        return "tool_error"
    if final_status == "compile_failed":
        return "compile_error"
    if final_status == "correctness_failed":
        return "correctness_error"
    if final_status == "benchmark_failed":
        return "benchmark_error"
    return None


def _failure_stage(
    candidate_snapshot: dict[str, Any] | None,
    evaluation_snapshot: dict[str, Any] | None,
    record_snapshot: dict[str, Any] | None,
) -> str | None:
    if isinstance(record_snapshot, dict) and record_snapshot.get("ok") is False:
        return record_snapshot.get("stage")
    if isinstance(evaluation_snapshot, dict):
        return evaluation_snapshot.get("stage")
    if isinstance(candidate_snapshot, dict):
        return candidate_snapshot.get("stage")
    return None


def _hypotheses_for(error_type: str | None, error_message: str | None) -> list[str]:
    message = (error_message or "").lower()
    hypotheses = []

    if error_type == "compile_error":
        hypotheses.append("候选代码存在语法(syntax)或接口级编译错误。")
        if any(token in message for token in ["syntax", "expected", "invalid", "literal", "token", ";"]):
            hypotheses.append("编译日志更像是语法(syntax)拼接或模板展开错误。")
        if any(token in message for token in ["unknown", "undefined", "not declared", "attribute"]):
            hypotheses.append("编译日志显示可能使用了错误的 API 名称或缺少必要符号。")
    elif error_type == "correctness_error":
        hypotheses.append("候选实现的语义与 reference 不一致。")
        if any(token in message for token in ["index", "shape", "stride", "layout", "mismatch"]):
            hypotheses.append("失败信息更像是 indexing、shape 或 layout 处理错误。")
    elif error_type == "benchmark_error":
        hypotheses.append("候选实现通过了基础编译/正确性，但运行时或性能阶段失败。")
        if any(token in message for token in ["timeout", "runtime", "launch", "resource"]):
            hypotheses.append("失败信息显示更像是 launch、资源占用或 benchmark 运行时问题。")
    elif error_type == "tool_error":
        hypotheses.append("失败发生在 agent/tooling 管线，而不是候选代码语义本身。")
        if any(token in message for token in ["model", "api", "unavailable", "timeout"]):
            hypotheses.append("问题更像是外部模型或工具调用链暂时不可用。")

    return hypotheses


def _failure_attribution(error_type: str | None, error_message: str | None) -> dict[str, str | None]:
    message = (error_message or "").lower()
    if error_type == "compile_error":
        return {
            "broken_invariant": "candidate must compile",
            "violated_contract": "native kernel syntax and API contract",
            "likely_fix_direction": "repair syntax, symbols, and launch interface before changing algorithm",
        }
    if error_type == "correctness_error":
        if any(token in message for token in ["layout", "stride", "shard", "index", "shape"]):
            return {
                "broken_invariant": "layout/index mapping",
                "violated_contract": "output must match reference semantics and layout",
                "likely_fix_direction": "preserve index mapping and layout order while changing tile parameters",
            }
        return {
            "broken_invariant": "reference semantics",
            "violated_contract": "candidate output must match reference",
            "likely_fix_direction": "compare against reference and repair semantic mismatch",
        }
    if error_type == "benchmark_error":
        return {
            "broken_invariant": "benchmark must execute reliably",
            "violated_contract": "candidate must remain runnable under benchmark protocol",
            "likely_fix_direction": "reduce unsafe resource usage or rollback to the latest correct checkpoint",
        }
    if error_type == "tool_error":
        return {
            "broken_invariant": "agent harness step must complete",
            "violated_contract": "tooling must produce a usable candidate or evaluation result",
            "likely_fix_direction": "retry or inspect the failed harness/tool stage before mutating code",
        }
    return {
        "broken_invariant": None,
        "violated_contract": None,
        "likely_fix_direction": None,
    }


def _recommendation(final_status: str | None, error_type: str | None) -> dict[str, Any]:
    if final_status == "success":
        return {
            "severity": "success",
            "next_action": "optimize",
            "next_action_reason": "当前候选已经写对，可以把它当成检查点并进入优化搜索。",
            "recommended_strategy": None,
            "recommended_action": "optimize_from_candidate",
            "next_actions": ["保留当前正确候选作为检查点，并基于它继续做优化尝试。"],
            "should_repair": False,
            "should_query_knowledge": True,
            "should_query_experience": True,
            "should_retrieve_knowledge": True,
            "should_retrieve_experience": True,
            "should_switch_strategy": True,
            "should_switch_island": False,
        }

    if error_type == "compile_error":
        return {
            "severity": "repairable",
            "next_action": "repair",
            "next_action_reason": "结构化编译错误通常适合做局部修补。",
            "recommended_strategy": "repair_compile_native_cuda",
            "recommended_action": "repair_candidate",
            "next_actions": ["基于编译日志修补候选代码。", "查询相同 error_type 的经验记录。"],
            "should_repair": True,
            "should_query_knowledge": False,
            "should_query_experience": True,
            "should_retrieve_knowledge": False,
            "should_retrieve_experience": True,
            "should_switch_strategy": False,
            "should_switch_island": False,
        }

    if error_type == "correctness_error":
        return {
            "severity": "repairable",
            "next_action": "repair",
            "next_action_reason": "正确性错误更适合参考 reference 做语义修补。",
            "recommended_strategy": "repair_correctness_native_cuda",
            "recommended_action": "repair_candidate",
            "next_actions": ["结合 reference 和失败摘要修补语义错误。", "检索相关知识规则和历史 lesson。"],
            "should_repair": True,
            "should_query_knowledge": True,
            "should_query_experience": True,
            "should_retrieve_knowledge": True,
            "should_retrieve_experience": True,
            "should_switch_strategy": False,
            "should_switch_island": False,
        }

    if error_type == "benchmark_error":
        return {
            "severity": "performance",
            "next_action": "optimize",
            "next_action_reason": "benchmark 阶段失败更适合保留当前正确版本并切换优化尝试。",
            "recommended_strategy": None,
            "recommended_action": "switch_strategy",
            "next_actions": ["保留当前检查点，切换生成或优化策略。", "检索性能/运行时相关知识。"],
            "should_repair": False,
            "should_query_knowledge": True,
            "should_query_experience": True,
            "should_retrieve_knowledge": True,
            "should_retrieve_experience": True,
            "should_switch_strategy": True,
            "should_switch_island": False,
        }

    if final_status == "generate_failed":
        return {
            "severity": "infrastructure",
            "next_action": "retry_generation",
            "next_action_reason": "失败发生在生成链路，先检查模型或工具可用性。",
            "recommended_strategy": None,
            "recommended_action": "retry_generation",
            "next_actions": ["优先检查模型或生成工具链是否可用，再决定是否重试生成。"],
            "should_repair": False,
            "should_query_knowledge": False,
            "should_query_experience": False,
            "should_retrieve_knowledge": False,
            "should_retrieve_experience": False,
            "should_switch_strategy": False,
            "should_switch_island": False,
        }

    if final_status == "evaluate_failed":
        return {
            "severity": "infrastructure",
            "next_action": "repair",
            "next_action_reason": "评测链路失败时，先保守保留候选并进入下一轮分析。",
            "recommended_strategy": "repair_compile_native_cuda",
            "recommended_action": "repair_candidate",
            "next_actions": ["优先检查评测链路错误，同时保留当前候选进入下一轮修补或重试。"],
            "should_repair": False,
            "should_query_knowledge": False,
            "should_query_experience": False,
            "should_retrieve_knowledge": False,
            "should_retrieve_experience": False,
            "should_switch_strategy": False,
            "should_switch_island": False,
        }

    if final_status == "record_failed":
        return {
            "severity": "infrastructure",
            "next_action": "stop",
            "next_action_reason": "失败发生在记录链路，优先检查持久化或经验库基础设施。",
            "recommended_strategy": None,
            "recommended_action": "check_tooling",
            "next_actions": ["优先检查记录链路，而不是直接修改候选代码。"],
            "should_repair": False,
            "should_query_knowledge": False,
            "should_query_experience": False,
            "should_retrieve_knowledge": False,
            "should_retrieve_experience": False,
            "should_switch_strategy": False,
            "should_switch_island": False,
        }

    return {
        "severity": "terminal",
        "next_action": "stop",
        "next_action_reason": "当前失败类型尚未归类，先停止并复核。",
        "recommended_strategy": None,
        "recommended_action": "stop_and_review",
        "next_actions": ["当前失败类型未归类，先人工或上层 policy 复核。"],
        "should_repair": False,
        "should_query_knowledge": False,
        "should_query_experience": False,
        "should_retrieve_knowledge": False,
        "should_retrieve_experience": False,
        "should_switch_strategy": False,
        "should_switch_island": False,
    }


def analyze_round_outcome(
    *,
    task_name: str,
    final_status: str | None,
    candidate_id: str | None = None,
    model: str | None = None,
    candidate_snapshot: dict[str, Any] | None = None,
    evaluation_snapshot: dict[str, Any] | None = None,
    record_snapshot: dict[str, Any] | None = None,
    candidate_summary: dict[str, Any] | None = None,
    agent_trajectory: dict[str, Any] | None = None,
    evidence_packet: dict[str, Any] | None = None,
) -> dict[str, Any]:
    llm_fallback_status = None
    llm_fallback_error = None
    if model is not None and is_llm_model(model):
        try:
            feedback = analyze_round_outcome_with_llm(
                task_name=task_name,
                final_status=final_status,
                candidate_id=candidate_id,
                candidate_snapshot=candidate_snapshot,
                evaluation_snapshot=evaluation_snapshot,
                record_snapshot=record_snapshot,
                candidate_summary=candidate_summary,
                heuristic_feedback=None,
                agent_trajectory=agent_trajectory,
                evidence_packet=evidence_packet,
            )
            feedback = dict(feedback)
            feedback.setdefault("task_name", task_name)
            feedback.setdefault("status", final_status)
            feedback["agent_role"] = {"role": "critic", "backend": "llm", "status": "invoked"}
            if isinstance(feedback.get("agent_runtime"), dict):
                feedback["agent_role"]["runtime"] = dict(feedback["agent_runtime"])
            if candidate_id and not feedback.get("target_candidate_ids"):
                feedback["target_candidate_ids"] = [candidate_id]
            if feedback.get("candidate_summary") is None:
                feedback["candidate_summary"] = candidate_summary
            return feedback
        except Exception as exc:
            llm_fallback_status = "fallback_after_error"
            llm_fallback_error = exc
            model = None

    error_type = _infer_error_type(final_status, record_snapshot, evaluation_snapshot, candidate_snapshot)
    error_message = _error_message(record_snapshot, evaluation_snapshot, candidate_snapshot)
    recommendation = _recommendation(final_status, error_type)
    attribution = _failure_attribution(error_type, error_message)

    feedback = {
        "task_name": task_name,
        "status": final_status,
        "error_type": error_type,
        "error_message": error_message,
        "failure_stage": _failure_stage(candidate_snapshot, evaluation_snapshot, record_snapshot),
        "root_cause_hypotheses": _hypotheses_for(error_type, error_message),
        "broken_invariant": attribution["broken_invariant"],
        "violated_contract": attribution["violated_contract"],
        "likely_fix_direction": attribution["likely_fix_direction"],
        "candidate_summary": candidate_summary,
        "target_candidate_ids": [candidate_id] if candidate_id else [],
        "analysis_notes": [],
    }
    if candidate_id:
        feedback["analysis_notes"].append("优先把本轮最新候选作为下一步分析对象。")
    feedback.update(recommendation)

    if llm_fallback_status:
        feedback["agent_role"] = {
            "role": "critic",
            "backend": "llm",
            "status": llm_fallback_status,
            "fallback_error": {
                "type": type(llm_fallback_error).__name__ if llm_fallback_error else None,
                "message": str(llm_fallback_error)[:500] if llm_fallback_error else "",
            },
        }
        runtime = get_last_runtime_metadata()
        runtime_role = str(runtime.get("role") or "").strip().lower() if isinstance(runtime, dict) else ""
        runtime_status = str(runtime.get("status") or "").strip().lower() if isinstance(runtime, dict) else ""
        if runtime and (runtime_role == "critic" or runtime_status == "failed"):
            feedback["agent_role"]["runtime"] = runtime
            feedback["agent_runtime"] = runtime
    else:
        feedback["agent_role"] = {"role": "critic", "backend": "heuristic", "status": "fallback_no_llm_model"}
    return feedback
