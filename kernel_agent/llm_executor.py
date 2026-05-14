from __future__ import annotations

import contextlib
import json
from copy import deepcopy
from pathlib import Path

from kernel_agent.agent_runtime import (
    get_last_runtime_metadata as get_agent_runtime_metadata,
    is_agent_model,
    run_agent_schema,
)
from kernel_agent.agent_runtime.env_config import get_agent_env
from kernel_agent.agent_thought import coerce_agent_thought
from kernel_agent.evidence_packet import build_agent_context_view
from kernel_agent.optimization_protocol import OPTIMIZATION_PROTOCOL
from kernel_agent.role_contracts import PLANNER_ALLOWED_ACTIONS, role_contract_prompt_payload, role_output_schema
from kernel_agent.variation_operators import normalize_operator_application


LLM_MODEL_NAME = "llm"
_PROMPT_TEXT_LIMIT = 1200
_PROMPT_CODE_LIMIT = 4000
_PROMPT_LIST_LIMIT = 3
_PLANNER_TEXT_LIMIT = 600
_PLANNER_CODE_REF_LIMIT = 240
_LAST_RUNTIME_METADATA: dict = {}
CONTEXT_BUDGET_SCHEMA_VERSION = "context_budget_report_v1"
_ROLE_PROMPT_BUDGET_BYTES = {
    "planner": 40_000,
    "generator": 60_000,
    "critic": 50_000,
    "repair_policy": 30_000,
}


def is_llm_model(model: str | None) -> bool:
    return is_agent_model(model)


def _compact_prompt_value(value, *, text_limit: int = _PROMPT_TEXT_LIMIT, depth: int = 0):
    if depth > 4:
        return "<max_depth_reached>"
    if isinstance(value, str):
        limit = _PROMPT_CODE_LIMIT if len(value) > _PROMPT_CODE_LIMIT and ("\n" in value or "class " in value or "def " in value) else text_limit
        if len(value) <= limit:
            return value
        return value[:limit] + f"...[truncated {len(value) - limit} chars]"
    if isinstance(value, list):
        compact = [_compact_prompt_value(item, text_limit=text_limit, depth=depth + 1) for item in value[:_PROMPT_LIST_LIMIT]]
        if len(value) > _PROMPT_LIST_LIMIT:
            compact.append({"omitted_count": len(value) - _PROMPT_LIST_LIMIT})
        return compact
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if key == "evidence_packet":
                compact[key] = {
                    "schema_version": item.get("schema_version") if isinstance(item, dict) else None,
                    "ref_type": "full_evidence_omitted_from_prompt",
                }
                continue
            if key in {"prompt", "response_content", "raw_log", "large_log", "body"}:
                compact[key] = _compact_prompt_value(item, text_limit=text_limit, depth=depth + 1)
                continue
            compact[key] = _compact_prompt_value(item, text_limit=text_limit, depth=depth + 1)
        return compact
    return value


def _compact_prompt_feedback(feedback):
    if not isinstance(feedback, dict):
        return _compact_prompt_value(feedback)
    keep_keys = (
        "stage",
        "status",
        "error",
        "payload",
        "retrieval_plan",
        "resource_execution",
        "fusion_context",
        "retrieved_manifest",
        "variation_operator_id",
        "variation_operator",
        "operator_application",
        "candidate_plan",
        "search_hypotheses",
        "optimization_hypothesis",
        "generator_iteration_state",
        "generator_plan",
        "generator_thought_action",
        "evidence_packet",
    )
    compact = {}
    for key in keep_keys:
        if key not in feedback:
            continue
        if key == "evidence_packet":
            compact[key] = _evidence_packet_ref(feedback.get(key))
        else:
            compact[key] = _compact_prompt_value(feedback[key])
    return compact


def _evidence_packet_ref(packet) -> dict:
    if not isinstance(packet, dict):
        return {"ref_type": "full_evidence_omitted_from_prompt", "available": False}
    return {
        "schema_version": packet.get("schema_version"),
        "ref_type": "full_evidence_omitted_from_prompt",
        "available_sections": [
            key
            for key in ("task", "contracts", "knowledge", "experience", "state", "evaluation", "agent_trace")
            if key in packet
        ],
    }


def _prompt_payload_json(prompt_payload: dict) -> str:
    return json.dumps(prompt_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _json_bytes(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def _text_bytes(value: str) -> int:
    return len(str(value or "").encode("utf-8"))


def _build_context_budget_report(role: str, prompt_payload: dict, prompt: str, *, budget_bytes: int | None = None) -> dict:
    role_key = str(role or "agent").strip().lower() or "agent"
    budget = int(budget_bytes or _ROLE_PROMPT_BUDGET_BYTES.get(role_key, 50_000))
    sections = []
    for name, value in prompt_payload.items():
        sections.append({"name": str(name), "bytes": _json_bytes(value)})
    prompt_bytes = _text_bytes(prompt)
    omitted_refs = []
    context_view = prompt_payload.get("context_view") if isinstance(prompt_payload.get("context_view"), dict) else {}
    evidence_refs = context_view.get("evidence_refs") if isinstance(context_view.get("evidence_refs"), dict) else {}
    for section_name, ref in evidence_refs.items():
        omitted_refs.append({"section": str(section_name), "ref": deepcopy(ref)})
    return {
        "schema_version": CONTEXT_BUDGET_SCHEMA_VERSION,
        "role": role_key,
        "budget_bytes": budget,
        "prompt_bytes": prompt_bytes,
        "sections": sections,
        "sections_by_name": {section["name"]: section["bytes"] for section in sections},
        "omitted_refs": omitted_refs,
        "over_budget": prompt_bytes > budget,
    }


def _runtime_metadata_with_context_budget(report: dict) -> dict:
    runtime = get_last_runtime_metadata()
    merged_report = deepcopy(report)
    request_body_bytes = runtime.get("request_body_bytes")
    if isinstance(request_body_bytes, (int, float)):
        merged_report["request_body_bytes"] = int(request_body_bytes)
        merged_report["over_budget"] = bool(
            merged_report.get("over_budget") or int(request_body_bytes) > int(merged_report.get("budget_bytes") or 0)
        )
    runtime["context_budget_report"] = merged_report
    return runtime


def _planner_role_contract(*, task_family: str | None, language: str | None, task_name: str | None = None) -> dict:
    return deepcopy(role_contract_prompt_payload("planner"))


def _compact_planner_task_context(task_context: dict | None) -> dict:
    if not isinstance(task_context, dict):
        return {}
    compact = {}
    for key in (
        "ok",
        "stage",
        "task_name",
        "task_family",
        "language",
        "tier",
        "fusion_goal",
        "fusion_profile",
        "contracts",
        "manifest",
        "language_preflight",
        "failure_context",
        "candidate_summary",
        "errors",
    ):
        if key in task_context:
            compact[key] = _compact_prompt_value(task_context[key], text_limit=_PLANNER_TEXT_LIMIT)
    if task_context.get("candidate_code") is not None:
        code = str(task_context.get("candidate_code") or "")
        compact["candidate_code_ref"] = {
            "available": bool(code),
            "char_count": len(code),
            "preview": _compact_prompt_value(code, text_limit=_PLANNER_CODE_REF_LIMIT),
            "ref_type": "candidate_code_omitted_from_planner_prompt",
        }
    if isinstance(task_context.get("experience"), dict):
        experience = task_context["experience"]
        compact["experience_ref"] = {
            "available": True,
            "ref_type": "task_context_experience_omitted_from_planner_prompt",
            "available_sections": sorted(str(key) for key in experience.keys()),
        }
    if isinstance(task_context.get("context_resources"), dict):
        compact["context_resources_ref"] = {
            "available": True,
            "ref_type": "context_resources_omitted_from_planner_prompt",
            "available_sections": sorted(str(key) for key in task_context["context_resources"].keys()),
        }
    return compact


def _compact_agent_trajectory_for_planner(agent_trajectory: dict | None) -> dict:
    if not isinstance(agent_trajectory, dict):
        return {}
    compact = {}
    for key in ("schema_version", "loop_stage", "round_id", "objective", "phase", "current_goal", "next_loop_order"):
        if key in agent_trajectory:
            compact[key] = _compact_prompt_value(agent_trajectory[key], text_limit=_PLANNER_TEXT_LIMIT)
    if isinstance(agent_trajectory.get("task"), dict):
        compact["task"] = _compact_prompt_value(agent_trajectory["task"], text_limit=_PLANNER_TEXT_LIMIT)
    if isinstance(agent_trajectory.get("candidate_lineage"), dict):
        compact["candidate_lineage"] = _compact_prompt_value(
            agent_trajectory["candidate_lineage"],
            text_limit=_PLANNER_TEXT_LIMIT,
        )
    if isinstance(agent_trajectory.get("last_critic"), dict):
        compact["last_critic"] = {
            key: _compact_prompt_value(agent_trajectory["last_critic"][key], text_limit=_PLANNER_TEXT_LIMIT)
            for key in (
                "status",
                "error_type",
                "failure_stage",
                "next_action",
                "next_action_reason",
                "recommended_strategy",
                "target_candidate_ids",
                "analysis_notes",
            )
            if key in agent_trajectory["last_critic"]
        }
    if isinstance(agent_trajectory.get("last_planner"), dict):
        compact["last_planner"] = {
            key: _compact_prompt_value(agent_trajectory["last_planner"][key], text_limit=_PLANNER_TEXT_LIMIT)
            for key in (
                "next_action",
                "strategy",
                "seed_candidate_ids",
                "rollback_candidate_id",
                "variation_operator_id",
                "operator_params",
                "notes",
            )
            if key in agent_trajectory["last_planner"]
        }
    if isinstance(agent_trajectory.get("last_retrieval"), dict):
        compact["last_retrieval"] = _compact_prompt_value(agent_trajectory["last_retrieval"], text_limit=300)
    return compact


def _thin_selection_summary(summary: dict | None) -> dict:
    if not isinstance(summary, dict):
        return {}
    keys = (
        "best_candidate_id",
        "best_correct_candidate_id",
        "seed_candidate_ids",
        "correct_candidate_ids",
        "discarded_candidate_ids",
        "selection_reason",
    )
    return {key: _compact_prompt_value(summary[key], text_limit=600) for key in keys if key in summary}


def _thin_population_summary(summary: dict | None) -> dict:
    if not isinstance(summary, dict):
        return {}
    keys = (
        "task_name",
        "task_family",
        "total_candidates",
        "has_correct_candidate",
        "best_candidate_id",
        "best_correct_candidate_id",
        "active_candidate_ids",
        "correct_candidate_ids",
        "failed_candidate_ids",
    )
    compact = {key: _compact_prompt_value(summary[key], text_limit=600) for key in keys if key in summary}
    checkpoints = []
    for checkpoint in list(summary.get("correct_checkpoints") or [])[:_PROMPT_LIST_LIMIT]:
        if not isinstance(checkpoint, dict):
            continue
        checkpoints.append(
            {
                key: checkpoint[key]
                for key in (
                    "candidate_id",
                    "status",
                    "latency",
                    "baseline_latency",
                    "speedup",
                    "effective_bandwidth_gbps",
                    "generation_round",
                )
                if key in checkpoint
            }
        )
    if checkpoints:
        compact["correct_checkpoints"] = checkpoints
    return compact


def _infer_runtime_role(prompt: str) -> str | None:
    lowered = prompt[:2000].lower()
    for role in ("generator", "critic", "planner", "repair_policy"):
        if f"the {role} role" in lowered or f'"role": "{role}"' in lowered:
            return role
    return None


def _set_last_runtime_metadata(metadata: dict | None) -> None:
    global _LAST_RUNTIME_METADATA
    _LAST_RUNTIME_METADATA = dict(metadata or {})


def get_last_runtime_metadata() -> dict:
    metadata = get_agent_runtime_metadata()
    return metadata if metadata else dict(_LAST_RUNTIME_METADATA)


def _configured_runtime_timeout_sec(default: int = 600) -> int:
    raw_value = get_agent_env("KERNEL_AGENT_RUNTIME_TIMEOUT_SEC")
    if raw_value in (None, ""):
        return default
    with contextlib.suppress(TypeError, ValueError):
        timeout = int(raw_value)
        if timeout > 0:
            return timeout
    return default


def run_llm_schema(prompt: str, schema: dict, *, cwd: Path | None = None, timeout_sec: int | None = None) -> dict:
    effective_timeout_sec = int(timeout_sec) if timeout_sec is not None else _configured_runtime_timeout_sec()
    return run_agent_schema(
        prompt,
        schema,
        cwd=cwd,
        timeout_sec=effective_timeout_sec,
        role=_infer_runtime_role(prompt),
    )


def generate_candidate_with_llm(
    task_name: str,
    strategy: str,
    *,
    feedback=None,
    language: str = "cuda",
    cwd: Path | None = None,
) -> dict:
    evidence_packet = feedback.get("evidence_packet") if isinstance(feedback, dict) else None
    context_view = build_agent_context_view("generator", evidence_packet=evidence_packet)
    prompt_payload = {
        "role_contract": role_contract_prompt_payload("generator"),
        "task_name": task_name,
        "language": language,
        "strategy": strategy,
        "context_view": context_view,
        "feedback_summary": _compact_prompt_feedback(feedback or {}),
        "variation_operator": (feedback or {}).get("variation_operator") if isinstance(feedback, dict) else None,
        "operator_application": (feedback or {}).get("operator_application") if isinstance(feedback, dict) else None,
    }
    prompt = (
        "You are the generator role for the kernel-agent loop.\n"
        "Follow `role_contract` strictly.\n"
        "Return JSON only following the schema.\n\n"
        "Generate exactly one candidate implementation. "
        "The `code` field must contain only the implementation source without Markdown fences. "
        "The evaluator executes `code` as a Python module with Python `exec`; even for language=cuda or language=triton, "
        "emit Python module code, not raw C/C++/CUDA source. "
        "When language=triton, preserve a custom Triton kernel hot path for kernel optimization tasks; torch may be used for "
        "module glue, allocation, or correctness-safe setup, but do not replace the optimized hot path with a torch builtin "
        "as an escape from Triton optimization unless the task contract explicitly requests a torch baseline. "
        "Use the feedback and retrieved resources when present.\n\n"
        "Evidence usage contract:\n"
        "- contracts: hard requirements. Preserve task semantics, target_contract boundary, manifest constraints, dtype/device/layout rules, and any retrieved_manifest facts.\n"
        "If target_contract is present, treat its target granularity, input/output boundary, reference expression, semantic invariants, and forbidden changes as non-negotiable.\n"
        "If expected_outputs or target_contract.boundary.outputs define an output shape, the candidate must return that exact logical shape and layout.\n"
        "The code must define the required_interface named in context_view.must_read.required_interface. "
        "Do not use the reference_interface or baseline eval target as the candidate entrypoint unless it is explicitly also the required_interface.\n"
        "Respect allowed_libs and disallowed_patterns literally; if a pattern or library is disallowed in the manifest, do not import it, call it, or hide it behind helper functions.\n"
        "- knowledge: semantic and structural guidance. Use retrieved references, primitive catalog entries, and domain notes to shape the implementation.\n"
        "If knowledge.retrieved.generator_preflight_report or generator_resource_handoff is present, treat it as the generator preflight agent's knowledge-search/readiness decision before code generation.\n"
        "- experience: avoid repeated failures. Apply retrieved lessons, failure analyses, successful attempts, and optimization lessons when relevant.\n"
        "Read experience.retrieved.optimization_lessons before mutating optimized candidates; obey avoid_repeating entries unless the prompt contains new evidence that changes the operator parameters or hypothesis.\n"
        "If experience.retrieved.memory_resource_handoff says ready_for_generation, use its required_context and reason as the memory reader's explicit stop-search handoff.\n"
        "If experience.retrieved.generator_preflight_report or generator_resource_handoff is present, treat it as the generator preflight agent's final search/readiness decision before code generation.\n"
        "- state: parent/checkpoint/rollback context. Treat parent candidate code and safe correct checkpoints as lineage constraints during repair or optimization.\n"
        "- evaluation: failure attribution and optimization direction. Fix the named failure first; during optimize, target the stated metric without breaking correctness.\n"
        "- agent_trace: planner intent, resource execution, and performance profile. Follow optimization_plan, respect resource_execution failures, and use performance_profile to choose a targeted mutation.\n"
        "Read agent_trace.thoughts as the current round's structured reasoning summaries. Do not repeat an operator that recent thoughts or optimization_lessons mark as avoid_repeating unless you can make a materially different mutation.\n"
        "If agent_trace.optimization_hypothesis or feedback_summary.optimization_hypothesis is present, treat it as the current optimization-world state: implement selected_hypothesis, honor search_policy, use selected_operator_candidate as guidance, and do not silently switch to an unrelated idea.\n"
        "If agent_trace.search_hypotheses or feedback_summary.search_hypotheses is present, use the selected hypothesis and search_policy as fallback optimization-space guidance; implement the selected hypothesis while preserving contracts and let evaluator judge it.\n"
        "If agent_trace.generator_plan or feedback_summary.generator_plan is present, treat it as the generator_plan_agent handoff: follow implementation_intent, code_change_plan, contract_requirements, correctness_risks, and avoid_repeating while still letting evaluator judge the result.\n"
        "If agent_trace.generator_iteration_state or feedback_summary.generator_iteration_state is present, treat it as the same-hypothesis local iteration state: use prior attempt outcomes to revise locally instead of restarting from an unrelated implementation.\n"
        "If agent_trace.generator_thought_action or feedback_summary.generator_thought_action is present, treat it as the generator's own pre-code thought action: follow implementation_intent, code_change_plan, required_checks_before_code, correctness_risks, avoid_repeating, local_iteration_decision, and handoff_to_code_generator as the implementation contract.\n"
        "When local_iteration_decision.attempt_index > 1, keep the code change scoped to change_from_previous and preserve preserve_from_previous unless local_iteration_decision.continuation_mode is abandon_or_escalate.\n"
        "- variation_operator: the concrete mutation operator. If present, apply operator_id, operator_type, and operator_params literally and do not invent a new mutation family.\n"
        "For optimize actions, mutate from the safe baseline or parent checkpoint identified in the evidence, preserve correctness, and do not keep changes that only make the candidate slower.\n"
        "The summary must describe the evidence-driven mutation or repair operator, name the variation operator when present, and name the evidence section(s) it used.\n\n"
        f"{_prompt_payload_json(prompt_payload)}"
    )
    context_budget_report = _build_context_budget_report("generator", prompt_payload, prompt)
    payload = run_llm_schema(prompt, role_output_schema("generator"), cwd=cwd)
    code = str(payload.get("code") or "").strip()
    if not code:
        raise RuntimeError("LLM generation returned an empty code field")
    summary = str(payload.get("summary") or "")
    return {
        "code": code,
        "response_content": code,
        "reasoning_content": summary,
        "agent_runtime": _runtime_metadata_with_context_budget(context_budget_report),
    }


def analyze_round_outcome_with_llm(
    *,
    task_name: str,
    final_status: str | None,
    candidate_id: str | None = None,
    candidate_snapshot: dict | None = None,
    evaluation_snapshot: dict | None = None,
    record_snapshot: dict | None = None,
    candidate_summary: dict | None = None,
    heuristic_feedback: dict | None = None,
    agent_trajectory: dict | None = None,
    evidence_packet: dict | None = None,
    cwd: Path | None = None,
) -> dict:
    context_view = build_agent_context_view("critic", evidence_packet=evidence_packet)
    prompt_payload = {
        "role_contract": role_contract_prompt_payload("critic"),
        "task_name": task_name,
        "final_status": final_status,
        "candidate_id": candidate_id,
        "context_view": context_view,
        "candidate_snapshot": _compact_prompt_value(candidate_snapshot or {}),
        "evaluation_snapshot": _compact_prompt_value(evaluation_snapshot or {}),
        "record_snapshot": _compact_prompt_value(record_snapshot or {}),
        "candidate_summary": _compact_prompt_value(candidate_summary or {}),
        "heuristic_feedback": _compact_prompt_value(heuristic_feedback or {}),
        "agent_trajectory": _compact_prompt_value(agent_trajectory or {}),
    }
    prompt = (
        "You are the critic role for the kernel-agent loop.\n"
        "Follow `role_contract` strictly.\n"
        "Read the structured round outcome and return a JSON diagnosis following the schema.\n"
        "Your next_action is only a planner-facing hint, not the final plan.\n"
        "Use empty string when a text field is unknown, and empty arrays when there are no items.\n\n"
        f"{_prompt_payload_json(prompt_payload)}"
    )
    payload = run_llm_schema(prompt, role_output_schema("critic"), cwd=cwd)
    return {
        "severity": str(payload.get("severity") or ""),
        "next_action": str(payload.get("next_action") or ""),
        "next_action_reason": str(payload.get("next_action_reason") or ""),
        "recommended_strategy": str(payload.get("recommended_strategy") or "") or None,
        "recommended_action": str(payload.get("recommended_action") or ""),
        "next_actions": list(payload.get("next_actions") or []),
        "should_repair": bool(payload.get("should_repair")),
        "should_query_knowledge": bool(payload.get("should_query_knowledge")),
        "should_query_experience": bool(payload.get("should_query_experience")),
        "should_retrieve_knowledge": bool(payload.get("should_retrieve_knowledge")),
        "should_retrieve_experience": bool(payload.get("should_retrieve_experience")),
        "should_switch_strategy": bool(payload.get("should_switch_strategy")),
        "should_switch_island": bool(payload.get("should_switch_island")),
        "root_cause_hypotheses": list(payload.get("root_cause_hypotheses") or []),
        "analysis_notes": list(payload.get("analysis_notes") or []),
        "target_candidate_ids": list(payload.get("target_candidate_ids") or []),
        "error_type": str(payload.get("error_type") or "") or None,
        "error_message": str(payload.get("error_message") or "") or None,
        "failure_stage": str(payload.get("failure_stage") or "") or None,
        "broken_invariant": str(payload.get("broken_invariant") or "") or None,
        "violated_contract": str(payload.get("violated_contract") or "") or None,
        "likely_fix_direction": str(payload.get("likely_fix_direction") or "") or None,
        "agent_runtime": get_last_runtime_metadata(),
    }


def plan_next_round_with_llm(
    *,
    task_name: str,
    task_family: str | None = None,
    round_id: int,
    language: str = "cuda",
    critic_feedback: dict | None = None,
    selection_summary: dict | None = None,
    population_summary: dict | None = None,
    task_context: dict | None = None,
    heuristic_decision: dict | None = None,
    agent_trajectory: dict | None = None,
    evidence_packet: dict | None = None,
    cwd: Path | None = None,
) -> dict:
    context_view = build_agent_context_view("planner", evidence_packet=evidence_packet)
    planner_contract = _planner_role_contract(task_family=task_family, language=language, task_name=task_name)
    prompt_payload = {
        "role_contract": planner_contract,
        "optimization_protocol": OPTIMIZATION_PROTOCOL,
        "task_name": task_name,
        "task_family": task_family,
        "round_id": round_id,
        "language": language,
        "context_view": context_view,
        "critic_feedback": _compact_prompt_value(critic_feedback or {}),
        "selection_summary": _thin_selection_summary(selection_summary),
        "population_summary": _thin_population_summary(population_summary),
        "task_context": _compact_planner_task_context(task_context),
        "heuristic_decision": _compact_prompt_value(heuristic_decision or {}),
        "agent_trajectory": _compact_agent_trajectory_for_planner(agent_trajectory),
        "allowed_actions": list(PLANNER_ALLOWED_ACTIONS),
    }
    prompt = (
        "You are the planner role for the kernel-agent loop.\n"
        "Follow `role_contract` strictly.\n"
        "Return JSON only following the schema.\n"
        "Choose exactly one next action from the allowed action space.\n"
        "Write agent_thought as your own concise decision thought: what you observed, what hypothesis drives the plan, why this action is chosen, risks, and the next recommended action.\n"
        "Only return rollback_to_last_correct when there is a valid correct checkpoint candidate.\n"
        "If next_action is optimize or rewrite, do not choose a catalog operator; set use_episode_agent=true so the optimization episode agent can propose the operator freely.\n"
        "If next_action is optimize or rewrite for a communication task in Triton, you must author optimization_plan.fusion_plan yourself: "
        "name the target tiles or tile communities, and specify tile_plan, buffer_plan, overlap_schedule, plus your rationale in the plan fields. "
        "Do not leave fusion_plan empty and do not rely on the harness to invent it for you.\n"
        "Read context_view.role_view.planner.agent_thoughts and agent_trace.thoughts before choosing an action.\n"
        "Read context_view.role_view.planner.experience_summary.optimization_lessons before choosing optimize.\n"
        "If context_view.role_view.planner.experience_summary.memory_reading_report is present, treat it as the memory_reader agent's interpretation: "
        "use accepted_lessons and avoid_repeating, and explain any deliberate rejection in notes.\n"
        "If context_view.role_view.planner.experience_summary.memory_resource_handoff is present, treat next_stage and ready_for_generation as the memory reader's post-search recommendation, not as an automatic override.\n"
        "Set use_resource_action_loop=true when your decision needs iterative resource search before generation; otherwise false and use resource_requests only for direct one-shot resource reads.\n"
        "Justify the action and resource needs against prior thoughts and lessons, especially avoid_repeating signals from optimization_lessons.\n"
        "Use empty string when a text field is unknown, and empty arrays when there are no items.\n\n"
        f"{_prompt_payload_json(prompt_payload)}"
    )
    context_budget_report = _build_context_budget_report("planner", prompt_payload, prompt)
    payload = run_llm_schema(prompt, role_output_schema("planner"), cwd=cwd)
    agent_thought = coerce_agent_thought(
        raw=payload.get("agent_thought") if isinstance(payload.get("agent_thought"), dict) else None,
        role="planner",
        stage="after_plan",
        created_by="planner_agent",
        input_refs=["critic_feedback", "selection_summary", "population_summary", "context_view"],
        evidence_refs=["planner_evidence_packet", "memory_reading_report", "optimization_lessons"],
        metadata={"round_id": round_id, "task_name": task_name},
    )
    variation_operator = payload.get("variation_operator")
    operator_application = payload.get("operator_application")
    resolved_operator_id = str(payload.get("variation_operator_id") or "").strip() or None
    resolved_operator_params = payload.get("operator_params") if isinstance(payload.get("operator_params"), dict) else None
    next_action = str(payload.get("next_action") or "")
    episode_owned_operator = next_action in {"optimize", "rewrite"}
    if episode_owned_operator:
        normalized_operator_application = None
        variation_operator = None
        resolved_operator_id = None
        resolved_operator_params = {}
    elif isinstance(operator_application, dict):
        normalized_operator_application = normalize_operator_application(
            operator_application,
            operator_id=resolved_operator_id,
            next_action=next_action,
            task_name=task_name,
            task_family=task_family,
            language=language,
            strategy=payload.get("strategy"),
            error_type=(critic_feedback or {}).get("error_type") if isinstance(critic_feedback, dict) else None,
            target_candidate_ids=list(payload.get("seed_candidate_ids") or []),
            parent_candidate_id=payload.get("seed_candidate_ids")[0] if payload.get("seed_candidate_ids") else None,
            baseline_candidate_id=payload.get("rollback_candidate_id") or (selection_summary or {}).get("best_correct_candidate_id"),
            operator_params=resolved_operator_params,
        )
    else:
        normalized_operator_application = normalize_operator_application(
            None,
            operator_id=resolved_operator_id,
            next_action=payload.get("next_action"),
            task_name=task_name,
            task_family=task_family,
            language=language,
            strategy=payload.get("strategy"),
            error_type=(critic_feedback or {}).get("error_type") if isinstance(critic_feedback, dict) else None,
            target_candidate_ids=list(payload.get("seed_candidate_ids") or []),
            parent_candidate_id=payload.get("seed_candidate_ids")[0] if payload.get("seed_candidate_ids") else None,
            baseline_candidate_id=payload.get("rollback_candidate_id") or (selection_summary or {}).get("best_correct_candidate_id"),
            operator_params=resolved_operator_params,
        )
    if not isinstance(variation_operator, dict):
        variation_operator = (
            normalized_operator_application.get("variation_operator")
            if isinstance(normalized_operator_application, dict)
            else None
        )
    optimization_plan = _decode_planner_optimization_plan(payload.get("optimization_plan"))
    if isinstance(optimization_plan, dict) and isinstance(normalized_operator_application, dict):
        optimization_plan["variation_operator_id"] = normalized_operator_application.get("operator_id")
        optimization_plan["operator_params"] = normalized_operator_application.get("operator_params")
        optimization_plan["variation_operator"] = normalized_operator_application.get("variation_operator")
        optimization_plan["operator_application"] = normalized_operator_application
    resource_requests = []
    for raw_request in payload.get("resource_requests") or []:
        if not isinstance(raw_request, dict):
            continue
        tool_name = raw_request.get("tool_name")
        arguments_json = raw_request.get("arguments_json")
        if not tool_name or not isinstance(arguments_json, str):
            continue
        arguments = _loads_optional_json_object(arguments_json)
        if not isinstance(arguments, dict):
            continue
        resource_requests.append(
            {
                "tool_name": str(tool_name),
                "arguments": arguments,
                "reason": str(raw_request.get("reason") or ""),
            }
        )
    decision = {
        "next_action": next_action,
        "strategy": str(payload.get("strategy") or "") or None,
        "seed_candidate_ids": list(payload.get("seed_candidate_ids") or []),
        "rollback_candidate_id": str(payload.get("rollback_candidate_id") or "") or None,
        "retrieve_experience": bool(payload.get("retrieve_experience")),
        "retrieve_knowledge": bool(payload.get("retrieve_knowledge")),
        "use_resource_action_loop": bool(payload.get("use_resource_action_loop")),
        "use_episode_agent": True if episode_owned_operator else bool(payload.get("use_episode_agent")),
        "variation_operator_id": (
            str(normalized_operator_application.get("operator_id") or resolved_operator_id or "")
            if isinstance(normalized_operator_application, dict)
            else None
        ),
        "operator_params": (
            dict(normalized_operator_application.get("operator_params") or resolved_operator_params or {})
            if isinstance(normalized_operator_application, dict)
            else {}
        ),
        "variation_operator": variation_operator
        or (normalized_operator_application.get("variation_operator") if isinstance(normalized_operator_application, dict) else None),
        "operator_application": normalized_operator_application,
        "resource_requests": resource_requests,
        "optimization_plan": optimization_plan,
        "notes": list(payload.get("notes") or []),
        "agent_runtime": _runtime_metadata_with_context_budget(context_budget_report),
    }
    if isinstance(agent_thought, dict):
        decision["agent_thoughts"] = [agent_thought]
    return decision


def _decode_planner_optimization_plan(plan) -> dict | None:
    if not isinstance(plan, dict):
        return None
    decoded = dict(plan)
    acceptance_criteria = decoded.get("acceptance_criteria")
    if isinstance(acceptance_criteria, str):
        decoded["acceptance_criteria"] = _loads_optional_json_object(acceptance_criteria) or {}
    elif not isinstance(acceptance_criteria, dict):
        decoded["acceptance_criteria"] = {}
    fusion_plan = decoded.get("fusion_plan")
    if isinstance(fusion_plan, str):
        decoded["fusion_plan"] = _loads_optional_json_object(fusion_plan) or {}
    elif not isinstance(fusion_plan, dict):
        decoded["fusion_plan"] = {}
    return decoded


def _loads_optional_json_object(value: str) -> dict | None:
    if not str(value or "").strip():
        return {}
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def select_repair_policy_with_llm(
    *,
    task_name: str,
    task_family: str | None = None,
    language: str = "cuda",
    round_id: int = 0,
    critic_feedback: dict | None = None,
    selection_summary: dict | None = None,
    task_context: dict | None = None,
    heuristic_policy: dict | None = None,
    cwd: Path | None = None,
) -> dict:
    prompt_payload = {
        "role_contract": role_contract_prompt_payload("repair_policy"),
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "round_id": round_id,
        "critic_feedback": critic_feedback or {},
        "selection_summary": selection_summary or {},
        "task_context": task_context or {},
    }
    prompt = (
        "You are the repair_policy role for the kernel-agent loop.\n"
        "Follow `role_contract` strictly.\n"
        "Return JSON only following the schema.\n"
        "Constrain an already chosen repair step; do not choose the next round action.\n"
        "Stay within the allowed repair operator space exposed in the role contract.\n"
        "Use empty string when a text field is unknown, and empty arrays when there are no items.\n\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False, indent=2, sort_keys=True)}"
    )
    payload = run_llm_schema(prompt, role_output_schema("repair_policy"), cwd=cwd)
    return {
        "mode": str(payload.get("mode") or ""),
        "operator": str(payload.get("operator") or "") or None,
        "target_candidate_ids": list(payload.get("target_candidate_ids") or []),
        "feedback_mode": str(payload.get("feedback_mode") or ""),
        "retrieve_experience": bool(payload.get("retrieve_experience")),
        "retrieve_knowledge": bool(payload.get("retrieve_knowledge")),
        "lineage_action": str(payload.get("lineage_action") or ""),
        "notes": list(payload.get("notes") or []),
        "agent_runtime": get_last_runtime_metadata(),
    }
