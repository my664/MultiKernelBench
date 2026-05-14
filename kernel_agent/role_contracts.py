from __future__ import annotations

from copy import deepcopy
from typing import Any

ROLE_CONTRACT_SCHEMA_VERSION = "role_contract_v1"

PLANNER_ALLOWED_ACTIONS = (
    "repair",
    "rewrite",
    "optimize",
    "rollback_to_last_correct",
    "retry_generation",
    "stop",
)

AVAILABLE_RESOURCE_TOOLS = (
    {
        "tool_name": "read_reference",
        "purpose": "Fetch task semantic knowledge when behavior or correctness is unclear.",
    },
    {
        "tool_name": "read_manifest",
        "purpose": "Fetch the evaluation contract when constraints are unclear.",
    },
    {
        "tool_name": "query_primitive_catalog",
        "purpose": "Fetch primitive details only when they are relevant to the current step.",
    },
    {
        "tool_name": "query_knowledge",
        "purpose": "Fetch public or task-semantic prior knowledge.",
    },
    {
        "tool_name": "query_experience",
        "purpose": "Fetch project-native successes, failures, and lessons.",
    },
)

REPAIR_POLICY_ALLOWED_MODES = (
    "local_patch",
    "reference_guided_patch",
    "rewrite_from_last_correct",
    "stop",
)

REPAIR_POLICY_ALLOWED_OPERATORS = (
    "repair_compile_native_cuda",
    "repair_correctness_native_cuda",
    "repair_compile_triton_comm",
    "repair_correctness_triton_comm",
)

REPAIR_POLICY_ALLOWED_FEEDBACK_MODES = (
    "reuse_failure_feedback",
    "clear_feedback",
)

REPAIR_POLICY_ALLOWED_LINEAGE_ACTIONS = (
    "continue_lineage",
    "rollback_lineage",
    "stop_lineage",
)

ROLE_CONTRACTS = {
    "critic": {
        "schema_version": ROLE_CONTRACT_SCHEMA_VERSION,
        "role": "critic",
        "purpose": "explain_past",
        "summary": "Read structured bench and candidate facts, diagnose what happened, and name missing evidence.",
        "inputs": [
            "evidence_packet",
            "agent_trajectory",
            "candidate_snapshot",
            "evaluation_snapshot",
            "record_snapshot",
            "candidate_summary",
        ],
        "outputs": [
            "severity",
            "next_action_hint",
            "root_cause_hypotheses",
            "analysis_notes",
            "resource_need_hints",
            "target_candidate_ids",
        ],
        "allowed_action_hints": list(PLANNER_ALLOWED_ACTIONS),
        "must_not": [
            "generate_code",
            "choose_final_plan",
            "execute_tools",
            "run_bench",
            "mutate_candidate_store",
        ],
    },
    "planner": {
        "schema_version": ROLE_CONTRACT_SCHEMA_VERSION,
        "role": "planner",
        "purpose": "decide_future",
        "summary": "Choose the next loop action, seed candidates, strategy, rollback target, and resource requests. Operator-level optimization proposals belong to the optimization episode agent.",
        "inputs": [
            "evidence_packet",
            "agent_trajectory",
            "critic_feedback",
            "selection_summary",
            "population_summary",
            "task_context",
        ],
        "outputs": [
            "agent_thought",
            "next_action",
            "strategy",
            "seed_candidate_ids",
            "rollback_candidate_id",
            "optimization_plan",
            "use_episode_agent",
            "resource_requests",
            "notes",
        ],
        "allowed_actions": list(PLANNER_ALLOWED_ACTIONS),
        "available_resource_tools": list(AVAILABLE_RESOURCE_TOOLS),
        "must_not": [
            "generate_code",
            "execute_tools",
            "execute_bench",
            "mutate_candidate_store",
            "hide_rollback_requirement",
            "choose_catalog_operator_for_optimize_or_rewrite",
        ],
    },
    "generator": {
        "schema_version": ROLE_CONTRACT_SCHEMA_VERSION,
        "role": "generator",
        "purpose": "produce_next_candidate",
        "summary": "Generate exactly one candidate implementation from planner decision and evidence packet.",
        "inputs": [
            "strategy",
            "evidence_packet",
            "optimization_plan",
            "agent_trajectory",
            "contracts",
            "target_contract",
            "knowledge",
            "experience",
            "variation_operator",
            "operator_application",
        ],
        "outputs": [
            "code",
            "summary",
        ],
        "must_not": [
            "choose_rollback",
            "execute_bench",
            "modify_repository_files",
            "write_multiple_candidates",
            "ignore_manifest_contract",
            "change_target_boundary",
            "change_reference_semantics",
        ],
    },
    "repair_policy": {
        "schema_version": ROLE_CONTRACT_SCHEMA_VERSION,
        "role": "repair_policy",
        "purpose": "constrain_repair_action",
        "summary": "Constrain a repair step chosen by planner/fallback without becoming a second planner.",
        "inputs": [
            "critic_feedback",
            "selection_summary",
            "task_context",
            "task_family",
            "language",
        ],
        "outputs": [
            "mode",
            "operator",
            "target_candidate_ids",
            "feedback_mode",
            "retrieve_experience",
            "retrieve_knowledge",
            "lineage_action",
            "notes",
        ],
        "allowed_modes": list(REPAIR_POLICY_ALLOWED_MODES),
        "allowed_operators": list(REPAIR_POLICY_ALLOWED_OPERATORS),
        "allowed_feedback_modes": list(REPAIR_POLICY_ALLOWED_FEEDBACK_MODES),
        "allowed_lineage_actions": list(REPAIR_POLICY_ALLOWED_LINEAGE_ACTIONS),
        "must_not": [
            "choose_next_round",
            "generate_code",
            "execute_tools",
            "run_bench",
            "mutate_candidate_store",
            "override_planner_action",
        ],
    },
}

ROLE_OUTPUT_SCHEMAS = {
    "generator": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "code": {"type": "string"},
            "summary": {"type": "string"},
        },
        "required": ["code", "summary"],
    },
    "critic": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "severity": {"type": "string"},
            "next_action": {"type": "string"},
            "next_action_reason": {"type": "string"},
            "recommended_strategy": {"type": "string"},
            "recommended_action": {"type": "string"},
            "next_actions": {"type": "array", "items": {"type": "string"}},
            "should_repair": {"type": "boolean"},
            "should_query_knowledge": {"type": "boolean"},
            "should_query_experience": {"type": "boolean"},
            "should_retrieve_knowledge": {"type": "boolean"},
            "should_retrieve_experience": {"type": "boolean"},
            "should_switch_strategy": {"type": "boolean"},
            "should_switch_island": {"type": "boolean"},
            "root_cause_hypotheses": {"type": "array", "items": {"type": "string"}},
            "analysis_notes": {"type": "array", "items": {"type": "string"}},
            "target_candidate_ids": {"type": "array", "items": {"type": "string"}},
            "error_type": {"type": "string"},
            "error_message": {"type": "string"},
            "failure_stage": {"type": "string"},
            "broken_invariant": {"type": "string"},
            "violated_contract": {"type": "string"},
            "likely_fix_direction": {"type": "string"},
        },
        "required": [
            "severity",
            "next_action",
            "next_action_reason",
            "recommended_strategy",
            "recommended_action",
            "next_actions",
            "should_repair",
            "should_query_knowledge",
            "should_query_experience",
            "should_retrieve_knowledge",
            "should_retrieve_experience",
            "should_switch_strategy",
            "should_switch_island",
            "root_cause_hypotheses",
            "analysis_notes",
            "target_candidate_ids",
            "error_type",
            "error_message",
            "failure_stage",
            "broken_invariant",
            "violated_contract",
            "likely_fix_direction",
        ],
    },
    "planner": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "agent_thought": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "observation": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "decision_reason": {"type": "string"},
                    "risk": {"type": "string"},
                    "recommended_next": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": [
                    "observation",
                    "hypothesis",
                    "decision_reason",
                    "risk",
                    "recommended_next",
                    "confidence",
                ],
            },
            "next_action": {"type": "string"},
            "strategy": {"type": "string"},
            "seed_candidate_ids": {"type": "array", "items": {"type": "string"}},
            "rollback_candidate_id": {"type": "string"},
            "retrieve_experience": {"type": "boolean"},
            "retrieve_knowledge": {"type": "boolean"},
            "use_resource_action_loop": {"type": "boolean"},
            "use_episode_agent": {"type": "boolean"},
            "optimization_plan": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "objective": {"type": "string"},
                    "primary_metric": {"type": "string"},
                    "direction": {"type": "string"},
                    "baseline_candidate_id": {"type": "string"},
                    "rollback_candidate_id": {"type": "string"},
                    "mutation_intent": {"type": "string"},
                    "risk_level": {"type": "string"},
                    "fusion_plan": {"type": "string"},
                    "acceptance_criteria": {"type": "string"},
                },
                "required": [
                    "objective",
                    "primary_metric",
                    "direction",
                    "baseline_candidate_id",
                    "rollback_candidate_id",
                    "mutation_intent",
                    "risk_level",
                    "fusion_plan",
                    "acceptance_criteria",
                ],
            },
            "resource_requests": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "tool_name": {"type": "string"},
                        "arguments_json": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["tool_name", "arguments_json", "reason"],
                },
            },
            "notes": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "agent_thought",
            "next_action",
            "strategy",
            "seed_candidate_ids",
            "rollback_candidate_id",
            "retrieve_experience",
            "retrieve_knowledge",
            "use_episode_agent",
            "optimization_plan",
            "resource_requests",
            "notes",
        ],
    },
    "repair_policy": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "mode": {"type": "string"},
            "operator": {"type": "string"},
            "target_candidate_ids": {"type": "array", "items": {"type": "string"}},
            "feedback_mode": {"type": "string"},
            "retrieve_experience": {"type": "boolean"},
            "retrieve_knowledge": {"type": "boolean"},
            "lineage_action": {"type": "string"},
            "notes": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "mode",
            "operator",
            "target_candidate_ids",
            "feedback_mode",
            "retrieve_experience",
            "retrieve_knowledge",
            "lineage_action",
            "notes",
        ],
    },
}


def get_role_contract(role: str) -> dict[str, Any]:
    try:
        return deepcopy(ROLE_CONTRACTS[role])
    except KeyError as exc:
        raise ValueError(f"Unknown agent role contract: {role}") from exc


def role_contract_prompt_payload(role: str) -> dict[str, Any]:
    return get_role_contract(role)


def role_output_schema(role: str) -> dict[str, Any]:
    try:
        return deepcopy(ROLE_OUTPUT_SCHEMAS[role])
    except KeyError as exc:
        raise ValueError(f"Unknown agent role output schema: {role}") from exc
