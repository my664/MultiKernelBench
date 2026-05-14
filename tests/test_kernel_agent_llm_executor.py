import json
import inspect
import unittest
from pathlib import Path
from unittest.mock import patch

from kernel_agent import llm_executor


class KernelAgentLLMExecutorTests(unittest.TestCase):
    def test_llm_executor_does_not_define_local_role_output_schemas(self):
        source = inspect.getsource(llm_executor)

        self.assertNotIn("def _generation_schema", source)
        self.assertNotIn("def _critic_schema", source)
        self.assertNotIn("def _planner_schema", source)
        self.assertNotIn("def _repair_policy_schema", source)

    def test_run_llm_schema_is_compatibility_alias_for_project_llm_runtime(self):
        with patch.object(
            llm_executor,
            "run_agent_schema",
            return_value={"code": "print('ok')"},
        ) as mock_runtime:
            payload = llm_executor.run_llm_schema(
                prompt="Reply with JSON",
                schema={"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
                cwd=Path("/tmp/demo"),
            )

        self.assertEqual(payload["code"], "print('ok')")
        mock_runtime.assert_called_once()

    def test_run_llm_schema_uses_configured_runtime_timeout(self):
        with patch.object(
            llm_executor,
            "run_agent_schema",
            return_value={"ok": True},
        ) as mock_run:
            payload = llm_executor.run_llm_schema(
                prompt="Reply with JSON",
                schema={"type": "object"},
                timeout_sec=37,
            )

        self.assertTrue(payload["ok"])
        self.assertEqual(mock_run.call_args.kwargs["timeout_sec"], 37)

    def test_run_llm_schema_explicit_timeout_overrides_configured_timeout(self):
        with patch.object(
            llm_executor,
            "run_agent_schema",
            return_value={"ok": True},
        ) as mock_run:
            llm_executor.run_llm_schema(
                prompt="Reply with JSON",
                schema={"type": "object"},
                timeout_sec=11,
            )

        self.assertEqual(mock_run.call_args.kwargs["timeout_sec"], 11)

    def test_plan_next_round_with_llm_returns_structured_planner_decision(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {
                "agent_thought": {
                    "observation": "critic recommends another optimization from a correct seed",
                    "hypothesis": "latency can improve by changing the implementation family",
                    "decision_reason": "there is a correct checkpoint and optimize is allowed",
                    "risk": "operator choice must be delegated to episode agent",
                    "recommended_next": "optimize",
                    "confidence": 0.7,
                },
                "next_action": "optimize",
                "strategy": "inline_cuda_softmax_kernel",
                "seed_candidate_ids": ["relu-c001"],
                "rollback_candidate_id": "",
                "retrieve_experience": True,
                "retrieve_knowledge": False,
                "variation_operator_id": "vectorized_load_store",
                "operator_params": {"vector_width": 4},
                "variation_operator": {"operator_id": "vectorized_load_store", "operator_type": "optimize"},
                "operator_application": {
                    "schema_version": "variation_operator_application_v1",
                    "operator_id": "vectorized_load_store",
                    "operator_type": "optimize",
                    "operator_params": {"vector_width": 4},
                    "variation_operator": {"operator_id": "vectorized_load_store", "operator_type": "optimize"},
                },
                "optimization_plan": {
                    "objective": "performance",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_candidate_id": "relu-c000",
                    "rollback_candidate_id": "relu-c000",
                    "mutation_intent": "reduce latency",
                    "risk_level": "medium",
                    "fusion_plan": "{\"plan_author\":\"agent\",\"target_tile_ids\":[\"tile0\"],\"tile_plan\":{\"planner_policy\":\"agent_tile\"},\"buffer_plan\":{\"planner_policy\":\"agent_buffer\"},\"overlap_schedule\":{\"planner_policy\":\"agent_overlap\"}}",
                    "acceptance_criteria": "{\"must_pass_correctness\": true}",
                },
                "resource_requests": [
                    {
                        "tool_name": "query_experience",
                        "arguments_json": "{\"task_family\": \"activation\", \"limit\": 3}",
                        "reason": "reuse prior optimization lessons",
                    }
                ],
                "notes": ["llm planner route"],
            }

        with patch.object(
            llm_executor,
            "run_llm_schema",
            side_effect=fake_run_llm_schema,
        ):
            payload = llm_executor.plan_next_round_with_llm(
                task_name="relu",
                task_family="activation",
                round_id=1,
                language="cuda",
                critic_feedback={"next_action": "rewrite"},
                selection_summary={"seed_candidate_ids": ["relu-c000"]},
                heuristic_decision={"next_action": "rewrite"},
                evidence_packet={"schema_version": "generation_evidence_v1", "task": {"task_name": "relu"}},
            )

        self.assertIn('"role_contract"', captured["prompt"])
        self.assertIn('"evidence_packet"', captured["prompt"])
        self.assertIn('"optimization_protocol"', captured["prompt"])
        self.assertIn('"purpose":"decide_future"', captured["prompt"])
        self.assertIn('"allowed_actions"', captured["prompt"])
        self.assertNotIn('"available_variation_operators"', captured["prompt"])
        self.assertIn("agent_trace.thoughts", captured["prompt"])
        self.assertIn("optimization_lessons", captured["prompt"])
        self.assertIn("do not choose a catalog operator", captured["prompt"])
        self.assertIn("must author optimization_plan.fusion_plan yourself", captured["prompt"])
        self.assertEqual(payload["next_action"], "optimize")
        self.assertEqual(payload["strategy"], "inline_cuda_softmax_kernel")
        self.assertEqual(payload["seed_candidate_ids"], ["relu-c001"])
        self.assertIsNone(payload["rollback_candidate_id"])
        self.assertTrue(payload["retrieve_experience"])
        self.assertFalse(payload["retrieve_knowledge"])
        self.assertTrue(payload["use_episode_agent"])
        self.assertEqual(payload["agent_thoughts"][0]["created_by"], "planner_agent")
        self.assertIn("latency", payload["agent_thoughts"][0]["hypothesis"])
        self.assertIsNone(payload["variation_operator_id"])
        self.assertEqual(payload["operator_params"], {})
        self.assertEqual(payload["optimization_plan"]["baseline_candidate_id"], "relu-c000")
        self.assertEqual(payload["optimization_plan"]["fusion_plan"]["plan_author"], "agent")
        self.assertEqual(payload["optimization_plan"]["acceptance_criteria"], {"must_pass_correctness": True})
        self.assertNotIn("operator_application", payload["optimization_plan"])
        self.assertIn("context_budget_report", payload["agent_runtime"])
        self.assertEqual(payload["agent_runtime"]["context_budget_report"]["role"], "planner")
        self.assertNotIn("variation_operator_catalog", payload["agent_runtime"]["context_budget_report"]["sections_by_name"])
        self.assertEqual(
            payload["resource_requests"],
            [
                {
                    "tool_name": "query_experience",
                    "arguments": {"task_family": "activation", "limit": 3},
                    "reason": "reuse prior optimization lessons",
                }
            ],
        )

    def test_plan_next_round_with_llm_tolerates_malformed_optional_json_fields(self):
        def fake_run_llm_schema(prompt, schema, **kwargs):
            return {
                "agent_thought": {
                    "observation": "planner has a correct seed and malformed optional resource json",
                    "hypothesis": "continue optimize while dropping malformed optional request",
                    "decision_reason": "valid candidate and one valid knowledge request remain",
                    "risk": "missing experience query may reduce guidance",
                    "recommended_next": "optimize",
                    "confidence": 0.6,
                },
                "next_action": "optimize",
                "strategy": "try smaller tile",
                "seed_candidate_ids": ["relu-c001"],
                "rollback_candidate_id": "relu-c000",
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "variation_operator_id": "vectorized_load_store",
                "operator_params": {},
                "variation_operator": {},
                "operator_application": {},
                "optimization_plan": {
                    "objective": "performance",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_candidate_id": "relu-c000",
                    "rollback_candidate_id": "relu-c000",
                    "mutation_intent": "reduce latency",
                    "risk_level": "medium",
                    "acceptance_criteria": "must pass correctness",
                },
                "resource_requests": [
                    {
                        "tool_name": "query_experience",
                        "arguments_json": "not-json",
                        "reason": "malformed optional resource request",
                    },
                    {
                        "tool_name": "query_knowledge",
                        "arguments_json": "{\"task_family\": \"activation\"}",
                        "reason": "valid request survives",
                    },
                ],
                "notes": [],
            }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            payload = llm_executor.plan_next_round_with_llm(
                task_name="relu",
                task_family="activation",
                round_id=1,
                language="cuda",
                critic_feedback={"next_action": "optimize"},
                selection_summary={"seed_candidate_ids": ["relu-c000"], "best_correct_candidate_id": "relu-c000"},
            )

        self.assertEqual(payload["next_action"], "optimize")
        self.assertEqual(payload["optimization_plan"]["acceptance_criteria"], {})
        self.assertEqual(
            payload["resource_requests"],
            [
                {
                    "tool_name": "query_knowledge",
                    "arguments": {"task_family": "activation"},
                    "reason": "valid request survives",
                }
            ],
        )

    def test_critic_prompt_includes_evidence_packet(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {
                "severity": "repairable",
                "next_action": "repair",
                "next_action_reason": "compile error",
                "recommended_strategy": "repair_compile_native_cuda",
                "recommended_action": "repair_candidate",
                "next_actions": ["repair"],
                "should_repair": True,
                "should_query_knowledge": False,
                "should_query_experience": True,
                "should_retrieve_knowledge": False,
                "should_retrieve_experience": True,
                "should_switch_strategy": False,
                "should_switch_island": False,
                "root_cause_hypotheses": ["syntax"],
                "analysis_notes": ["diagnosed"],
                "target_candidate_ids": ["relu-c000"],
                "error_type": "compile_error",
                "error_message": "bad token",
                "failure_stage": "evaluate_candidate",
            }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            payload = llm_executor.analyze_round_outcome_with_llm(
                task_name="relu",
                final_status="compile_failed",
                evidence_packet={"schema_version": "generation_evidence_v1", "task": {"task_name": "relu"}},
            )

        self.assertEqual(payload["next_action"], "repair")
        self.assertIn('"role_contract"', captured["prompt"])
        self.assertIn('"evidence_packet"', captured["prompt"])
        self.assertIn('"purpose":"explain_past"', captured["prompt"])

    def test_generator_prompt_requires_structured_evidence_packet_usage(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {"code": "print('ok')", "summary": "mutated from evidence"}

        evidence_packet = {
            "schema_version": "generation_evidence_v1",
            "contracts": {"manifest": {"dtype": "float32"}},
            "knowledge": {"retrieved": {"entries": [{"title": "semantic prior"}]}},
            "experience": {"retrieved": {"lessons": [{"lesson": "avoid stale layout"}]}},
            "state": {"candidate_summary": {"best_correct_candidate_id": "relu-c000"}},
            "evaluation": {"failure_summary": {"error_type": "correctness_error"}},
            "agent_trace": {
                "performance_profile": {
                    "metrics": {"latency": 2.0, "baseline_latency": 3.0},
                }
            },
        }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            payload = llm_executor.generate_candidate_with_llm(
                "relu",
                "inline_cuda_elementwise_kernel",
                feedback={"evidence_packet": evidence_packet},
            )

        self.assertEqual(payload["code"], "print('ok')")
        self.assertIn("Evidence usage contract", captured["prompt"])
        self.assertIn("contracts: hard requirements", captured["prompt"])
        self.assertIn("knowledge: semantic and structural guidance", captured["prompt"])
        self.assertIn("experience: avoid repeated failures", captured["prompt"])
        self.assertIn("state: parent/checkpoint/rollback context", captured["prompt"])
        self.assertIn("evaluation: failure attribution and optimization direction", captured["prompt"])
        self.assertIn("agent_trace: planner intent, resource execution, and performance profile", captured["prompt"])
        self.assertIn("agent_trace.thoughts", captured["prompt"])
        self.assertIn("experience.retrieved.optimization_lessons", captured["prompt"])
        self.assertIn("avoid_repeating", captured["prompt"])
        self.assertIn("variation_operator: the concrete mutation operator", captured["prompt"])
        self.assertIn("The code must define the required_interface", captured["prompt"])
        self.assertIn("emit Python module code, not raw C/C++/CUDA source", captured["prompt"])
        self.assertIn("Respect allowed_libs and disallowed_patterns literally", captured["prompt"])
        self.assertIn("summary must describe the evidence-driven mutation or repair operator", captured["prompt"])

    def test_generator_prompt_uses_compact_context_view_instead_of_full_heavy_evidence(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {"code": "print('ok')", "summary": "used compact context"}

        evidence_packet = {
            "schema_version": "generation_evidence_v1",
            "task": {"task_name": "relu", "task_family": "activation", "language": "triton"},
            "contracts": {"manifest": {"allowed_libs": ["torch"], "dtype": "float32"}},
            "knowledge": {"retrieved": {"entries": [{"title": "keep short", "body": "HUGE_KNOWLEDGE_BODY" * 500}]}},
            "experience": {
                "retrieved": {
                    "failure_analyses": [
                        {"error_type": "compile_error", "error_message": "bad interface", "raw_log": "HUGE_EXPERIENCE_LOG" * 500}
                    ]
                }
            },
            "state": {"candidate_code": "class Model:\n    pass\n", "selection_summary": {"best_correct_candidate_id": "relu-c000"}},
            "evaluation": {"failure_summary": {"error_type": "correctness_error", "error_message": "ModelNew missing"}},
            "agent_trace": {
                "agent_decision": {"next_action": "repair", "variation_operator_id": "repair_interface_contract"},
                "operator_application": {"operator_id": "repair_interface_contract", "target_candidate_ids": ["relu-c000"]},
            },
        }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            llm_executor.generate_candidate_with_llm(
                "relu",
                "repair_interface_contract",
                feedback={"evidence_packet": evidence_packet},
                language="triton",
            )

        self.assertIn('"context_view"', captured["prompt"])
        self.assertIn('"must_read"', captured["prompt"])
        self.assertIn('"evidence_refs"', captured["prompt"])
        self.assertIn('"evidence_packet"', captured["prompt"])
        self.assertNotIn("HUGE_KNOWLEDGE_BODY", captured["prompt"])
        self.assertNotIn("HUGE_EXPERIENCE_LOG", captured["prompt"])
        self.assertIn("language=triton", captured["prompt"])
        self.assertIn("custom Triton kernel hot path", captured["prompt"])

    def test_generator_feedback_summary_references_evidence_packet_without_expanding_agent_trace(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {"code": "print('ok')", "summary": "used compact evidence ref"}

        evidence_packet = {
            "schema_version": "generation_evidence_v1",
            "task": {"task_name": "local_sum_shard_pack", "task_family": "communication", "language": "triton"},
            "agent_trace": {
                "trajectory": {
                    "last_planner": {
                        "notes": "TRACE_SHOULD_NOT_BE_EXPANDED_IN_FEEDBACK_SUMMARY" * 200
                    }
                }
            },
        }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            payload = llm_executor.generate_candidate_with_llm(
                "local_sum_shard_pack",
                "triton_comm_local_reduce_pack",
                feedback={"evidence_packet": evidence_packet},
                language="triton",
            )

        self.assertEqual(payload["code"], "print('ok')")
        self.assertIn('"ref_type":"full_evidence_omitted_from_prompt"', captured["prompt"])
        self.assertNotIn("TRACE_SHOULD_NOT_BE_EXPANDED_IN_FEEDBACK_SUMMARY", captured["prompt"])
        report = payload["agent_runtime"]["context_budget_report"]
        self.assertLess(report["sections_by_name"]["feedback_summary"], 2000)

    def test_planner_prompt_uses_budget_report_and_omits_heavy_history(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {
                "next_action": "optimize",
                "strategy": "triton_comm_local_reduce_pack",
                "seed_candidate_ids": ["local_sum_shard_pack-c001"],
                "rollback_candidate_id": "local_sum_shard_pack-c001",
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "variation_operator_id": "triton_local_reduce_pack_single_program",
                "operator_params": {"program_mapping": "single_program_full_tensor", "num_warps": 1},
                "variation_operator": {},
                "operator_application": {},
                "optimization_plan": {
                    "objective": "performance",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_candidate_id": "local_sum_shard_pack-c001",
                    "rollback_candidate_id": "local_sum_shard_pack-c001",
                    "mutation_intent": "specialize local reduce pack",
                    "risk_level": "medium",
                    "acceptance_criteria": {"must_pass_correctness": True},
                },
                "resource_requests": [],
                "notes": [],
            }

        heavy_history = "HISTORY_ENTRY_SHOULD_NOT_BE_IN_PROMPT" * 1000
        evidence_packet = {
            "schema_version": "generation_evidence_v1",
            "task": {
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "language": "triton",
                "tier": "smoke",
            },
            "contracts": {
                "manifest": {
                    "task_name": "local_sum_shard_pack",
                    "target_contract": {
                        "target": {"granularity": "kernel"},
                        "reference": {"expression": "x.sum(dim=-1).transpose(0, 1).contiguous()"},
                        "boundary": {"outputs": [{"shape": ["shards", "batch"]}]},
                    },
                }
            },
            "state": {
                "selection_summary": {
                    "best_correct_candidate_id": "local_sum_shard_pack-c001",
                    "seed_candidate_ids": ["local_sum_shard_pack-c001"],
                },
                "population_summary": {
                    "best_correct_candidate_id": "local_sum_shard_pack-c001",
                    "history": heavy_history,
                },
            },
            "agent_trace": {
                "critic_feedback": {"next_action": "optimize"},
                "performance_profile": {
                    "metrics": {"latency": 0.073, "baseline_latency": 0.048},
                    "comparison": {"improved": False, "rejection_reason": "performance_not_improved"},
                },
            },
        }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            payload = llm_executor.plan_next_round_with_llm(
                task_name="local_sum_shard_pack",
                task_family="communication",
                round_id=3,
                language="triton",
                critic_feedback={"next_action": "optimize"},
                selection_summary={"best_correct_candidate_id": "local_sum_shard_pack-c001"},
                population_summary={"best_correct_candidate_id": "local_sum_shard_pack-c001"},
                evidence_packet=evidence_packet,
            )

        self.assertNotIn("HISTORY_ENTRY_SHOULD_NOT_BE_IN_PROMPT", captured["prompt"])
        self.assertNotIn("triton_local_reduce_pack_single_program", captured["prompt"])
        self.assertIn("context_budget_report", payload["agent_runtime"])
        report = payload["agent_runtime"]["context_budget_report"]
        self.assertEqual(report["schema_version"], "context_budget_report_v1")
        self.assertEqual(report["role"], "planner")
        self.assertLess(report["prompt_bytes"], 40000)
        self.assertIn("context_view", report["sections_by_name"])
        self.assertIsNone(payload["variation_operator_id"])
        self.assertTrue(payload["use_episode_agent"])

    def test_planner_prompt_omits_full_task_context_experience(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {
                "next_action": "optimize",
                "strategy": "triton_comm_local_reduce_pack",
                "seed_candidate_ids": ["local_sum_shard_pack-c001"],
                "rollback_candidate_id": "local_sum_shard_pack-c001",
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "variation_operator_id": "triton_local_reduce_pack_single_program",
                "operator_params": {},
                "variation_operator": {},
                "operator_application": {},
                "optimization_plan": {
                    "objective": "performance",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_candidate_id": "local_sum_shard_pack-c001",
                    "rollback_candidate_id": "local_sum_shard_pack-c001",
                    "mutation_intent": "specialize local reduce pack",
                    "risk_level": "medium",
                    "acceptance_criteria": {},
                },
                "resource_requests": [],
                "notes": [],
            }

        task_context = {
            "task_name": "local_sum_shard_pack",
            "task_family": "communication",
            "language": "triton",
            "tier": "smoke",
            "manifest": {"task_name": "local_sum_shard_pack", "candidate_eval_target": "ModelNew"},
            "contracts": {"manifest": {"task_name": "local_sum_shard_pack"}},
            "experience": {
                "raw_attempts": [
                    {"raw_log": "TASK_CONTEXT_EXPERIENCE_SHOULD_NOT_BE_IN_PLANNER_PROMPT" * 300}
                ]
            },
            "candidate_code": "class ModelNew:\n    pass\n",
        }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            payload = llm_executor.plan_next_round_with_llm(
                task_name="local_sum_shard_pack",
                task_family="communication",
                round_id=4,
                language="triton",
                critic_feedback={"next_action": "optimize"},
                selection_summary={"best_correct_candidate_id": "local_sum_shard_pack-c001"},
                population_summary={"best_correct_candidate_id": "local_sum_shard_pack-c001"},
                task_context=task_context,
            )

        self.assertNotIn("TASK_CONTEXT_EXPERIENCE_SHOULD_NOT_BE_IN_PLANNER_PROMPT", captured["prompt"])
        report = payload["agent_runtime"]["context_budget_report"]
        self.assertLess(report["sections_by_name"]["task_context"], 8000)

    def test_planner_coerces_generic_operator_to_local_reduce_pack_for_local_sum_task(self):
        def fake_run_llm_schema(prompt, schema, **kwargs):
            return {
                "next_action": "optimize",
                "strategy": "generic memory coalescing rewrite",
                "seed_candidate_ids": ["local_sum_shard_pack-c001"],
                "rollback_candidate_id": "local_sum_shard_pack-c001",
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "variation_operator_id": "memory_coalescing_rewrite",
                "operator_params": {},
                "variation_operator": {},
                "operator_application": {
                    "operator_id": "memory_coalescing_rewrite",
                    "operator_params": {},
                    "target_candidate_ids": ["local_sum_shard_pack-c001"],
                },
                "optimization_plan": {
                    "objective": "performance",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_candidate_id": "local_sum_shard_pack-c001",
                    "rollback_candidate_id": "local_sum_shard_pack-c001",
                    "mutation_intent": "reduce memory traffic",
                    "risk_level": "medium",
                    "acceptance_criteria": {},
                },
                "resource_requests": [],
                "notes": [],
            }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            payload = llm_executor.plan_next_round_with_llm(
                task_name="local_sum_shard_pack",
                task_family="communication",
                round_id=5,
                language="triton",
                critic_feedback={"next_action": "optimize"},
                selection_summary={"best_correct_candidate_id": "local_sum_shard_pack-c001"},
                population_summary={"best_correct_candidate_id": "local_sum_shard_pack-c001"},
            )

        self.assertIsNone(payload["variation_operator_id"])
        self.assertIsNone(payload["operator_application"])
        self.assertTrue(payload["use_episode_agent"])
        self.assertNotIn("operator_application", payload["optimization_plan"])

    def test_llm_role_prompts_include_central_role_contracts(self):
        prompts = []

        def fake_run_llm_schema(prompt, schema, **kwargs):
            prompts.append(prompt)
            if "generator" in prompt:
                return {"code": "print('ok')", "summary": "generated"}
            if "critic" in prompt:
                return {
                    "severity": "repairable",
                    "next_action": "repair",
                    "next_action_reason": "compile error",
                    "recommended_strategy": "repair_compile_native_cuda",
                    "recommended_action": "repair_candidate",
                    "next_actions": ["repair"],
                    "should_repair": True,
                    "should_query_knowledge": False,
                    "should_query_experience": True,
                    "should_retrieve_knowledge": False,
                    "should_retrieve_experience": True,
                    "should_switch_strategy": False,
                    "should_switch_island": False,
                    "root_cause_hypotheses": ["syntax"],
                    "analysis_notes": ["diagnosed"],
                    "target_candidate_ids": ["relu-c000"],
                    "error_type": "compile_error",
                    "error_message": "bad token",
                    "failure_stage": "evaluate_candidate",
                }
            return {
                "next_action": "stop",
                "strategy": "",
                "seed_candidate_ids": [],
                "rollback_candidate_id": "",
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "resource_requests": [],
                "notes": [],
            }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            llm_executor.generate_candidate_with_llm("relu", "inline_cuda_elementwise_kernel")
            llm_executor.analyze_round_outcome_with_llm(task_name="relu", final_status="compile_failed")
            llm_executor.plan_next_round_with_llm(task_name="relu", task_family="activation", round_id=1)

        joined = "\n".join(prompts)
        self.assertIn('"role_contract"', joined)
        self.assertIn('"purpose":"produce_next_candidate"', joined)
        self.assertIn('"purpose":"explain_past"', joined)
        self.assertIn('"purpose":"decide_future"', joined)
        self.assertIn('"must_not"', joined)

    def test_select_repair_policy_with_llm_returns_structured_policy(self):
        with patch.object(
            llm_executor,
            "run_llm_schema",
            return_value={
                "mode": "reference_guided_patch",
                "operator": "repair_correctness_triton_comm",
                "target_candidate_ids": ["transpose_last_two_dims-c002"],
                "feedback_mode": "reuse_failure_feedback",
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "lineage_action": "continue_lineage",
                "notes": ["llm repair policy route"],
            },
        ):
            payload = llm_executor.select_repair_policy_with_llm(
                task_name="transpose_last_two_dims",
                task_family="communication",
                language="triton",
                round_id=2,
                critic_feedback={"error_type": "correctness_error"},
                selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c000"]},
                heuristic_policy={"operator": "repair_correctness_triton_comm"},
            )

        self.assertEqual(payload["mode"], "reference_guided_patch")
        self.assertEqual(payload["operator"], "repair_correctness_triton_comm")
        self.assertEqual(payload["target_candidate_ids"], ["transpose_last_two_dims-c002"])
        self.assertTrue(payload["retrieve_experience"])
        self.assertTrue(payload["retrieve_knowledge"])
        self.assertNotIn("prompt_requirements", payload)
        self.assertEqual(payload["lineage_action"], "continue_lineage")

    def test_repair_policy_prompt_uses_role_contract_not_heuristic_policy(self):
        captured = {}

        def fake_run_llm_schema(prompt, schema, **kwargs):
            captured["prompt"] = prompt
            return {
                "mode": "local_patch",
                "operator": "repair_compile_native_cuda",
                "target_candidate_ids": ["relu-c000"],
                "feedback_mode": "reuse_failure_feedback",
                "retrieve_experience": True,
                "retrieve_knowledge": False,
                "lineage_action": "continue_lineage",
                "notes": ["llm repair policy route"],
            }

        with patch.object(llm_executor, "run_llm_schema", side_effect=fake_run_llm_schema):
            llm_executor.select_repair_policy_with_llm(
                task_name="relu",
                task_family="activation",
                language="cuda",
                round_id=1,
                critic_feedback={"error_type": "compile_error"},
                heuristic_policy={"operator": "repair_compile_native_cuda"},
            )

        self.assertIn('"role_contract"', captured["prompt"])
        self.assertIn('"purpose": "constrain_repair_action"', captured["prompt"])
        self.assertNotIn('"heuristic_policy"', captured["prompt"])


if __name__ == "__main__":
    unittest.main()
