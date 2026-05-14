from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from kernel_agent.optimization_episode_agent import (
    episode_decision_from_result,
    run_optimization_episode_agent,
)


class OptimizationEpisodeAgentTests(unittest.TestCase):
    def test_agent_can_create_operator_and_handoff_generation_directive(self):
        prompts = []
        schemas = []

        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            prompts.append(prompt)
            schemas.append(schema)
            return {
                "episode_decision": {
                    "action": "create_operator",
                    "rationale": "The prior mapping is noisy, so invent a static-shape mapping.",
                    "confidence": "medium",
                    "agent_operator_proposal": {
                        "agent_action_name": "invent a static-shape Triton microkernel operator",
                        "action_rationale": "The previous mapping was noisy and over-general.",
                        "operator_id": "agent_static_shape_reduce_pack",
                        "base_operator_refs": ["triton_local_reduce_pack_single_program"],
                        "operator_params": {"program_mapping": "agent_static_shape"},
                        "operator_hypothesis": "A static-shape mapping can beat prior noisy variants.",
                        "new_operator_description": "Use constants for B,S,W and simple output offsets.",
                        "implementation_constraints": ["preserve out[shard,batch]"],
                        "expected_hardware_effect": "Reduce index arithmetic and launch-body overhead.",
                        "risk_analysis": "wrong output layout",
                        "evidence_needed": ["latency against safe baseline"],
                        "avoid_repeating": ["warp2_stage3"],
                    },
                    "episode_reasoning": {
                        "tool_query_reason": "No new tool query is needed because prior observations already show noisy mapping and missing stable improvement.",
                        "observation_interpretation": "The observed prior mapping did not provide stable support, so the next attempt should test a different static-shape hypothesis.",
                        "performance_bottleneck_hypothesis": "Index arithmetic and generic mapping overhead dominate this tiny fixed-shape local reduction.",
                        "operator_improvement_rationale": "Static offsets should reduce per-element address arithmetic while preserving the output contract.",
                        "failure_disambiguation_plan": {
                            "implementation_failure_signals": ["compile error", "wrong output layout"],
                            "hypothesis_failure_signals": ["correct but slower than safe baseline"],
                            "inconclusive_signals": ["paired benchmark unstable"],
                            "next_measurement_if_inconclusive": "Run paired rebenchmark before expanding the operator.",
                        },
                    },
                    "created_operator": {
                        "operator_id": "agent_static_shape_reduce_pack",
                        "purpose": "Specialize the fixed tiny local reduce pack shape.",
                        "implementation_sketch": "Use constants for B,S,W and simple output offsets.",
                        "expected_hardware_effect": "Reduce index arithmetic and launch-body overhead.",
                        "risk_level": "medium",
                        "operator_params": {"program_mapping": "agent_static_shape"},
                    },
                    "selected_hypothesis": {
                        "hypothesis_id": "h_agent_static_shape",
                        "claim": "A static-shape mapping can beat prior noisy variants.",
                        "expected_signal": "Lower latency against safe baseline.",
                        "prune_when": ["correct but slower"],
                        "expand_when": ["stable paired improvement"],
                    },
                    "generator_directive": {
                        "parent_candidate_id": "local_sum_shard_pack-c000",
                        "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                        "implementation_intent": "Generate a new static-shape Triton candidate.",
                        "contract_requirements": ["preserve out[shard,batch]"],
                        "code_change_plan": ["replace generic offsets with static offsets"],
                        "performance_hypothesis": "less arithmetic overhead",
                        "correctness_risks": ["wrong output layout"],
                        "avoid_repeating": ["warp2_stage3"],
                        "fusion_plan": {
                            "plan_author": "agent",
                            "target_tile_ids": ["ag_tile_0"],
                            "target_community_ids": ["overlap_cluster"],
                            "tile_plan": {"policy": "static_offset_tile_cut"},
                            "buffer_plan": {"policy": "shared_staging_double_buffer"},
                            "overlap_schedule": {"policy": "ag_preload_then_compute"},
                        },
                        "fusion_rationale": "The AG tile is tiny, so keep the tile cut stable and increase overlap plus staging reuse.",
                        "handoff_to_generator": "Write the candidate from c000 using the created operator.",
                    },
                    "resource_requests": [],
                    "stop_reason": "",
                }
            }

        generation_feedback = {
            "prior_hypothesis_outcomes": [
                {
                    "hypothesis_id": "h_old",
                    "outcome": "rejected",
                    "reason": "paired_rebenchmark_not_improved",
                }
            ],
            "evidence_packet": {
                "contracts": {"target_contract": {"semantic_invariants": ["out[shard,batch]"]}},
                "state": {
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "tile_fusion_state": {
                        "focus_candidate": {
                            "tile_graph": {"nodes": [{"tile_id": "ag_tile_0"}]},
                            "tile_community": {"communities": [{"community_id": "overlap_cluster"}]},
                        }
                    },
                },
                "agent_trace": {
                    "performance_profile": {"promotion_readiness": {"ready": False}},
                    "optimization_episode_resource_observations": [
                        {"tool_name": "query_experience", "status": "success"}
                    ],
                },
            },
        }

        with patch(
            "kernel_agent.optimization_episode_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ), patch(
            "kernel_agent.optimization_episode_agent.get_last_runtime_metadata",
            return_value={"runtime_backend": "test"},
        ):
            result = run_optimization_episode_agent(
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                objective="optimize_latency",
                strategy="optimize from safe baseline",
                candidate_plan={"strategy": "optimize from safe baseline"},
                generation_feedback=generation_feedback,
                agent_decision={"next_action": "optimize"},
            )

        self.assertTrue(result.ok)
        prompt_payload = json.loads(prompts[0].split("\n\n", 1)[1])
        self.assertIn("allowed_actions", prompt_payload)
        self.assertIn("create_operator", prompt_payload["allowed_actions"])
        self.assertIn("inspect_performance", prompt_payload["allowed_actions"])
        self.assertIn("inspect_kernel_performance", prompt_payload["available_episode_tools"])
        self.assertIn("inspect_runtime_environment", prompt_payload["available_episode_tools"])
        self.assertIn("inspect_tensor_workload", prompt_payload["available_episode_tools"])
        self.assertIn("inspect_candidate_source", prompt_payload["available_episode_tools"])
        self.assertIn("inspect_benchmark_stability", prompt_payload["available_episode_tools"])
        self.assertIn("prior_hypothesis_outcomes", prompt_payload)
        self.assertIn(
            "episode_reasoning",
            schemas[0]["properties"]["episode_decision"]["required"],
        )
        self.assertIn(
            "fusion_plan",
            schemas[0]["properties"]["episode_decision"]["properties"]["generator_directive"]["required"],
        )
        self.assertIn(
            "fusion_rationale",
            schemas[0]["properties"]["episode_decision"]["properties"]["generator_directive"]["required"],
        )
        self.assertIn("performance bottleneck hypothesis", prompts[0])
        self.assertIn("implementation failure from hypothesis failure", prompts[0])
        self.assertIn("author generator_directive.fusion_plan", prompts[0])
        self.assertEqual(
            prompt_payload["episode_resource_state"]["observations"][0]["tool_name"],
            "query_experience",
        )
        decision = episode_decision_from_result(result)
        self.assertEqual(decision["action"], "create_operator")
        self.assertEqual(
            decision["agent_operator_proposal"]["agent_action_name"],
            "invent a static-shape Triton microkernel operator",
        )
        self.assertEqual(decision["operator_action"]["schema_version"], "normalized_operator_action_v1")
        self.assertIn("creation", decision["operator_action"]["canonical_tags"])
        self.assertEqual(decision["created_operator"]["operator_id"], "agent_static_shape_reduce_pack")
        self.assertEqual(decision["generator_directive"]["parent_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(
            decision["episode_reasoning"]["performance_bottleneck_hypothesis"],
            "Index arithmetic and generic mapping overhead dominate this tiny fixed-shape local reduction.",
        )
        self.assertEqual(
            decision["episode_reasoning"]["failure_disambiguation_plan"]["hypothesis_failure_signals"],
            ["correct but slower than safe baseline"],
        )
        self.assertEqual(decision["generator_directive"]["fusion_plan"]["plan_author"], "agent")
        self.assertIn("increase overlap", decision["generator_directive"]["fusion_rationale"])
        self.assertEqual(result.payload["agent_thought"]["created_by"], "optimization_episode_agent")
        self.assertEqual(result.payload["agent_thought"]["role"], "optimization_episode")
        self.assertIn("Index arithmetic", result.payload["agent_thought"]["hypothesis"])
        self.assertIn("correct but slower", result.payload["agent_thought"]["risk"])

    def test_episode_agent_rejects_missing_agent_fusion_directive_in_tile_fusion_context(self):
        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            return {
                "episode_decision": {
                    "action": "create_operator",
                    "rationale": "Need a tile-fusion-specific implementation update.",
                    "confidence": "medium",
                    "agent_operator_proposal": {
                        "agent_action_name": "invent a tile-fusion overlap operator",
                        "action_rationale": "The existing overlap policy is underperforming.",
                        "operator_id": "agent_tile_overlap",
                        "base_operator_refs": ["triton_local_reduce_pack_single_program"],
                        "operator_params": {"overlap": "more_aggressive"},
                        "operator_hypothesis": "A different overlap policy should improve latency.",
                        "new_operator_description": "Retune overlap and staging for the tile cluster.",
                        "implementation_constraints": ["preserve out[shard,batch]"],
                        "expected_hardware_effect": "Hide AG latency behind compute.",
                        "risk_analysis": "wrong output order",
                        "evidence_needed": ["paired latency against safe baseline"],
                        "avoid_repeating": ["warp2_stage3"],
                    },
                    "episode_reasoning": {
                        "tool_query_reason": "No new tool is needed.",
                        "observation_interpretation": "The tile cluster still leaves AG exposed.",
                        "performance_bottleneck_hypothesis": "Communication latency is insufficiently overlapped.",
                        "operator_improvement_rationale": "A more explicit tile-fusion plan is needed.",
                        "failure_disambiguation_plan": {
                            "implementation_failure_signals": ["wrong output order"],
                            "hypothesis_failure_signals": ["correct but slower than safe baseline"],
                            "inconclusive_signals": ["noisy paired latency"],
                            "next_measurement_if_inconclusive": "Run paired rebenchmark.",
                        },
                    },
                    "created_operator": {
                        "operator_id": "agent_tile_overlap",
                        "purpose": "Retune tile overlap.",
                        "implementation_sketch": "Change overlap scheduling for the AG tile cluster.",
                        "expected_hardware_effect": "Hide communication under compute.",
                        "risk_level": "medium",
                        "operator_params": {"overlap": "more_aggressive"},
                    },
                    "selected_hypothesis": {
                        "hypothesis_id": "h_tile_overlap",
                        "claim": "A retuned overlap schedule will reduce latency.",
                        "expected_signal": "lower paired latency",
                        "prune_when": ["correct but slower"],
                        "expand_when": ["stable paired improvement"],
                    },
                    "generator_directive": {
                        "parent_candidate_id": "local_sum_shard_pack-c000",
                        "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                        "implementation_intent": "Retune overlap scheduling.",
                        "contract_requirements": ["preserve out[shard,batch]"],
                        "code_change_plan": ["edit overlap path"],
                        "performance_hypothesis": "more overlap",
                        "correctness_risks": ["wrong output order"],
                        "avoid_repeating": ["warp2_stage3"],
                        "handoff_to_generator": "Generate the overlap change.",
                    },
                    "resource_requests": [],
                    "stop_reason": "",
                }
            }

        with patch(
            "kernel_agent.optimization_episode_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ):
            result = run_optimization_episode_agent(
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                objective="optimize_latency",
                strategy="optimize from safe baseline",
                candidate_plan={"strategy": "optimize from safe baseline"},
                generation_feedback={
                    "evidence_packet": {
                        "state": {
                            "tile_fusion_state": {
                                "focus_candidate": {
                                    "tile_graph": {"nodes": [{"tile_id": "ag_tile_0"}]},
                                }
                            }
                        }
                    }
                },
                agent_decision={"next_action": "optimize"},
            )

        self.assertFalse(result.ok)
        self.assertIn("fusion_plan", result.error)

    def test_prompt_compacts_heavy_evidence_and_preserves_language_boundary(self):
        prompts = []

        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            prompts.append(prompt)
            return {
                "episode_decision": {
                    "action": "create_operator",
                    "rationale": "Stay inside Triton kernel optimization.",
                    "confidence": "medium",
                    "episode_reasoning": {
                        "tool_query_reason": "No additional tool is needed before generating because language boundary and contract facts are already present.",
                        "observation_interpretation": "The available evidence says to remain in Triton and avoid torch builtin escape.",
                        "performance_bottleneck_hypothesis": "Index overhead in the custom Triton hot path is the current bottleneck hypothesis.",
                        "operator_improvement_rationale": "Static offsets may reduce arithmetic without leaving Triton.",
                        "failure_disambiguation_plan": {
                            "implementation_failure_signals": ["torch builtin escape", "wrong output layout"],
                            "hypothesis_failure_signals": ["correct Triton candidate is slower"],
                            "inconclusive_signals": ["noisy paired latency"],
                            "next_measurement_if_inconclusive": "Repeat paired benchmark.",
                        },
                    },
                    "created_operator": {
                        "operator_id": "agent_triton_static_offsets",
                        "purpose": "Optimize the Triton hot path.",
                        "implementation_sketch": "Use a custom Triton kernel with simpler offsets.",
                        "expected_hardware_effect": "Reduce arithmetic while preserving custom kernel execution.",
                        "risk_level": "medium",
                        "operator_params": {},
                    },
                    "selected_hypothesis": {
                        "hypothesis_id": "h_triton_static_offsets",
                        "claim": "A Triton static-offset variant can improve latency.",
                        "expected_signal": "lower paired latency",
                        "prune_when": [],
                        "expand_when": [],
                    },
                    "generator_directive": {
                        "parent_candidate_id": "local_sum_shard_pack-c000",
                        "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                        "implementation_intent": "Generate a Triton kernel candidate.",
                        "contract_requirements": ["preserve out[shard,batch]"],
                        "code_change_plan": ["keep custom Triton kernel in the hot path"],
                        "performance_hypothesis": "less index overhead",
                        "correctness_risks": ["wrong output layout"],
                        "avoid_repeating": [],
                        "handoff_to_generator": "Do not replace the hot path with torch builtin.",
                    },
                    "resource_requests": [],
                    "stop_reason": "",
                }
            }

        heavy_text = "HEAVY_EXPERIENCE_LOG_SHOULD_NOT_APPEAR" * 200
        heavy_decision_text = "HEAVY_AGENT_DECISION_CONTEXT_SHOULD_NOT_APPEAR" * 200
        generation_feedback = {
            "evidence_packet": {
                "schema_version": "generation_evidence_v1",
                "task": {"task_name": "local_sum_shard_pack", "task_family": "communication", "language": "triton"},
                "contracts": {
                    "manifest": {
                        "allowed_libs": ["torch", "triton"],
                        "target_contract": {
                            "candidate": {"required_interface": "ModelNew"},
                            "optimization": {"allowed_changes": ["rewrite_kernel"]},
                        },
                    }
                },
                "experience": {"retrieved": {"failure_analyses": [{"raw_log": heavy_text}]}},
                "agent_trace": {"agent_decision": {"next_action": "optimize"}},
            }
        }

        with patch(
            "kernel_agent.optimization_episode_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ), patch(
            "kernel_agent.optimization_episode_agent.get_last_runtime_metadata",
            return_value={"runtime_backend": "test"},
        ):
            result = run_optimization_episode_agent(
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                objective="optimize_latency",
                strategy="optimize from safe baseline",
                candidate_plan={"strategy": "optimize from safe baseline"},
                generation_feedback=generation_feedback,
                agent_decision={
                    "next_action": "optimize",
                    "strategy": "optimize latency",
                    "task_context": {"experience": heavy_decision_text},
                    "population_summary": {"active_candidate_ids": ["local_sum_shard_pack-c000"]},
                    "operator_application": {"operator_id": "triton_static_offsets"},
                },
            )

        self.assertTrue(result.ok)
        prompt_payload = json.loads(prompts[0].split("\n\n", 1)[1])
        self.assertNotIn("HEAVY_EXPERIENCE_LOG_SHOULD_NOT_APPEAR", prompts[0])
        self.assertNotIn("HEAVY_AGENT_DECISION_CONTEXT_SHOULD_NOT_APPEAR", prompts[0])
        self.assertEqual(prompt_payload["language_boundary"]["language"], "triton")
        self.assertIn("custom Triton kernel", " ".join(prompt_payload["language_boundary"]["hard_constraints"]))
        self.assertIn("torch builtin", " ".join(prompt_payload["language_boundary"]["forbidden_escapes"]))
        self.assertLess(len(prompts[0]), 35000)
        self.assertNotIn("task_context", prompt_payload["agent_decision"])
        self.assertEqual(result.payload["agent_thought"]["created_by"], "optimization_episode_agent")


if __name__ == "__main__":
    unittest.main()
