from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from kernel_agent.generator_thought_agent import (
    generator_thought_action_from_result,
    run_generator_thought_agent,
)


class GeneratorThoughtAgentTests(unittest.TestCase):
    def test_generator_thought_agent_returns_role_specific_implementation_thought(self):
        prompts = []

        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            prompts.append(prompt)
            return {
                "generator_thought_action": {
                    "thought": {
                        "observation": "The parent checkpoint is correct but slower than the safe baseline.",
                        "contract_understanding": "Return out[shard,batch] with the required ModelNew interface.",
                        "operator_understanding": "Apply a static Triton offset mapping without torch fallback.",
                        "evidence_used": ["target_contract", "third_layer_observations"],
                        "implementation_hypothesis": "Static offsets reduce tiny-kernel index overhead.",
                        "uncertainty": "No PTX or occupancy signal is available.",
                        "decision_reason": "The workload is tiny and previous dynamic mapping was slower.",
                        "confidence": "medium",
                    },
                    "action": {
                        "parent_candidate_id": "local_sum_shard_pack-c000",
                        "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                        "implementation_intent": "Rewrite only the Triton hot path.",
                        "code_change_plan": ["preserve ModelNew", "simplify tl.load/tl.store offsets"],
                        "correctness_risks": ["wrong output order"],
                        "avoid_repeating": ["torch fallback"],
                        "fusion_plan": {
                            "plan_author": "agent",
                            "target_tile_ids": ["ag_tile_0"],
                            "tile_plan": {"policy": "static_offset_tile_cut"},
                            "buffer_plan": {"policy": "shared_staging_double_buffer"},
                            "overlap_schedule": {"policy": "ag_preload_then_compute"},
                        },
                        "fusion_rationale": "The AG tile is tiny and index arithmetic dominates, so preserve the tile cut but increase overlap and shared staging reuse.",
                        "required_checks_before_code": ["target_contract", "parent_candidate_code"],
                        "local_iteration_decision": {
                            "hypothesis_id": "h_static_offsets",
                            "attempt_index": 2,
                            "continuation_mode": "local_performance_revision",
                            "previous_attempt_interpretation": "The previous same-hypothesis candidate was correct but slower.",
                            "local_change_scope": "Only revise offset arithmetic inside the Triton hot path.",
                            "preserve_from_previous": ["ModelNew interface", "output layout"],
                            "change_from_previous": ["tl.load offset expression"],
                            "abandon_or_escalate_if": ["second correct-but-slower result"],
                        },
                        "handoff_to_code_generator": "Generate code from this implementation thought.",
                    },
                }
            }

        with patch(
            "kernel_agent.generator_thought_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ), patch(
            "kernel_agent.generator_thought_agent.get_last_runtime_metadata",
            return_value={"runtime_backend": "test"},
        ):
            result = run_generator_thought_agent(
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                strategy="optimize_latency",
                candidate_plan={"strategy": "optimize_latency", "parent_candidate_id": "local_sum_shard_pack-c000"},
                generation_feedback={
                    "evidence_packet": {
                        "contracts": {"manifest": {"target_contract": {"semantic_invariants": ["preserve out"]}}},
                        "state": {
                            "tile_fusion_state": {
                                "focus_candidate": {
                                    "tile_graph": {"nodes": [{"tile_id": "ag_tile_0"}]},
                                    "tile_community": {"communities": [{"community_id": "overlap_cluster"}]},
                                }
                            }
                        },
                        "agent_trace": {
                            "operator_application": {"operator_id": "agent_static_offsets"},
                            "generator_iteration_state": {
                                "schema_version": "generator_iteration_state_v1",
                                "hypothesis_id": "h_static_offsets",
                                "attempt_index": 2,
                                "previous_attempt_count": 1,
                                "latest_attempt": {
                                    "candidate_id": "local_sum_shard_pack-c001",
                                    "outcome": "rejected",
                                    "reason": "correct_but_not_faster_than_safe_baseline",
                                },
                            },
                            "third_layer_observations": [{"payload": {"schema_version": "tensor_workload_observation_v1"}}],
                        },
                    }
                },
                agent_decision={"next_action": "optimize"},
            )

        self.assertTrue(result.ok)
        prompt_payload = json.loads(prompts[0].split("\n\n", 1)[1])
        self.assertEqual(prompt_payload["schema_version"], "generator_thought_agent_input_v1")
        self.assertIn("context_view", prompt_payload)
        self.assertEqual(prompt_payload["must_read"]["generator_iteration_state"]["attempt_index"], 2)
        self.assertIn("local_iteration_decision", prompts[0])
        action = generator_thought_action_from_result(result)
        self.assertEqual(action["schema_version"], "generator_thought_action_v1")
        self.assertEqual(action["thought"]["confidence"], "medium")
        self.assertEqual(action["action"]["parent_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(action["action"]["local_iteration_decision"]["continuation_mode"], "local_performance_revision")
        self.assertEqual(action["action"]["fusion_plan"]["plan_author"], "agent")
        self.assertIn("index arithmetic dominates", action["action"]["fusion_rationale"])

    def test_generator_thought_agent_rejects_missing_agent_fusion_plan_in_tile_fusion_context(self):
        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            return {
                "generator_thought_action": {
                    "thought": {
                        "observation": "Need a tile-fusion implementation adjustment.",
                        "contract_understanding": "Preserve the interface.",
                        "operator_understanding": "Keep the Triton hot path.",
                        "evidence_used": ["tile_fusion_state"],
                        "implementation_hypothesis": "Overlap policy should change.",
                        "uncertainty": "No issue.",
                        "decision_reason": "Need a new overlap policy.",
                        "confidence": "medium",
                    },
                    "action": {
                        "parent_candidate_id": "local_sum_shard_pack-c000",
                        "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                        "implementation_intent": "Change overlap policy.",
                        "code_change_plan": ["edit overlap path"],
                        "correctness_risks": ["wrong order"],
                        "avoid_repeating": [],
                        "required_checks_before_code": ["target_contract"],
                        "local_iteration_decision": {
                            "hypothesis_id": "h_overlap",
                            "attempt_index": 1,
                            "continuation_mode": "first_attempt",
                            "previous_attempt_interpretation": "none",
                            "local_change_scope": "overlap path",
                            "preserve_from_previous": ["interface"],
                            "change_from_previous": ["overlap schedule"],
                            "abandon_or_escalate_if": ["two failures"],
                        },
                        "handoff_to_code_generator": "Generate code.",
                    },
                }
            }

        with patch(
            "kernel_agent.generator_thought_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ):
            result = run_generator_thought_agent(
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                strategy="optimize_latency",
                candidate_plan={"strategy": "optimize_latency", "parent_candidate_id": "local_sum_shard_pack-c000"},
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


if __name__ == "__main__":
    unittest.main()
