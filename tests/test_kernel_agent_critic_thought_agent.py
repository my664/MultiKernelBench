from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from kernel_agent.critic_thought_agent import (
    critic_thought_action_from_result,
    run_critic_thought_agent,
)


class CriticThoughtAgentTests(unittest.TestCase):
    def test_critic_thought_agent_returns_role_specific_evaluation_thought(self):
        prompts = []

        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            prompts.append(prompt)
            return {
                "critic_thought_action": {
                    "thought": {
                        "observation": "The candidate is correct but slower than the current safe checkpoint.",
                        "failure_interpretation": "This is an optimization rejection, not a correctness failure.",
                        "root_cause_hypothesis": "The mapping likely added overhead for a tiny workload.",
                        "evidence_used": ["evaluation_summary", "basic_perception", "operator_application"],
                        "uncertainty": "No profiler signal is available to separate launch overhead from memory traffic.",
                        "decision_reason": "Planner should avoid repeating the same mapping and branch from the safe baseline.",
                        "confidence": "medium",
                    },
                    "action": {
                        "error_type": "performance_regression",
                        "failure_stage": "benchmark",
                        "next_action": "optimize",
                        "repair_focus": "Do not repair correctness; change the optimization hypothesis.",
                        "resource_requests": [],
                        "risk_to_next_generator": ["repeating the slower mapping"],
                        "handoff_to_planner": "Prune this operator variant and ask for a different optimization hypothesis.",
                    },
                }
            }

        with patch(
            "kernel_agent.critic_thought_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ), patch(
            "kernel_agent.critic_thought_agent.get_last_runtime_metadata",
            return_value={"runtime_backend": "test"},
        ):
            result = run_critic_thought_agent(
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                final_status="success",
                candidate_id="local_sum_shard_pack-c003",
                critic_feedback={
                    "status": "success",
                    "error_type": "performance_regression",
                    "next_action": "optimize",
                },
                evidence_packet={
                    "agent_trace": {
                        "basic_perception": {"metrics": {"candidate_latency": 12.0, "baseline_latency": 10.0}},
                        "operator_application": {"operator_id": "agent_static_offsets"},
                    },
                    "evaluation": {"evaluation_payload": {"status": "success", "latency": 12.0}},
                },
                candidate_snapshot={"payload": {"candidate_id": "local_sum_shard_pack-c003"}},
                evaluation_snapshot={"payload": {"status": "success", "latency": 12.0}},
                record_snapshot={"payload": {"status": "success"}},
            )

        self.assertTrue(result.ok)
        prompt_payload = json.loads(prompts[0].split("\n\n", 1)[1])
        self.assertEqual(prompt_payload["schema_version"], "critic_thought_agent_input_v1")
        self.assertIn("context_view", prompt_payload)
        action = critic_thought_action_from_result(result)
        self.assertEqual(action["schema_version"], "critic_thought_action_v1")
        self.assertEqual(action["thought"]["confidence"], "medium")
        self.assertEqual(action["action"]["next_action"], "optimize")
        self.assertEqual(result.payload["agent_thought"]["created_by"], "critic_thought_agent")


if __name__ == "__main__":
    unittest.main()
