from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from kernel_agent.optimization_explorer_agent import run_optimization_explorer_agent, search_hypotheses_from_result


class OptimizationExplorerAgentTests(unittest.TestCase):
    def test_reads_prior_hypothesis_outcomes_and_reports_usage(self):
        prompts = []

        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            prompts.append(prompt)
            return {
                "search_hypotheses": {
                    "prior_outcomes_used": [
                        {
                            "hypothesis_id": "h1",
                            "outcome": "rejected",
                            "influence": "avoid repeating vectorized_store without a different alignment assumption",
                        }
                    ],
                    "hypotheses": [
                        {
                            "hypothesis_id": "h2",
                            "claim": "Change the mapping rather than repeat vectorized store.",
                            "why": "Prior h1 was correct but slower.",
                            "evidence_used": ["prior_hypothesis_outcomes"],
                            "proposed_experiments": ["alternative_thread_mapping"],
                            "expected_signal": "latency improves without repeating h1",
                            "risks": ["occupancy regression"],
                            "prune_when": ["correct but slower"],
                            "expand_when": ["correct and faster"],
                            "new_operator_candidates": [],
                        }
                    ],
                    "search_policy": {
                        "next_hypothesis_id": "h2",
                        "selection_reason": "Use rejected prior outcome as pruning evidence.",
                        "exploration_mode": "agent_defined_prior_outcome_guided_search",
                        "when_to_expand": "If h2 improves latency.",
                        "when_to_abandon": "If h2 is also slower.",
                    },
                }
            }

        generation_feedback = {
            "prior_hypothesis_outcomes": [
                {
                    "hypothesis_id": "h_direct",
                    "outcome": "implementation_failed",
                    "reason": "compile_error",
                    "implementation_failed": True,
                }
            ],
            "evidence_packet": {
                "experience": {
                    "retrieved": {
                        "optimization_lessons": [
                            {
                                "lesson": "h1 should be pruned for this task.",
                                "search_hypothesis_outcome": {
                                    "hypothesis_id": "h1",
                                    "outcome": "rejected",
                                    "reason": "correct_but_not_faster_than_safe_baseline",
                                    "prune_next": True,
                                },
                            }
                        ]
                    }
                },
                "agent_trace": {
                    "optimization_feedback": {
                        "search_hypothesis_outcome": {
                            "hypothesis_id": "h0",
                            "outcome": "supported",
                            "reason": "candidate_improved_primary_metric",
                            "expand_next": True,
                        }
                    }
                },
            }
        }

        with patch(
            "kernel_agent.optimization_explorer_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ), patch(
            "kernel_agent.optimization_explorer_agent.get_last_runtime_metadata",
            return_value={},
        ):
            result = run_optimization_explorer_agent(
                task_name="relu",
                task_family="activation",
                language="triton",
                strategy="optimize_latency",
                candidate_plan={"strategy": "optimize_latency"},
                generation_feedback=generation_feedback,
                agent_decision={"next_action": "optimize"},
            )

        self.assertTrue(result.ok)
        prompt_payload = json.loads(prompts[0].split("\n\n", 1)[1])
        self.assertEqual(prompt_payload["prior_hypothesis_outcomes"][0]["hypothesis_id"], "h1")
        self.assertEqual(prompt_payload["prior_hypothesis_outcomes"][1]["hypothesis_id"], "h0")
        self.assertEqual(prompt_payload["prior_hypothesis_outcomes"][2]["hypothesis_id"], "h_direct")
        self.assertIn("context_view", prompt_payload)
        self.assertNotIn("evidence", prompt_payload)
        search_hypotheses = search_hypotheses_from_result(result)
        self.assertEqual(search_hypotheses["prior_outcomes_used"][0]["hypothesis_id"], "h1")
        self.assertEqual(search_hypotheses["hypotheses"][0]["hypothesis_id"], "h2")
        self.assertEqual(result.payload["agent_thought"]["created_by"], "optimization_explorer_agent")
        self.assertEqual(result.payload["agent_thought"]["role"], "optimization_explorer")
        self.assertIn("Change the mapping", result.payload["agent_thought"]["hypothesis"])


if __name__ == "__main__":
    unittest.main()
