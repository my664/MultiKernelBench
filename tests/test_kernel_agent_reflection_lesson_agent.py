from __future__ import annotations

import unittest
from unittest.mock import patch

from kernel_agent.reflection_lesson_agent import merge_reflection_lesson, run_reflection_lesson_agent


class ReflectionLessonAgentTests(unittest.TestCase):
    def test_agent_outputs_memory_proposal_and_harness_normalizes_decision(self):
        def fake_run_agent_schema(prompt, schema, cwd=None, **kwargs):
            return {
                "agent_lesson": {
                    "lesson_status": "weak_lesson",
                    "claim": "Static single CTA has signal but needs paired confirmation.",
                    "why": "The hypothesis produced a correct candidate but paired benchmark was unstable.",
                    "scope": "task_local",
                    "confidence": "medium",
                    "evidence_strength": "single_noisy_hypothesis_outcome",
                    "conditions": ["local_sum_shard_pack smoke shape"],
                    "avoid_when": ["do not promote from noisy paired result"],
                    "do_next": ["repeat paired benchmark before expansion"],
                    "related_prior_lessons": [],
                    "contradicted_lessons": [],
                    "should_write_to_experience": True,
                    "agent_memory_proposal": {
                        "should_remember": True,
                        "memory_kind": "noisy hypothesis evidence",
                        "raw_lesson": "Static single CTA is correct with signal, but requires stable paired rebenchmark.",
                        "why_this_matters": "The signal is useful, but noisy paired evidence must not be promoted directly.",
                        "retrieval_hints": ["local_sum_shard_pack", "static_single_cta", "paired_unstable"],
                        "reuse_when": ["same fixed local_sum_shard_pack shape"],
                        "avoid_when": ["single noisy paired result"],
                        "rebenchmark_when": ["paired gate is unstable"],
                        "hypothesis_interpretation": "inconclusive_due_to_measurement_noise",
                    },
                }
            }

        with patch(
            "kernel_agent.reflection_lesson_agent.run_agent_schema",
            side_effect=fake_run_agent_schema,
        ), patch(
            "kernel_agent.reflection_lesson_agent.get_last_runtime_metadata",
            return_value={},
        ):
            result = run_reflection_lesson_agent(
                task_name="local_sum_shard_pack",
                task_family="communication",
                heuristic_reflection={
                    "candidate_id": "local_sum_shard_pack-c001",
                    "search_hypothesis_outcome": {
                        "hypothesis_id": "H1",
                        "outcome": "inconclusive",
                        "reason": "paired_rebenchmark_measurement_unstable",
                    },
                },
                optimization_plan={},
                optimization_feedback={},
                evaluation_payload={},
            )

        self.assertTrue(result.ok)
        lesson = result.payload["agent_lesson"]
        self.assertEqual(lesson["agent_memory_proposal"]["memory_kind"], "noisy hypothesis evidence")
        self.assertEqual(lesson["memory_write_decision"]["memory_type"], "measurement_noise")
        self.assertEqual(
            lesson["memory_write_decision"]["lesson_summary"],
            "Static single CTA is correct with signal, but requires stable paired rebenchmark.",
        )
        self.assertEqual(result.payload["agent_thought"]["created_by"], "reflection_lesson_agent")
        self.assertEqual(result.payload["agent_thought"]["role"], "reflection")
        self.assertIn("Static single CTA", result.payload["agent_thought"]["hypothesis"])

    def test_merge_reflection_lesson_carries_memory_write_decision(self):
        merged = merge_reflection_lesson(
            {"candidate_id": "relu-c001", "lesson": "heuristic text"},
            {
                "agent_lesson": {
                    "lesson_status": "insufficient_evidence",
                    "claim": "Do not write this as reusable memory.",
                    "why": "No meaningful optimization result.",
                    "scope": "task_local",
                    "confidence": "low",
                    "evidence_strength": "insufficient_evidence",
                    "conditions": [],
                    "avoid_when": [],
                    "do_next": [],
                    "related_prior_lessons": [],
                    "contradicted_lessons": [],
                    "should_write_to_experience": False,
                    "agent_memory_proposal": {
                        "should_remember": False,
                        "memory_kind": "skip",
                        "raw_lesson": "",
                        "why_this_matters": "trace only",
                        "retrieval_hints": ["relu"],
                        "reuse_when": [],
                        "avoid_when": [],
                        "rebenchmark_when": [],
                        "hypothesis_interpretation": "not_useful",
                    },
                }
            },
        )

        self.assertFalse(merged["should_write_to_experience"])
        self.assertEqual(merged["agent_memory_proposal"]["memory_kind"], "skip")
        self.assertEqual(merged["memory_write_decision"]["memory_type"], "skip")
        self.assertEqual(merged["lesson"], "heuristic text")


if __name__ == "__main__":
    unittest.main()
