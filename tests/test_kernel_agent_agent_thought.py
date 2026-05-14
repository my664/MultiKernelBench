import unittest

from kernel_agent.agent_thought import (
    AGENT_THOUGHT_SCHEMA_VERSION,
    build_agent_thought,
    coerce_agent_thought,
)


class KernelAgentThoughtTests(unittest.TestCase):
    def test_build_agent_thought_returns_structured_auditable_summary(self):
        thought = build_agent_thought(
            role="planner",
            stage="before_plan",
            observation="latest optimization candidate is slower than safe baseline",
            hypothesis="tile params repeated a failed operator",
            decision_reason="switch operator family before another generate call",
            risk="may lose a correct checkpoint if baseline is ignored",
            recommended_next="optimize from local_sum_shard_pack-c001 with a different operator",
            confidence=0.72,
            input_refs=["critic_feedback", "selection_summary"],
            evidence_refs=["optimization_lessons"],
            created_by="heuristic",
        )

        self.assertEqual(thought["schema_version"], AGENT_THOUGHT_SCHEMA_VERSION)
        self.assertEqual(thought["role"], "planner")
        self.assertEqual(thought["stage"], "before_plan")
        self.assertEqual(thought["confidence"], 0.72)
        self.assertEqual(thought["input_refs"], ["critic_feedback", "selection_summary"])
        self.assertEqual(thought["evidence_refs"], ["optimization_lessons"])
        self.assertNotIn("chain_of_thought", thought)

    def test_coerce_agent_thought_normalizes_agent_authored_summary(self):
        thought = coerce_agent_thought(
            raw={
                "observation": "memory reader found a repeated slower tiling lesson",
                "claim": "planner should avoid the same tile width",
                "why": "the same operator family already regressed latency",
                "uncertainty": "single-task evidence",
                "do_next": "choose a materially different hypothesis",
                "confidence": 0.7,
            },
            role="memory_reader",
            stage="before_planner",
            created_by="memory_reader_agent",
            input_refs=["critic_feedback"],
            evidence_refs=["optimization_lessons"],
        )

        self.assertEqual(thought["schema_version"], AGENT_THOUGHT_SCHEMA_VERSION)
        self.assertEqual(thought["role"], "memory_reader")
        self.assertEqual(thought["created_by"], "memory_reader_agent")
        self.assertIn("tiling", thought["observation"])
        self.assertIn("optimization_lessons", thought["evidence_refs"])

    def test_coerce_agent_thought_returns_none_when_agent_provided_no_thought_content(self):
        thought = coerce_agent_thought(
            raw={},
            role="planner",
            stage="after_plan",
            created_by="planner_agent",
        )

        self.assertIsNone(thought)
