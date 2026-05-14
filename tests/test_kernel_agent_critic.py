import unittest
from unittest.mock import patch

from kernel_agent.critic import analyze_round_outcome


def _snapshot(*, ok=True, stage="evaluate_candidate", status=None, payload=None, error=None):
    payload = dict(payload or {})
    if status is not None and "status" not in payload:
        payload["status"] = status
    return {
        "ok": ok,
        "stage": stage,
        "status": status or payload.get("status"),
        "payload": payload,
        "error": error,
    }


class KernelAgentCriticTests(unittest.TestCase):
    def test_llm_critic_route_uses_llm_structured_analysis(self):
        trajectory = {"schema_version": "agent_trajectory_v1", "loop_stage": "critic"}
        with patch(
            "kernel_agent.critic.analyze_round_outcome_with_llm",
            return_value={
                "severity": "repairable",
                "next_action": "repair",
                "next_action_reason": "LLM diagnosis",
                "recommended_strategy": "repair_compile_native_cuda",
                "recommended_action": "repair_candidate",
                "next_actions": ["repair candidate"],
                "should_repair": True,
                "should_query_knowledge": False,
                "should_query_experience": True,
                "should_retrieve_knowledge": False,
                "should_retrieve_experience": True,
                "should_switch_strategy": False,
                "should_switch_island": False,
                "root_cause_hypotheses": ["LLM says syntax issue"],
                "analysis_notes": ["LLM critic route"],
                "target_candidate_ids": ["relu-c000"],
                "error_type": "compile_error",
                "error_message": "expected ';'",
                "failure_stage": "evaluate_candidate",
            },
        ) as mock_llm_critic:
            feedback = analyze_round_outcome(
                task_name="relu",
                final_status="compile_failed",
                candidate_id="relu-c000",
                model="llm",
                evaluation_snapshot=_snapshot(
                    stage="evaluate_candidate",
                    status="compile_failed",
                    payload={
                        "status": "compile_failed",
                        "failure_summary": {
                            "error_type": "compile_error",
                            "error_message": "expected ';'",
                        },
                    },
                ),
                agent_trajectory=trajectory,
            )

        self.assertEqual(feedback["next_action"], "repair")
        self.assertEqual(feedback["analysis_notes"], ["LLM critic route"])
        self.assertEqual(feedback["target_candidate_ids"], ["relu-c000"])
        mock_llm_critic.assert_called_once()
        self.assertIsNone(mock_llm_critic.call_args.kwargs["heuristic_feedback"])
        self.assertEqual(mock_llm_critic.call_args.kwargs["agent_trajectory"], trajectory)

    def test_llm_critic_falls_back_to_heuristic_on_executor_failure(self):
        with patch(
            "kernel_agent.critic.analyze_round_outcome_with_llm",
            side_effect=RuntimeError("llm unavailable"),
        ):
            feedback = analyze_round_outcome(
                task_name="relu",
                final_status="compile_failed",
                model="llm",
                evaluation_snapshot=_snapshot(
                    stage="evaluate_candidate",
                    status="compile_failed",
                    payload={
                        "status": "compile_failed",
                        "failure_summary": {
                            "error_type": "compile_error",
                            "error_message": "expected ';'",
                        },
                    },
                ),
            )

        self.assertEqual(feedback["next_action"], "repair")
        self.assertEqual(feedback["recommended_strategy"], "repair_compile_native_cuda")
        self.assertIn("syntax", " ".join(feedback["root_cause_hypotheses"]).lower())
        self.assertEqual(feedback["agent_role"]["status"], "fallback_after_error")

    def test_llm_critic_fallback_does_not_attach_stale_generator_runtime(self):
        with patch(
            "kernel_agent.critic.analyze_round_outcome_with_llm",
            side_effect=ValueError("prompt assembly failed"),
        ), patch(
            "kernel_agent.critic.get_last_runtime_metadata",
            return_value={"role": "generator", "status": "success", "request_body_bytes": 12345},
        ):
            feedback = analyze_round_outcome(
                task_name="relu",
                final_status="success",
                candidate_id="relu-c000",
                model="llm",
            )

        self.assertEqual(feedback["agent_role"]["status"], "fallback_after_error")
        self.assertEqual(feedback["agent_role"]["fallback_error"]["type"], "ValueError")
        self.assertNotIn("agent_runtime", feedback)
        self.assertNotIn("runtime", feedback["agent_role"])

    def test_compile_failed_recommends_repair_and_experience_lookup(self):
        feedback = analyze_round_outcome(
            task_name="relu",
            final_status="compile_failed",
            candidate_snapshot=_snapshot(stage="generate_candidate", payload={"strategy": "inline_cuda_elementwise_kernel"}),
            evaluation_snapshot=_snapshot(
                stage="evaluate_candidate",
                status="compile_failed",
                payload={
                    "status": "compile_failed",
                    "failure_summary": {
                        "error_type": "compile_error",
                        "error_message": "expected ';' before '}' token",
                    },
                },
            ),
        )

        self.assertEqual(feedback["error_type"], "compile_error")
        self.assertTrue(feedback["should_repair"])
        self.assertTrue(feedback["should_retrieve_experience"])
        self.assertEqual(feedback["next_action"], "repair")
        self.assertEqual(feedback["recommended_strategy"], "repair_compile_native_cuda")
        self.assertEqual(feedback["recommended_action"], "repair_candidate")
        self.assertIn("syntax", " ".join(feedback["root_cause_hypotheses"]).lower())
        self.assertEqual(feedback["broken_invariant"], "candidate must compile")
        self.assertEqual(feedback["violated_contract"], "native kernel syntax and API contract")
        self.assertIn("repair syntax", feedback["likely_fix_direction"])

    def test_correctness_failed_recommends_reference_guided_repair(self):
        feedback = analyze_round_outcome(
            task_name="transpose_last_two_dims",
            final_status="correctness_failed",
            evaluation_snapshot=_snapshot(
                stage="evaluate_candidate",
                status="correctness_failed",
                payload={
                    "status": "correctness_failed",
                    "failure_summary": {
                        "error_type": "correctness_error",
                        "error_message": "mismatch at output index 3",
                    },
                },
            ),
        )

        self.assertEqual(feedback["error_type"], "correctness_error")
        self.assertTrue(feedback["should_repair"])
        self.assertTrue(feedback["should_retrieve_knowledge"])
        self.assertEqual(feedback["next_action"], "repair")
        self.assertEqual(feedback["recommended_strategy"], "repair_correctness_native_cuda")
        self.assertEqual(feedback["recommended_action"], "repair_candidate")
        self.assertEqual(feedback["broken_invariant"], "layout/index mapping")
        self.assertIn("reference semantics", feedback["violated_contract"])

    def test_benchmark_failed_recommends_strategy_switch(self):
        feedback = analyze_round_outcome(
            task_name="transpose_last_two_dims",
            final_status="benchmark_failed",
            evaluation_snapshot=_snapshot(
                stage="evaluate_candidate",
                status="benchmark_failed",
                payload={
                    "status": "benchmark_failed",
                    "failure_summary": {
                        "error_type": "benchmark_error",
                        "error_message": "runtime timeout during benchmark",
                    },
                },
            ),
        )

        self.assertEqual(feedback["error_type"], "benchmark_error")
        self.assertTrue(feedback["should_switch_strategy"])
        self.assertFalse(feedback["should_repair"])
        self.assertEqual(feedback["next_action"], "optimize")
        self.assertEqual(feedback["recommended_action"], "switch_strategy")

    def test_generate_failed_recommends_retry_generation(self):
        feedback = analyze_round_outcome(
            task_name="relu",
            final_status="generate_failed",
            candidate_snapshot=_snapshot(ok=False, stage="generate_candidate", error="model unavailable"),
        )

        self.assertEqual(feedback["error_type"], "tool_error")
        self.assertFalse(feedback["should_repair"])
        self.assertEqual(feedback["next_action"], "retry_generation")
        self.assertEqual(feedback["recommended_action"], "retry_generation")

    def test_success_transitions_into_optimization_without_repair(self):
        feedback = analyze_round_outcome(
            task_name="relu",
            final_status="success",
            evaluation_snapshot=_snapshot(
                stage="evaluate_candidate",
                status="success",
                payload={
                    "status": "success",
                    "benchmark": {"speedup": 1.2, "latency": 8.0, "executed": True},
                    "correctness": {"passed": True},
                    "compiled": True,
                },
            ),
        )

        self.assertEqual(feedback["error_type"], None)
        self.assertFalse(feedback["should_repair"])
        self.assertEqual(feedback["next_action"], "optimize")
        self.assertEqual(feedback["recommended_action"], "optimize_from_candidate")


if __name__ == "__main__":
    unittest.main()
