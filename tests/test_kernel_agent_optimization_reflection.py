import unittest

from kernel_agent.optimization_reflection import build_optimization_reflection


class KernelAgentOptimizationReflectionTests(unittest.TestCase):
    def test_reflection_adds_scope_confidence_and_transfer_fields_for_task_local_failure(self):
        reflection = build_optimization_reflection(
            task_name="local_sum_shard_pack",
            task_family="communication",
            candidate_id="local_sum_shard_pack-c020",
            generation_round=20,
            parent_candidate_id="local_sum_shard_pack-c000",
            optimization_plan={
                "baseline_candidate_id": "local_sum_shard_pack-c000",
                "mutation_intent": "try single program full tensor reduction",
                "operator_application": {
                    "operator_id": "triton_local_reduce_pack_single_program",
                    "operator_params": {
                        "program_mapping": "single_program_full_tensor",
                        "search_step": 0,
                    },
                },
            },
            optimization_feedback={
                "accepted": False,
                "improved": False,
                "correctness_passed": True,
                "rejection_reason": "performance_not_improved",
                "candidate_metric": 0.12,
                "baseline_metric": 0.08,
            },
            evaluation_payload={"status": "success"},
        )

        self.assertEqual(reflection["scope"], "task_local")
        self.assertEqual(reflection["confidence"], "medium")
        self.assertEqual(reflection["evidence_strength"], "single_task_local_rejection")
        self.assertEqual(reflection["operator_family"], "triton_local_reduce_pack")
        self.assertEqual(reflection["bottleneck_type"], "candidate_slower_than_safe_baseline")
        self.assertEqual(reflection["hardware_scope"], {})
        self.assertEqual(reflection["shape_scope"], {})
        self.assertEqual(reflection["contradicted_by"], [])
        self.assertIn("scope=task_local", reflection["lesson"])

    def test_reflection_marks_accepted_improvement_as_positive_task_local_memory(self):
        reflection = build_optimization_reflection(
            task_name="transpose_last_two_dims",
            task_family="communication",
            candidate_id="transpose_last_two_dims-c001",
            parent_candidate_id="transpose_last_two_dims-c000",
            optimization_plan={
                "baseline_candidate_id": "transpose_last_two_dims-c000",
                "operator_application": {
                    "operator_id": "triton_num_warps_mutation",
                    "operator_params": {"num_warps": 4},
                },
            },
            optimization_feedback={
                "accepted": True,
                "improved": True,
                "candidate_metric": 0.05,
                "baseline_metric": 0.08,
            },
            evaluation_payload={"status": "success"},
        )

        self.assertEqual(reflection["scope"], "task_local")
        self.assertEqual(reflection["confidence"], "medium")
        self.assertEqual(reflection["evidence_strength"], "single_task_local_improvement")
        self.assertEqual(reflection["operator_family"], "triton_num_warps")
        self.assertEqual(reflection["bottleneck_type"], "optimization_success")
        self.assertEqual(reflection["recommended_next_operator"], "continue_operator_family")


if __name__ == "__main__":
    unittest.main()
