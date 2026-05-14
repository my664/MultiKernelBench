import unittest
from unittest.mock import patch

from kernel_agent.repair_policy import select_repair_policy


class KernelAgentRepairPolicyTests(unittest.TestCase):
    def test_select_repair_policy_for_compile_error_prefers_local_patch_operator(self):
        policy = select_repair_policy(
            task_name="relu",
            task_family="activation",
            language="cuda",
            round_id=1,
            critic_feedback={
                "error_type": "compile_error",
                "next_action": "repair",
                "target_candidate_ids": ["relu-c000"],
                "should_retrieve_experience": True,
                "should_retrieve_knowledge": False,
            },
            selection_summary={"seed_candidate_ids": ["relu-c001"]},
        )

        self.assertEqual(policy["mode"], "local_patch")
        self.assertEqual(policy["operator"], "repair_compile_native_cuda")
        self.assertEqual(policy["target_candidate_ids"], ["relu-c000"])
        self.assertEqual(policy["lineage_action"], "continue_lineage")
        self.assertTrue(policy["retrieve_experience"])
        self.assertFalse(policy["retrieve_knowledge"])

    def test_select_repair_policy_for_triton_correctness_uses_reference_guided_operator(self):
        policy = select_repair_policy(
            task_name="transpose_last_two_dims",
            task_family="communication",
            language="triton",
            round_id=2,
            critic_feedback={
                "error_type": "correctness_error",
                "next_action": "repair",
                "target_candidate_ids": ["transpose_last_two_dims-c002"],
                "should_retrieve_experience": True,
                "should_retrieve_knowledge": True,
            },
            selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c001"]},
        )

        self.assertEqual(policy["mode"], "reference_guided_patch")
        self.assertEqual(policy["operator"], "repair_correctness_triton_comm")
        self.assertEqual(policy["target_candidate_ids"], ["transpose_last_two_dims-c002"])
        self.assertEqual(policy["lineage_action"], "continue_lineage")
        self.assertNotIn("prompt_requirements", policy)
        self.assertTrue(policy["retrieve_knowledge"])

    def test_select_repair_policy_falls_back_to_seed_candidates_when_targets_missing(self):
        policy = select_repair_policy(
            task_name="relu",
            task_family="activation",
            language="cuda",
            round_id=3,
            critic_feedback={
                "error_type": "compile_error",
                "next_action": "repair",
                "target_candidate_ids": [],
                "should_retrieve_experience": False,
                "should_retrieve_knowledge": False,
            },
            selection_summary={"seed_candidate_ids": ["relu-c010", "relu-c009"]},
        )

        self.assertEqual(policy["target_candidate_ids"], ["relu-c010", "relu-c009"])

    def test_select_repair_policy_uses_llm_route_when_model_is_llm(self):
        with patch(
            "kernel_agent.repair_policy._select_repair_policy_heuristic",
            side_effect=AssertionError("heuristic repair policy should only be fallback when LLM succeeds"),
        ) as mock_heuristic, patch(
            "kernel_agent.repair_policy.select_repair_policy_with_llm",
            return_value={
                "mode": "reference_guided_patch",
                "operator": "repair_correctness_triton_comm",
                "target_candidate_ids": ["transpose_last_two_dims-c002"],
                "feedback_mode": "reuse_failure_feedback",
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "lineage_action": "continue_lineage",
                "notes": ["repair_policy=llm"],
            },
        ) as mock_llm_policy:
            policy = select_repair_policy(
                task_name="transpose_last_two_dims",
                task_family="communication",
                language="triton",
                round_id=2,
                model="llm",
                critic_feedback={
                    "error_type": "correctness_error",
                    "target_candidate_ids": ["transpose_last_two_dims-c002"],
                    "should_retrieve_experience": True,
                    "should_retrieve_knowledge": True,
                },
                selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c001"]},
            )

        self.assertEqual(policy["operator"], "repair_correctness_triton_comm")
        self.assertEqual(policy["mode"], "reference_guided_patch")
        self.assertEqual(policy["target_candidate_ids"], ["transpose_last_two_dims-c002"])
        self.assertNotIn("prompt_requirements", policy)
        self.assertIn("repair_policy=llm", policy["notes"])
        mock_llm_policy.assert_called_once()
        self.assertIsNone(mock_llm_policy.call_args.kwargs["heuristic_policy"])
        mock_heuristic.assert_not_called()

    def test_select_repair_policy_falls_back_when_llm_route_fails(self):
        with patch(
            "kernel_agent.repair_policy.select_repair_policy_with_llm",
            side_effect=RuntimeError("llm repair policy unavailable"),
        ):
            policy = select_repair_policy(
                task_name="relu",
                task_family="activation",
                language="cuda",
                round_id=1,
                model="llm",
                critic_feedback={
                    "error_type": "compile_error",
                    "next_action": "repair",
                    "target_candidate_ids": ["relu-c000"],
                    "should_retrieve_experience": True,
                },
                selection_summary={"seed_candidate_ids": ["relu-c001"]},
            )

        self.assertEqual(policy["mode"], "local_patch")
        self.assertEqual(policy["operator"], "repair_compile_native_cuda")


if __name__ == "__main__":
    unittest.main()
