import unittest

from kernel_agent.evolution_policy import plan_population_step
from kernel_agent.schemas import PlanDecision


class KernelAgentEvolutionPolicyTests(unittest.TestCase):
    def test_plan_population_step_defaults_to_single_candidate_in_serial_mode(self):
        current_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        step = plan_population_step(
            current_plan=current_plan,
            agent_decision={"next_action": "generate", "seed_candidate_ids": []},
            pending_parent_candidate_id=None,
            pending_origin="initial",
            island_id="default",
            evolution_mode="serial_train",
        )

        self.assertEqual(step["island_id"], "default")
        self.assertEqual(step["expansion_count"], 1)
        self.assertEqual(len(step["candidate_plans"]), 1)
        self.assertEqual(step["candidate_plans"][0]["strategy"], "inline_cuda_elementwise_kernel")
        self.assertIsNone(step["candidate_plans"][0]["parent_candidate_id"])
        self.assertEqual(step["candidate_plans"][0]["variation_operator_id"], "generate_initial_candidate")
        self.assertEqual(step["candidate_plans"][0]["operator_application"]["operator_id"], "generate_initial_candidate")

    def test_plan_population_step_serial_mode_ignores_expansion_factor(self):
        current_plan = PlanDecision(
            task_name="transpose_last_two_dims",
            round_id=1,
            strategy="triton_comm_layout_transform",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        step = plan_population_step(
            current_plan=current_plan,
            agent_decision={
                "next_action": "rewrite",
                "task_family": "communication",
                "language": "triton",
                "seed_candidate_ids": ["transpose_last_two_dims-c000", "transpose_last_two_dims-c001"],
                "expansion_factor": 3,
                "candidate_strategies": ["a", "b", "c"],
            },
            pending_parent_candidate_id="transpose_last_two_dims-c000",
            pending_origin="rewrite",
            island_id="default",
            evolution_mode="serial_train",
        )

        self.assertEqual(step["expansion_count"], 1)
        self.assertEqual(len(step["candidate_plans"]), 1)
        self.assertEqual(step["candidate_plans"][0]["strategy"], "a")
        self.assertEqual(step["candidate_plans"][0]["parent_candidate_id"], "transpose_last_two_dims-c000")
        self.assertNotIn("operator_application", step["candidate_plans"][0])

    def test_plan_population_step_expands_across_seed_candidates_in_island_mode(self):
        current_plan = PlanDecision(
            task_name="transpose_last_two_dims",
            round_id=1,
            strategy="triton_comm_layout_transform",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        step = plan_population_step(
            current_plan=current_plan,
            agent_decision={
                "next_action": "rewrite",
                "seed_candidate_ids": ["transpose_last_two_dims-c000", "transpose_last_two_dims-c001"],
                "expansion_factor": 2,
                "candidate_strategies": ["triton_comm_layout_transform_a", "triton_comm_layout_transform_b"],
            },
            pending_parent_candidate_id="transpose_last_two_dims-c000",
            pending_origin="rewrite",
            island_id="default",
            evolution_mode="island_optimize",
        )

        self.assertEqual(step["expansion_count"], 2)
        self.assertEqual(
            [plan["parent_candidate_id"] for plan in step["candidate_plans"]],
            ["transpose_last_two_dims-c000", "transpose_last_two_dims-c001"],
        )
        self.assertEqual(
            [plan["strategy"] for plan in step["candidate_plans"]],
            ["triton_comm_layout_transform_a", "triton_comm_layout_transform_b"],
        )
        self.assertTrue(all(plan["island_id"] == "default" for plan in step["candidate_plans"]))
        self.assertTrue(all("operator_application" not in plan for plan in step["candidate_plans"]))

    def test_plan_population_step_leaves_optimize_operator_to_episode_agent(self):
        current_plan = PlanDecision(
            task_name="local_sum_shard_pack",
            round_id=2,
            strategy="generic memory coalescing rewrite",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        step = plan_population_step(
            current_plan=current_plan,
            agent_decision={
                "next_action": "optimize",
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "language": "triton",
                "strategy": "generic memory coalescing rewrite",
                "seed_candidate_ids": ["local_sum_shard_pack-c001"],
                "operator_application": {
                    "operator_id": "triton_local_reduce_pack_single_program",
                    "operator_params": {"program_mapping": "single_program_full_tensor", "num_warps": 1},
                    "target_candidate_ids": ["local_sum_shard_pack-c001"],
                },
                "optimization_plan": {
                    "task_name": "local_sum_shard_pack",
                    "baseline_candidate_id": "local_sum_shard_pack-c001",
                },
            },
            pending_parent_candidate_id="local_sum_shard_pack-c001",
            pending_origin="optimize",
            island_id="default",
            evolution_mode="serial_train",
        )

        candidate_plan = step["candidate_plans"][0]
        self.assertNotIn("variation_operator_id", candidate_plan)
        self.assertNotIn("operator_application", candidate_plan)


if __name__ == "__main__":
    unittest.main()
