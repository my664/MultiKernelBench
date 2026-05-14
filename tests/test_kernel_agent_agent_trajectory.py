import unittest

from kernel_agent.agent_trajectory import build_agent_trajectory


class KernelAgentTrajectoryTests(unittest.TestCase):
    def test_build_agent_trajectory_summarizes_shared_run_state(self):
        trajectory = build_agent_trajectory(
            task_name="transpose_last_two_dims",
            task_family="communication",
            language="triton",
            objective="train_then_optimize",
            round_id=2,
            loop_stage="planner",
            task_context={
                "stage": "repair_context",
                "fusion_goal": "distributed_fused_operator",
                "fusion_profile": {"fusion_stage": "primitive_correctness"},
            },
            population_summary={
                "has_correct_candidate": True,
                "active_candidate_ids": ["transpose_last_two_dims-c000", "transpose_last_two_dims-c002"],
                "correct_candidate_ids": ["transpose_last_two_dims-c000"],
                "best_candidate_id": "transpose_last_two_dims-c002",
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
                "latest_generation_round": 1,
            },
            selection_summary={
                "seed_candidate_ids": ["transpose_last_two_dims-c000"],
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
            },
            critic_feedback={
                "next_action": "repair",
                "error_type": "correctness_error",
                "root_cause_hypotheses": ["wrong shard order"],
            },
            agent_decision={
                "next_action": "rollback_to_last_correct",
                "strategy": "triton_comm_layout_transform",
                "resource_requests": [{"tool_name": "query_experience"}],
            },
            latest_candidate_id="transpose_last_two_dims-c002",
            latest_rollback_candidate_id="transpose_last_two_dims-c000",
            history=[{"round": 0}, {"round": 1}, {"round": 1}],
        )

        self.assertEqual(trajectory["schema_version"], "agent_trajectory_v1")
        self.assertEqual(trajectory["phase"], "optimizing")
        self.assertEqual(trajectory["task"]["fusion_profile"]["fusion_stage"], "primitive_correctness")
        self.assertEqual(trajectory["candidate_lineage"]["safe_baseline_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(trajectory["candidate_lineage"]["latest_rollback_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(trajectory["last_critic"]["error_type"], "correctness_error")
        self.assertEqual(trajectory["last_planner"]["resource_request_count"], 1)
        self.assertEqual(trajectory["history"]["round_count"], 2)


if __name__ == "__main__":
    unittest.main()
