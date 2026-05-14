import unittest
from unittest.mock import patch

from kernel_agent.planner import choose_initial_plan, choose_repair_plan, plan_initial_round, plan_next_round
from kernel_agent.schemas import PlanDecision


class KernelAgentPlannerTests(unittest.TestCase):
    def test_choose_initial_plan_relu_uses_elementwise_kernel(self):
        decision = choose_initial_plan("relu", "activation")

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.task_name, "relu")
        self.assertEqual(decision.strategy, "inline_cuda_elementwise_kernel")
        self.assertTrue(decision.must_use_native_kernel)
        self.assertFalse(decision.stop)

    def test_choose_initial_plan_swish_uses_fused_elementwise_kernel(self):
        decision = choose_initial_plan("swish", "activation")

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.task_name, "swish")
        self.assertEqual(decision.strategy, "inline_cuda_elementwise_fused_kernel")
        self.assertTrue(decision.must_use_native_kernel)
        self.assertFalse(decision.stop)

    def test_choose_initial_plan_other_task_defaults_to_softmax_kernel(self):
        decision = choose_initial_plan("gelu", "activation")

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.task_name, "gelu")
        self.assertEqual(decision.strategy, "inline_cuda_softmax_kernel")
        self.assertTrue(decision.must_use_native_kernel)
        self.assertFalse(decision.stop)

    def test_choose_initial_plan_scaled_interleaved_shard_pack_uses_triton_fused_pack(self):
        decision = choose_initial_plan("scaled_interleaved_shard_pack", "communication", language="triton")

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "triton_comm_fused_pack")
        self.assertFalse(decision.stop)

    def test_choose_initial_plan_local_sum_shard_pack_uses_triton_local_reduce_pack(self):
        decision = choose_initial_plan("local_sum_shard_pack", "communication", language="triton")

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "triton_comm_local_reduce_pack")
        self.assertFalse(decision.stop)

    def test_choose_repair_plan_compile_error_uses_native_cuda_repair(self):
        decision = choose_repair_plan(
            "relu",
            "activation",
            round_id=1,
            failure_summary={"error_type": "compile_error", "message": "missing symbol"},
        )

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "repair_compile_native_cuda")
        self.assertTrue(decision.must_use_native_kernel)
        self.assertFalse(decision.stop)
        self.assertEqual(decision.round_id, 1)
        self.assertEqual(decision.variation_operator_id, "repair_compile_native_cuda")
        self.assertEqual(decision.operator_application["operator_id"], "repair_compile_native_cuda")

    def test_choose_repair_plan_timeout_stops_phase_one(self):
        decision = choose_repair_plan(
            "relu",
            "activation",
            round_id=2,
            failure_summary={"error_type": "timeout", "message": "took too long"},
        )

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "stop_non_repairable_phase1")
        self.assertTrue(decision.stop)
        self.assertTrue(decision.must_use_native_kernel)
        self.assertIsNone(decision.variation_operator_id)

    def test_choose_repair_plan_correctness_error_uses_native_cuda_repair(self):
        decision = choose_repair_plan(
            "relu",
            "activation",
            round_id=3,
            failure_summary={"error_type": "correctness_error", "message": "wrong answer"},
        )

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "repair_correctness_native_cuda")
        self.assertTrue(decision.must_use_native_kernel)
        self.assertFalse(decision.stop)
        self.assertEqual(decision.round_id, 3)
        self.assertEqual(decision.variation_operator_id, "repair_correctness_native_cuda")

    def test_choose_repair_plan_routes_triton_communication_repairs_away_from_cuda(self):
        decision = choose_repair_plan(
            "transpose_last_two_dims",
            "communication",
            round_id=1,
            failure_summary={"error_type": "compile_error", "message": "bad triton kernel"},
            language="triton",
        )

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "repair_compile_triton_comm")
        self.assertFalse(decision.stop)
        self.assertIn("language=triton", decision.notes)

    def test_plan_next_round_uses_critic_feedback_for_repair(self):
        decision = plan_next_round(
            task_name="relu",
            task_family="activation",
            round_id=1,
            language="cuda",
            critic_feedback={
                "next_action": "repair",
                "recommended_strategy": "repair_compile_native_cuda",
                "should_query_experience": True,
                "should_query_knowledge": False,
                "target_candidate_ids": ["relu-c000"],
                "next_action_reason": "compile error is repairable",
            },
            selection_summary={"seed_candidate_ids": ["relu-c000", "relu-c001"]},
        )

        self.assertEqual(decision["next_action"], "repair")
        self.assertEqual(decision["strategy"], "repair_compile_native_cuda")
        self.assertEqual(decision["seed_candidate_ids"], ["relu-c000"])
        self.assertEqual(decision["repair_policy"]["mode"], "local_patch")
        self.assertEqual(decision["repair_policy"]["operator"], "repair_compile_native_cuda")
        self.assertEqual(decision["variation_operator_id"], "repair_compile_native_cuda")
        self.assertEqual(decision["operator_application"]["operator_id"], "repair_compile_native_cuda")
        self.assertTrue(decision["retrieve_experience"])
        self.assertFalse(decision["stop"])

    def test_plan_next_round_prefers_repair_policy_operator_over_conflicting_recommended_strategy(self):
        decision = plan_next_round(
            task_name="transpose_last_two_dims",
            task_family="communication",
            round_id=2,
            language="triton",
            critic_feedback={
                "next_action": "repair",
                "error_type": "compile_error",
                "recommended_strategy": "repair_compile_native_cuda",
                "target_candidate_ids": ["transpose_last_two_dims-c002"],
                "next_action_reason": "compile error is repairable",
            },
            selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c002"]},
        )

        self.assertEqual(decision["repair_policy"]["operator"], "repair_compile_triton_comm")
        self.assertEqual(decision["operator_application"]["operator_id"], "repair_compile_triton_comm")
        self.assertEqual(decision["strategy"], "repair_compile_triton_comm")

    def test_plan_next_round_uses_rewrite_when_critic_requests_strategy_switch(self):
        decision = plan_next_round(
            task_name="transpose_last_two_dims",
            task_family="communication",
            round_id=2,
            language="triton",
            critic_feedback={
                "next_action": "rewrite",
                "recommended_strategy": None,
                "should_query_experience": True,
                "should_query_knowledge": True,
                "target_candidate_ids": ["transpose_last_two_dims-c002"],
                "next_action_reason": "benchmark failure suggests a fresh rewrite",
            },
            selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c002", "transpose_last_two_dims-c001"]},
        )

        self.assertEqual(decision["next_action"], "rewrite")
        self.assertEqual(decision["strategy"], "triton_comm_layout_transform")
        self.assertEqual(decision["seed_candidate_ids"], ["transpose_last_two_dims-c002", "transpose_last_two_dims-c001"])
        self.assertTrue(decision["retrieve_experience"])
        self.assertTrue(decision["retrieve_knowledge"])
        self.assertTrue(decision["use_episode_agent"])
        self.assertIsNone(decision["variation_operator_id"])
        self.assertIsNone(decision["operator_application"])
        self.assertFalse(decision["stop"])

    def test_plan_next_round_uses_optimize_as_first_class_action_after_success(self):
        decision = plan_next_round(
            task_name="transpose_last_two_dims",
            task_family="communication",
            round_id=2,
            language="triton",
            critic_feedback={
                "next_action": "optimize",
                "recommended_strategy": "triton_comm_layout_transform",
                "should_query_experience": True,
                "should_query_knowledge": True,
                "target_candidate_ids": ["transpose_last_two_dims-c000"],
                "next_action_reason": "correct checkpoint is ready for performance optimization",
            },
            selection_summary={
                "seed_candidate_ids": ["transpose_last_two_dims-c000"],
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
            },
            population_summary={
                "has_correct_candidate": True,
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
            },
        )

        self.assertEqual(decision["next_action"], "optimize")
        self.assertEqual(decision["seed_candidate_ids"], ["transpose_last_two_dims-c000"])
        self.assertEqual(decision["strategy"], "triton_comm_layout_transform")
        self.assertEqual(decision["optimization_plan"]["baseline_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(decision["optimization_plan"]["rollback_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(decision["optimization_plan"]["primary_metric"], "latency")
        self.assertTrue(decision["optimization_plan"]["acceptance_criteria"]["must_pass_correctness"])
        self.assertTrue(decision["retrieve_experience"])
        self.assertTrue(decision["retrieve_knowledge"])
        self.assertTrue(decision["use_episode_agent"])
        self.assertIsNone(decision["variation_operator_id"])
        self.assertIsNone(decision["operator_application"])
        self.assertIn({"tool_name": "query_experience", "arguments": {"task_family": "communication", "error_type": None, "limit": 3}}, decision["resource_requests"])
        self.assertIn(
            {"tool_name": "query_primitive_catalog", "arguments": {"task_name": "transpose_last_two_dims", "language": "triton"}},
            decision["resource_requests"],
        )
        self.assertFalse(decision["stop"])

    def test_plan_next_round_generates_tile_fusion_delta_for_comm_optimize(self):
        decision = plan_next_round(
            task_name="local_sum_shard_pack",
            task_family="communication",
            round_id=3,
            language="triton",
            critic_feedback={
                "next_action": "optimize",
                "next_action_reason": "correct checkpoint is ready for tile-level overlap optimization",
                "optimization_feedback": {
                    "rejection_reason": "performance_not_improved",
                    "correctness_passed": True,
                },
            },
            selection_summary={
                "seed_candidate_ids": ["local_sum_shard_pack-c001"],
                "best_correct_candidate_id": "local_sum_shard_pack-c000",
            },
            population_summary={
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "language": "triton",
                "has_correct_candidate": True,
                "best_correct_candidate_id": "local_sum_shard_pack-c000",
                "correct_checkpoints": [{"candidate_id": "local_sum_shard_pack-c000", "latency": 0.0478}],
                "tile_fusion_state": {
                    "focus_candidate_id": "local_sum_shard_pack-c001",
                    "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                    "focus_candidate": {
                        "candidate_id": "local_sum_shard_pack-c001",
                        "tile_graph": {
                            "nodes": [{"tile_id": "ag_tile_0"}, {"tile_id": "gemm_tile_0"}],
                        },
                        "tile_community": {
                            "communities": [{"community_id": "overlap_cluster"}],
                        },
                        "fusion_plan": {
                            "tile_plan": {"cta_tile": [128, 128]},
                            "overlap_schedule": {"policy": "serial_issue"},
                        },
                    },
                },
            },
        )

        fusion_plan = decision["optimization_plan"]["fusion_plan"]
        self.assertTrue(fusion_plan["planner_generated"])
        self.assertEqual(fusion_plan["planner_generation_source"], "heuristic")
        self.assertEqual(fusion_plan["target_tile_ids"], ["ag_tile_0", "gemm_tile_0"])
        self.assertEqual(fusion_plan["target_community_ids"], ["overlap_cluster"])
        self.assertEqual(
            fusion_plan["overlap_schedule"]["planner_policy"],
            "increase_comm_compute_overlap",
        )
        self.assertEqual(
            fusion_plan["buffer_plan"]["planner_policy"],
            "double_buffer_shared_staging",
        )
        self.assertEqual(fusion_plan["tile_plan"]["cta_tile"], [128, 128])

    def test_plan_next_round_llm_route_preserves_agent_fusion_plan_when_present(self):
        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            return_value={
                "next_action": "optimize",
                "strategy": "triton_comm_local_reduce_pack",
                "seed_candidate_ids": ["local_sum_shard_pack-c000"],
                "rollback_candidate_id": None,
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "notes": ["planner=llm"],
                "optimization_plan": {
                    "objective": "performance",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_candidate_id": "local_sum_shard_pack-c000",
                    "rollback_candidate_id": "local_sum_shard_pack-c000",
                    "mutation_intent": "improve overlap",
                    "risk_level": "medium",
                    "fusion_plan": {
                        "plan_author": "agent",
                        "target_tile_ids": ["ag_tile_0"],
                        "tile_plan": {"planner_policy": "agent_selected_tile_cut"},
                        "buffer_plan": {"planner_policy": "agent_selected_buffering"},
                        "overlap_schedule": {"planner_policy": "agent_selected_overlap"},
                    },
                    "acceptance_criteria": {"must_pass_correctness": True},
                },
            },
        ):
            decision = plan_next_round(
                task_name="local_sum_shard_pack",
                task_family="communication",
                round_id=4,
                model="llm",
                language="triton",
                critic_feedback={
                    "next_action": "optimize",
                    "next_action_reason": "use llm planner but keep tile-fusion planning grounded",
                },
                selection_summary={
                    "seed_candidate_ids": ["local_sum_shard_pack-c000"],
                    "best_correct_candidate_id": "local_sum_shard_pack-c000",
                },
                population_summary={
                    "task_name": "local_sum_shard_pack",
                    "task_family": "communication",
                    "language": "triton",
                    "has_correct_candidate": True,
                    "best_correct_candidate_id": "local_sum_shard_pack-c000",
                    "correct_checkpoints": [{"candidate_id": "local_sum_shard_pack-c000", "latency": 0.0478}],
                    "tile_fusion_state": {
                        "focus_candidate_id": "local_sum_shard_pack-c000",
                        "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                        "focus_candidate": {
                            "candidate_id": "local_sum_shard_pack-c000",
                            "tile_graph": {"nodes": [{"tile_id": "ag_tile_0"}]},
                            "tile_community": {"communities": [{"community_id": "overlap_cluster"}]},
                        },
                    },
                },
            )

        fusion_plan = decision["optimization_plan"]["fusion_plan"]
        self.assertEqual(fusion_plan["plan_author"], "agent")
        self.assertTrue(fusion_plan["validated_by_harness"])
        self.assertEqual(fusion_plan["validation_source"], "llm_output_contract")
        self.assertEqual(fusion_plan["tile_plan"]["planner_policy"], "agent_selected_tile_cut")
        self.assertEqual(fusion_plan["target_tile_ids"], ["ag_tile_0"])

    def test_plan_next_round_llm_route_rejects_missing_agent_fusion_plan_for_comm_optimize(self):
        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            return_value={
                "next_action": "optimize",
                "strategy": "triton_comm_local_reduce_pack",
                "seed_candidate_ids": ["local_sum_shard_pack-c000"],
                "rollback_candidate_id": None,
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "notes": ["planner=llm"],
                "optimization_plan": {
                    "objective": "performance",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_candidate_id": "local_sum_shard_pack-c000",
                    "rollback_candidate_id": "local_sum_shard_pack-c000",
                    "mutation_intent": "improve overlap",
                    "risk_level": "medium",
                    "acceptance_criteria": {"must_pass_correctness": True},
                },
            },
        ):
            decision = plan_next_round(
                task_name="local_sum_shard_pack",
                task_family="communication",
                round_id=4,
                model="llm",
                language="triton",
                critic_feedback={
                    "next_action": "optimize",
                    "next_action_reason": "llm planner must provide explicit fusion plan",
                },
                selection_summary={
                    "seed_candidate_ids": ["local_sum_shard_pack-c000"],
                    "best_correct_candidate_id": "local_sum_shard_pack-c000",
                },
                population_summary={
                    "task_name": "local_sum_shard_pack",
                    "task_family": "communication",
                    "language": "triton",
                    "has_correct_candidate": True,
                    "best_correct_candidate_id": "local_sum_shard_pack-c000",
                    "correct_checkpoints": [{"candidate_id": "local_sum_shard_pack-c000", "latency": 0.0478}],
                    "tile_fusion_state": {
                        "focus_candidate_id": "local_sum_shard_pack-c000",
                        "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
                        "focus_candidate": {
                            "candidate_id": "local_sum_shard_pack-c000",
                            "tile_graph": {"nodes": [{"tile_id": "ag_tile_0"}]},
                            "tile_community": {"communities": [{"community_id": "overlap_cluster"}]},
                        },
                    },
                },
            )

        self.assertEqual(decision["agent_role"]["status"], "fallback_after_invalid_output")
        self.assertTrue(decision["optimization_plan"]["fusion_plan"]["planner_generated"])

    def test_plan_next_round_uses_local_reduce_pack_operator_for_local_sum_triton_optimize(self):
        decision = plan_next_round(
            task_name="local_sum_shard_pack",
            task_family="communication",
            round_id=2,
            language="triton",
            critic_feedback={
                "next_action": "optimize",
                "next_action_reason": "correct checkpoint is ready for local reduce pack tuning",
            },
            selection_summary={
                "seed_candidate_ids": ["local_sum_shard_pack-c001"],
                "best_correct_candidate_id": "local_sum_shard_pack-c001",
            },
            population_summary={
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "has_correct_candidate": True,
                "best_correct_candidate_id": "local_sum_shard_pack-c001",
                "correct_checkpoints": [{"candidate_id": "local_sum_shard_pack-c001", "latency": 0.060}],
            },
        )

        self.assertEqual(decision["next_action"], "optimize")
        self.assertEqual(decision["strategy"], "triton_comm_local_reduce_pack")
        self.assertTrue(decision["use_episode_agent"])
        self.assertIsNone(decision["variation_operator_id"])
        self.assertEqual(decision["operator_params"], {})
        self.assertIsNone(decision["operator_application"])
        self.assertNotIn("operator_application", decision["optimization_plan"])

    def test_plan_next_round_rolls_back_to_best_correct_candidate_during_optimization(self):
        decision = plan_next_round(
            task_name="transpose_last_two_dims",
            task_family="communication",
            round_id=2,
            language="triton",
            critic_feedback={
                "next_action": "repair",
                "error_type": "correctness_error",
                "recommended_strategy": "repair_correctness_native_cuda",
                "target_candidate_ids": ["transpose_last_two_dims-c002"],
                "next_action_reason": "optimization offspring broke correctness",
            },
            selection_summary={
                "best_candidate_id": "transpose_last_two_dims-c002",
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
                "seed_candidate_ids": ["transpose_last_two_dims-c002", "transpose_last_two_dims-c000"],
            },
            population_summary={
                "has_correct_candidate": True,
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
                "correct_candidate_ids": ["transpose_last_two_dims-c000"],
            },
        )

        self.assertEqual(decision["next_action"], "rewrite")
        self.assertEqual(decision["seed_candidate_ids"], ["transpose_last_two_dims-c000"])
        self.assertEqual(decision["rollback_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(decision["optimization_plan"]["baseline_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(decision["optimization_plan"]["rollback_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(decision["optimization_plan"]["failure_policy"], "rollback_to_baseline_on_correctness_failure")
        self.assertIsNone(decision["repair_policy"])
        self.assertTrue(decision["retrieve_experience"])
        self.assertTrue(decision["retrieve_knowledge"])
        self.assertEqual(decision["operator_application"]["operator_id"], "rollback_and_mutate")

    def test_plan_next_round_routes_triton_repair_to_triton_strategy(self):
        decision = plan_next_round(
            task_name="transpose_last_two_dims",
            task_family="communication",
            round_id=1,
            language="triton",
            critic_feedback={
                "next_action": "repair",
                "recommended_strategy": None,
                "target_candidate_ids": ["transpose_last_two_dims-c000"],
                "next_action_reason": "compile error is repairable",
                "error_type": "compile_error",
            },
            selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c000"]},
        )

        self.assertEqual(decision["next_action"], "repair")
        self.assertEqual(decision["strategy"], "repair_compile_triton_comm")
        self.assertEqual(decision["seed_candidate_ids"], ["transpose_last_two_dims-c000"])
        self.assertEqual(decision["repair_policy"]["mode"], "local_patch")
        self.assertEqual(decision["repair_policy"]["operator"], "repair_compile_triton_comm")
        self.assertFalse(decision["stop"])

    def test_plan_next_round_stops_when_critic_requests_stop(self):
        decision = plan_next_round(
            task_name="relu",
            task_family="activation",
            round_id=3,
            language="cuda",
            critic_feedback={
                "next_action": "stop",
                "recommended_strategy": None,
                "target_candidate_ids": [],
                "next_action_reason": "record pipeline failed",
            },
            selection_summary={"seed_candidate_ids": ["relu-c001"]},
        )

        self.assertTrue(decision["stop"])
        self.assertEqual(decision["next_action"], "stop")
        self.assertEqual(decision["seed_candidate_ids"], ["relu-c001"])

    def test_plan_next_round_uses_llm_planner_route_when_model_is_llm(self):
        trajectory = {"schema_version": "agent_trajectory_v1", "loop_stage": "planner"}
        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            return_value={
                "next_action": "rewrite",
                "strategy": "inline_cuda_softmax_kernel",
                "seed_candidate_ids": ["relu-c001"],
                "rollback_candidate_id": None,
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "notes": ["planner=llm"],
            },
        ) as mock_llm_planner:
            decision = plan_next_round(
                task_name="relu",
                task_family="activation",
                round_id=1,
                model="llm",
                language="cuda",
                critic_feedback={
                    "next_action": "rewrite",
                    "recommended_strategy": None,
                    "target_candidate_ids": ["relu-c000"],
                    "next_action_reason": "try a fresh candidate",
                },
                selection_summary={"seed_candidate_ids": ["relu-c000"]},
                agent_trajectory=trajectory,
            )

        self.assertEqual(decision["next_action"], "rewrite")
        self.assertEqual(decision["strategy"], "inline_cuda_softmax_kernel")
        self.assertEqual(decision["seed_candidate_ids"], ["relu-c001"])
        self.assertTrue(decision["retrieve_experience"])
        self.assertTrue(decision["retrieve_knowledge"])
        self.assertTrue(decision["use_episode_agent"])
        self.assertIsNone(decision["variation_operator_id"])
        self.assertIsNone(decision["operator_application"])
        self.assertIn("planner=llm", decision["notes"])
        mock_llm_planner.assert_called_once()
        self.assertIsNone(mock_llm_planner.call_args.kwargs["heuristic_decision"])
        self.assertEqual(mock_llm_planner.call_args.kwargs["agent_trajectory"], trajectory)

    def test_plan_next_round_falls_back_when_llm_planner_fails(self):
        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            side_effect=RuntimeError("llm planner unavailable"),
        ):
            decision = plan_next_round(
                task_name="relu",
                task_family="activation",
                round_id=1,
                model="llm",
                language="cuda",
                critic_feedback={
                    "next_action": "repair",
                    "recommended_strategy": "repair_compile_native_cuda",
                    "should_query_experience": True,
                    "should_query_knowledge": False,
                    "target_candidate_ids": ["relu-c000"],
                    "next_action_reason": "compile error is repairable",
                },
                selection_summary={"seed_candidate_ids": ["relu-c000"]},
            )

        self.assertEqual(decision["next_action"], "repair")
        self.assertEqual(decision["strategy"], "repair_compile_native_cuda")
        self.assertEqual(decision["repair_policy"]["operator"], "repair_compile_native_cuda")

    def test_plan_next_round_uses_llm_requested_rollback_action(self):
        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            return_value={
                "next_action": "rollback_to_last_correct",
                "strategy": "",
                "seed_candidate_ids": [],
                "rollback_candidate_id": "transpose_last_two_dims-c000",
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "notes": ["rollback to checkpoint"],
            },
        ):
            decision = plan_next_round(
                task_name="transpose_last_two_dims",
                task_family="communication",
                round_id=2,
                model="llm",
                language="triton",
                critic_feedback={
                    "next_action": "repair",
                    "error_type": "correctness_error",
                    "target_candidate_ids": ["transpose_last_two_dims-c002"],
                    "next_action_reason": "optimization offspring broke correctness",
                },
                selection_summary={
                    "best_candidate_id": "transpose_last_two_dims-c002",
                    "best_correct_candidate_id": "transpose_last_two_dims-c000",
                    "seed_candidate_ids": ["transpose_last_two_dims-c002", "transpose_last_two_dims-c000"],
                },
                population_summary={
                    "has_correct_candidate": True,
                    "best_correct_candidate_id": "transpose_last_two_dims-c000",
                },
            )

        self.assertEqual(decision["next_action"], "rewrite")
        self.assertEqual(decision["seed_candidate_ids"], ["transpose_last_two_dims-c000"])
        self.assertEqual(decision["rollback_candidate_id"], "transpose_last_two_dims-c000")
        self.assertTrue(decision["retrieve_experience"])
        self.assertTrue(decision["retrieve_knowledge"])
        self.assertTrue(decision["use_episode_agent"])
        self.assertIsNone(decision["variation_operator_id"])
        self.assertIsNone(decision["operator_application"])

    def test_plan_next_round_uses_llm_repair_policy_when_llm_planner_requests_repair(self):
        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            return_value={
                "next_action": "repair",
                "strategy": "repair_correctness_triton_comm",
                "seed_candidate_ids": ["transpose_last_two_dims-c002"],
                "rollback_candidate_id": None,
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "notes": ["planner=llm"],
            },
        ), patch("kernel_agent.planner.select_repair_policy") as mock_select_repair_policy:
            decision = plan_next_round(
                task_name="transpose_last_two_dims",
                task_family="communication",
                round_id=2,
                model="llm",
                language="triton",
                critic_feedback={
                    "next_action": "repair",
                    "error_type": "correctness_error",
                    "target_candidate_ids": ["transpose_last_two_dims-c002"],
                    "next_action_reason": "repair this optimization candidate",
                },
                selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c002"]},
                population_summary={"has_correct_candidate": False},
            )

        self.assertEqual(decision["next_action"], "repair")
        self.assertEqual(decision["strategy"], "repair_correctness_triton_comm")
        self.assertIsNone(decision["repair_policy"])
        self.assertTrue(decision["retrieve_experience"])
        self.assertTrue(decision["retrieve_knowledge"])
        mock_select_repair_policy.assert_not_called()

    def test_llm_planner_repair_is_coerced_to_optimize_for_slower_correct_offspring(self):
        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            return_value={
                "next_action": "repair",
                "strategy": "repair_metric_attribution",
                "seed_candidate_ids": ["local_sum_shard_pack-c017"],
                "rollback_candidate_id": None,
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "notes": ["repair metric attribution"],
            },
        ):
            decision = plan_next_round(
                task_name="local_sum_shard_pack",
                task_family="communication",
                round_id=18,
                model="llm",
                language="triton",
                critic_feedback={
                    "next_action": "optimize",
                    "target_candidate_ids": ["local_sum_shard_pack-c017"],
                    "next_action_reason": "correct offspring was slower than safe baseline",
                },
                selection_summary={
                    "best_candidate_id": "local_sum_shard_pack-c017",
                    "best_correct_candidate_id": "local_sum_shard_pack-c015",
                    "seed_candidate_ids": ["local_sum_shard_pack-c017", "local_sum_shard_pack-c015"],
                },
                population_summary={
                    "task_name": "local_sum_shard_pack",
                    "task_family": "communication",
                    "has_correct_candidate": True,
                    "best_correct_candidate_id": "local_sum_shard_pack-c015",
                    "correct_checkpoints": [
                        {"candidate_id": "local_sum_shard_pack-c015", "latency": 0.0478, "speedup": 0.649}
                    ],
                },
                evidence_packet={
                    "agent_trace": {
                        "optimization_feedback": {
                            "candidate_id": "local_sum_shard_pack-c017",
                            "baseline_candidate_id": "local_sum_shard_pack-c015",
                            "rollback_candidate_id": "local_sum_shard_pack-c015",
                            "correctness_passed": True,
                            "accepted": False,
                            "improved": False,
                            "rejection_reason": "performance_not_improved",
                            "primary_metric": "latency",
                            "candidate_metric": 0.05,
                            "baseline_metric": 0.0478,
                        }
                    }
                },
            )

        self.assertEqual(decision["next_action"], "optimize")
        self.assertEqual(decision["seed_candidate_ids"], ["local_sum_shard_pack-c015"])
        self.assertEqual(decision["strategy"], "triton_comm_local_reduce_pack")
        self.assertTrue(decision["use_episode_agent"])
        self.assertIsNone(decision["variation_operator_id"])
        self.assertEqual(decision["optimization_plan"]["baseline_candidate_id"], "local_sum_shard_pack-c015")
        self.assertEqual(decision["optimization_plan"]["baseline_metrics"]["latency"], 0.0478)
        self.assertFalse(decision["stop"])
        self.assertIn("semantic_guard=performance_not_improved_requires_optimize", decision["notes"])

    def test_plan_initial_round_builds_generate_decision(self):
        decision = plan_initial_round(
            task_name="relu",
            task_family="activation",
            language="cuda",
            task_context={"task_name": "relu", "task_family": "activation"},
        )

        self.assertEqual(decision["next_action"], "generate")
        self.assertEqual(decision["strategy"], "inline_cuda_elementwise_kernel")
        self.assertFalse(decision["stop"])
        self.assertEqual(decision["seed_candidate_ids"], [])
        self.assertEqual(decision["variation_operator_id"], "generate_initial_candidate")
        self.assertEqual(decision["operator_application"]["operator_id"], "generate_initial_candidate")


if __name__ == "__main__":
    unittest.main()
