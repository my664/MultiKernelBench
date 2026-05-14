import unittest

from kernel_agent.optimization_protocol import (
    build_optimization_feedback,
    build_optimization_plan,
    normalize_optimization_plan,
)


class KernelAgentOptimizationProtocolTests(unittest.TestCase):
    def test_build_optimization_plan_anchors_to_best_correct_candidate(self):
        plan = build_optimization_plan(
            next_action="optimize",
            task_name="transpose_last_two_dims",
            language="triton",
            strategy="triton_comm_layout_transform",
            seed_candidate_ids=["transpose_last_two_dims-c000"],
            population_summary={
                "task_family": "communication",
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
                "correct_checkpoints": [
                    {
                        "candidate_id": "transpose_last_two_dims-c000",
                        "latency": 3.0,
                        "speedup": 1.2,
                        "effective_bandwidth_gbps": 80.0,
                    }
                ],
            },
        )

        self.assertEqual(plan["schema_version"], "optimization_plan_v1")
        self.assertEqual(plan["baseline_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(plan["rollback_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(plan["objective"], "performance")
        self.assertEqual(plan["primary_metric"], "latency")
        self.assertEqual(plan["direction"], "minimize")
        self.assertEqual(plan["baseline_metrics"], {"latency": 3.0, "speedup": 1.2, "effective_bandwidth_gbps": 80.0})
        self.assertTrue(plan["acceptance_criteria"]["must_pass_correctness"])
        self.assertTrue(plan["acceptance_criteria"]["must_improve_primary_metric"])
        self.assertNotIn("variation_operator_id", plan)
        self.assertNotIn("operator_application", plan)

    def test_build_optimization_plan_inherits_fusion_plan_from_tile_fusion_state(self):
        plan = build_optimization_plan(
            next_action="optimize",
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="triton_comm_local_reduce_pack",
            seed_candidate_ids=["local_sum_shard_pack-c001"],
            population_summary={
                "task_family": "communication",
                "best_correct_candidate_id": "local_sum_shard_pack-c000",
                "correct_checkpoints": [
                    {
                        "candidate_id": "local_sum_shard_pack-c000",
                        "latency": 1.0,
                        "speedup": 1.0,
                    }
                ],
                "tile_fusion_state": {
                    "focus_candidate": {
                        "candidate_id": "local_sum_shard_pack-c001",
                        "tile_graph": {"nodes": [{"tile_id": "ag_tile_0"}]},
                        "tile_community": {"communities": [{"community_id": "overlap_cluster"}]},
                        "fusion_plan": {
                            "tile_plan": {"cta_tile": [128, 128]},
                            "buffer_plan": {"staging": "shared"},
                            "overlap_schedule": {"policy": "ag_preload_then_gemm_pipeline"},
                        },
                    }
                },
            },
        )

        self.assertEqual(plan["fusion_plan"]["tile_plan"]["cta_tile"], [128, 128])
        self.assertEqual(plan["fusion_plan"]["baseline_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(plan["fusion_plan"]["tile_graph_source_candidate_id"], "local_sum_shard_pack-c001")

    def test_build_optimization_feedback_rejects_incorrect_offspring(self):
        feedback = build_optimization_feedback(
            candidate_id="transpose_last_two_dims-c002",
            status="correctness_failed",
            evaluation_snapshot={
                "payload": {
                    "status": "correctness_failed",
                    "correctness": {"passed": False},
                    "benchmark": {"latency": 2.5, "speedup": 1.4},
                }
            },
            optimization_plan={
                "baseline_candidate_id": "transpose_last_two_dims-c000",
                "rollback_candidate_id": "transpose_last_two_dims-c000",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {"latency": 3.0, "speedup": 1.2},
            },
        )

        self.assertEqual(feedback["schema_version"], "optimization_feedback_v1")
        self.assertFalse(feedback["correctness_passed"])
        self.assertFalse(feedback["accepted"])
        self.assertEqual(feedback["rejection_reason"], "correctness_failed")
        self.assertEqual(feedback["rollback_candidate_id"], "transpose_last_two_dims-c000")

    def test_normalize_optimization_plan_preserves_harness_baseline_metrics_when_llm_omits_them(self):
        plan = normalize_optimization_plan(
            {
                "baseline_candidate_id": "transpose_last_two_dims-c000",
                "baseline_metrics": {},
                "primary_metric": "latency",
                "direction": "minimize",
            },
            next_action="optimize",
            task_name="transpose_last_two_dims",
            task_family="communication",
            language="triton",
            strategy="triton_comm_layout_transform",
            seed_candidate_ids=["transpose_last_two_dims-c000"],
            population_summary={
                "task_family": "communication",
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
                "correct_checkpoints": [
                    {
                        "candidate_id": "transpose_last_two_dims-c000",
                        "latency": 3.0,
                        "speedup": 1.2,
                        "effective_bandwidth_gbps": 80.0,
                    }
                ],
            },
        )

        self.assertEqual(
            plan["baseline_metrics"],
            {"latency": 3.0, "speedup": 1.2, "effective_bandwidth_gbps": 80.0},
        )

    def test_build_optimization_feedback_accepts_faster_correct_candidate(self):
        feedback = build_optimization_feedback(
            candidate_id="transpose_last_two_dims-c003",
            status="success",
            candidate_snapshot={
                "payload": {
                    "strategy": "triton_comm_layout_transform",
                    "reasoning_content": "increased block size and coalesced tile loads",
                }
            },
            evaluation_snapshot={
                "payload": {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {
                        "latency": 2.4,
                        "baseline_latency": 3.0,
                        "speedup": 1.5,
                        "details": {
                            "effective_bandwidth_gbps": 120.0,
                            "p50_latency": 2.3,
                            "p90_latency": 2.7,
                            "std_latency": 0.08,
                        },
                    },
                }
            },
            optimization_plan={
                "baseline_candidate_id": "transpose_last_two_dims-c000",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {"latency": 3.0, "speedup": 1.2, "effective_bandwidth_gbps": 80.0},
                "mutation_intent": "coalesce tile load",
                "optimization_knobs": {"block_size": 256},
                "primitive_ids": ["layout_transform"],
            },
        )

        self.assertTrue(feedback["accepted"])
        self.assertTrue(feedback["improved"])
        self.assertEqual(feedback["candidate_metric"], 2.4)
        self.assertEqual(feedback["baseline_metric"], 3.0)
        profile = feedback["performance_profile"]
        self.assertEqual(profile["schema_version"], "performance_profile_v1")
        self.assertEqual(profile["candidate_id"], "transpose_last_two_dims-c003")
        self.assertEqual(profile["baseline_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(profile["status"], "success")
        self.assertTrue(profile["correctness_passed"])
        self.assertEqual(profile["metrics"]["latency"], 2.4)
        self.assertEqual(profile["metrics"]["baseline_latency"], 3.0)
        self.assertEqual(profile["metrics"]["latency_delta_vs_baseline"], -0.6)
        self.assertEqual(profile["metrics"]["speedup"], 1.5)
        self.assertEqual(profile["metrics"]["baseline_speedup"], 1.2)
        self.assertAlmostEqual(profile["metrics"]["speedup_delta"], 0.3)
        self.assertEqual(profile["metrics"]["effective_bandwidth_gbps"], 120.0)
        self.assertEqual(profile["metrics"]["baseline_effective_bandwidth_gbps"], 80.0)
        self.assertEqual(profile["metrics"]["p90_latency"], 2.7)
        self.assertEqual(profile["comparison"]["rejection_reason"], None)
        self.assertEqual(profile["optimization_change_summary"]["mutation_intent"], "coalesce tile load")
        self.assertEqual(profile["optimization_change_summary"]["generator_summary"], "increased block size and coalesced tile loads")
        self.assertEqual(profile["optimization_change_summary"]["optimization_knobs"], {"block_size": 256})
        self.assertEqual(profile["optimization_change_summary"]["primitive_ids"], ["layout_transform"])
        policy = feedback["optimization_policy"]
        self.assertEqual(policy["schema_version"], "optimization_policy_v1")
        self.assertEqual(policy["target_metric"], "latency")
        self.assertEqual(policy["safe_baseline_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(policy["required_correct_checkpoint_id"], "transpose_last_two_dims-c000")
        self.assertEqual(policy["candidate_action"], "promote_candidate")
        self.assertEqual(policy["population_action"], "promote_candidate_archive_baseline_if_ranked_lower")
        self.assertEqual(policy["if_correct_but_slower"], "discard_candidate_keep_baseline")
        self.assertEqual(policy["if_faster"], "promote_candidate")

    def test_build_optimization_feedback_distinguishes_relative_and_reference_baseline_improvement(self):
        feedback = build_optimization_feedback(
            candidate_id="local_sum_shard_pack-c002",
            status="success",
            evaluation_snapshot={
                "payload": {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {
                        "latency": 0.050,
                        "baseline_latency": 0.032,
                        "speedup": 0.64,
                    },
                }
            },
            optimization_plan={
                "baseline_candidate_id": "local_sum_shard_pack-c001",
                "rollback_candidate_id": "local_sum_shard_pack-c001",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {"latency": 0.060},
            },
        )

        self.assertTrue(feedback["correctness_passed"])
        self.assertTrue(feedback["relative_improved"])
        self.assertFalse(feedback["baseline_improved"])
        self.assertEqual(feedback["improvement_status"], "relative_improved")
        self.assertAlmostEqual(feedback["relative_to_parent_speedup"], 1.2)
        profile = feedback["performance_profile"]
        self.assertEqual(profile["comparison"]["improvement_status"], "relative_improved")
        self.assertTrue(profile["comparison"]["relative_improved"])
        self.assertFalse(profile["comparison"]["baseline_improved"])
        self.assertAlmostEqual(profile["metrics"]["relative_to_parent_speedup"], 1.2)
        self.assertEqual(profile["metrics"]["relative_to_reference_baseline_speedup"], 0.64)

    def test_build_optimization_feedback_holds_correct_candidate_when_comparison_metric_is_missing(self):
        feedback = build_optimization_feedback(
            candidate_id="local_sum_shard_pack-c002",
            status="success",
            evaluation_snapshot={
                "payload": {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {
                        "latency": 0.0481,
                        "baseline_latency": 0.031,
                        "speedup": 0.644,
                    },
                }
            },
            optimization_plan={
                "baseline_candidate_id": "local_sum_shard_pack-c001",
                "rollback_candidate_id": "local_sum_shard_pack-c001",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {},
            },
        )

        self.assertTrue(feedback["correctness_passed"])
        self.assertIsNone(feedback["baseline_metric"])
        self.assertIsNone(feedback["relative_improved"])
        self.assertEqual(feedback["improvement_status"], "measurement_missing")
        self.assertFalse(feedback["accepted"])
        self.assertEqual(feedback["rejection_reason"], "missing_comparison_metric")
        profile = feedback["performance_profile"]
        self.assertEqual(profile["comparison"]["improvement_status"], "measurement_missing")
        self.assertEqual(profile["comparison"]["rejection_reason"], "missing_comparison_metric")
        policy = feedback["optimization_policy"]
        self.assertEqual(policy["candidate_action"], "hold_candidate_for_rebenchmark")
        self.assertEqual(policy["population_action"], "hold_candidate_keep_baseline")
        self.assertEqual(policy["reason"], "missing_comparison_metric")

    def test_build_optimization_feedback_accepts_latency_mean_ms_alias_from_planner(self):
        feedback = build_optimization_feedback(
            candidate_id="local_sum_shard_pack-c001",
            status="success",
            evaluation_snapshot={
                "payload": {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {
                        "latency": 0.051,
                        "baseline_latency": 0.031,
                        "speedup": 0.608,
                    },
                }
            },
            optimization_plan={
                "baseline_candidate_id": "local_sum_shard_pack-c000",
                "rollback_candidate_id": "local_sum_shard_pack-c000",
                "primary_metric": "latency_mean_ms",
                "direction": "minimize",
                "baseline_metrics": {"latency": 0.0422, "baseline_latency": 0.031, "speedup": 0.735},
            },
        )

        self.assertEqual(feedback["primary_metric"], "latency_mean_ms")
        self.assertEqual(feedback["candidate_metric"], 0.051)
        self.assertEqual(feedback["baseline_metric"], 0.0422)
        self.assertFalse(feedback["relative_improved"])
        self.assertEqual(feedback["rejection_reason"], "performance_not_improved")
        self.assertEqual(feedback["improvement_status"], "correct_only")
        self.assertAlmostEqual(feedback["relative_to_parent_speedup"], 0.827451)

    def test_build_optimization_feedback_profiles_failure_reason(self):
        feedback = build_optimization_feedback(
            candidate_id="transpose_last_two_dims-c004",
            status="compile_failed",
            evaluation_snapshot={
                "payload": {
                    "status": "compile_failed",
                    "correctness": {"passed": False},
                    "failure_summary": {"error_type": "compile_error", "error_message": "bad pointer"},
                    "benchmark": {},
                }
            },
            optimization_plan={
                "baseline_candidate_id": "transpose_last_two_dims-c000",
                "rollback_candidate_id": "transpose_last_two_dims-c000",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {"latency": 3.0, "speedup": 1.2},
            },
        )

        self.assertEqual(feedback["rejection_reason"], "correctness_failed")
        self.assertEqual(feedback["performance_profile"]["failure_summary"]["error_type"], "compile_error")
        self.assertEqual(feedback["performance_profile"]["comparison"]["rollback_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(feedback["optimization_policy"]["candidate_action"], "discard_candidate")
        self.assertEqual(feedback["optimization_policy"]["population_action"], "discard_candidate_keep_baseline")
        self.assertEqual(feedback["optimization_policy"]["reason"], "correctness_failed")

    def test_build_optimization_feedback_surfaces_operator_application(self):
        feedback = build_optimization_feedback(
            candidate_id="transpose_last_two_dims-c003",
            status="success",
            evaluation_snapshot={
                "payload": {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {"latency": 2.4, "baseline_latency": 3.0},
                }
            },
            optimization_plan={
                "baseline_candidate_id": "transpose_last_two_dims-c000",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {"latency": 3.0},
                "variation_operator_id": "triton_block_shape_mutation",
                "operator_params": {"block_m": 32, "block_n": 64},
                "operator_application": {
                    "schema_version": "variation_operator_application_v1",
                    "operator_id": "triton_block_shape_mutation",
                    "operator_type": "optimize",
                },
            },
        )

        self.assertEqual(feedback["performance_profile"]["optimization_change_summary"]["variation_operator_id"], "triton_block_shape_mutation")
        self.assertEqual(
            feedback["performance_profile"]["optimization_change_summary"]["operator_params"],
            {"block_m": 32, "block_n": 64},
        )

    def test_build_optimization_feedback_builds_agent_facing_performance_profile_from_paired_rebenchmark(self):
        feedback = build_optimization_feedback(
            candidate_id="local_sum_shard_pack-c010",
            status="success",
            evaluation_snapshot={
                "payload": {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {
                        "latency": 0.048,
                        "baseline_latency": 0.031,
                        "speedup": 0.646,
                        "effective_bandwidth_gbps": 18.0,
                    },
                }
            },
            optimization_plan={
                "baseline_candidate_id": "local_sum_shard_pack-c000",
                "rollback_candidate_id": "local_sum_shard_pack-c000",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {
                    "latency": 0.060,
                    "speedup": 0.520,
                    "effective_bandwidth_gbps": 14.0,
                },
                "latest_rebenchmark": {
                    "candidate_id": "local_sum_shard_pack-c010",
                    "summary": {
                        "latency_mean": 0.0456,
                        "speedup_mean": 0.6955,
                        "effective_bandwidth_gbps_mean": 19.2,
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                    },
                    "paired_comparison": {
                        "parent_candidate_id": "local_sum_shard_pack-c000",
                        "candidate_id": "local_sum_shard_pack-c010",
                        "relative_speedup_mean": 1.530702,
                        "pairwise_win_rate": 0.6,
                        "stable_relative_measurement_ready": False,
                        "stable_relative_improved": False,
                        "relative_improvement_reasons": [
                            "parent_measurement_not_stable",
                            "pairwise_relative_speedup_lower_bound_below_threshold",
                        ],
                    },
                },
            },
        )

        profile = feedback["performance_profile"]
        self.assertEqual(profile["schema_version"], "performance_profile_v1")
        self.assertEqual(profile["candidate_metrics"]["candidate_id"], "local_sum_shard_pack-c010")
        self.assertEqual(profile["candidate_metrics"]["latency"], 0.0456)
        self.assertEqual(profile["candidate_metrics"]["speedup"], 0.6955)
        self.assertEqual(profile["candidate_metrics"]["effective_bandwidth_gbps"], 19.2)
        self.assertEqual(profile["safe_baseline_metrics"]["candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(profile["safe_baseline_metrics"]["latency"], 0.060)
        self.assertEqual(profile["relative_to_safe_baseline"]["speedup"], 1.530702)
        self.assertEqual(profile["paired_comparison"]["pairwise_win_rate"], 0.6)
        self.assertFalse(profile["promotion_readiness"]["ready"])
        self.assertIn("paired_measurement_unstable", profile["promotion_readiness"]["blockers"])
        self.assertIn("paired_relative_not_improved", profile["promotion_readiness"]["blockers"])
        self.assertIn("reference_baseline_claim_not_ready", profile["promotion_readiness"]["blockers"])
        self.assertEqual(
            profile["agent_summary"]["recommended_next"],
            "continue_from_safe_baseline_or_switch_operator",
        )

    def test_build_optimization_feedback_flags_tiny_noisy_workload_for_agent(self):
        feedback = build_optimization_feedback(
            candidate_id="local_sum_shard_pack-c023",
            status="success",
            evaluation_snapshot={
                "payload": {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {
                        "latency": 0.0445,
                        "speedup": 0.711333,
                    },
                }
            },
            optimization_plan={
                "baseline_candidate_id": "local_sum_shard_pack-c000",
                "rollback_candidate_id": "local_sum_shard_pack-c000",
                "primary_metric": "latency",
                "direction": "minimize",
                "baseline_metrics": {"latency": 0.0549, "speedup": 0.58},
                "workload_profile": {
                    "input_shape": [4, 8, 16],
                    "output_shape": [8, 4],
                    "total_input_elements": 512,
                    "total_output_elements": 32,
                },
                "latest_rebenchmark": {
                    "candidate_id": "local_sum_shard_pack-c023",
                    "summary": {
                        "latency_mean": 0.0445,
                        "speedup_mean": 0.711333,
                        "stable_measurement_ready": False,
                        "performance_claim_ready": False,
                    },
                    "paired_comparison": {
                        "parent_candidate_id": "local_sum_shard_pack-c000",
                        "candidate_id": "local_sum_shard_pack-c023",
                        "relative_speedup_mean": 1.234449,
                        "pairwise_win_rate": 0.666667,
                        "stable_relative_measurement_ready": False,
                        "stable_relative_improved": False,
                        "relative_improvement_reasons": [
                            "parent_measurement_not_stable",
                            "candidate_measurement_not_stable",
                            "pairwise_win_rate_below_threshold",
                        ],
                    },
                },
            },
        )

        profile = feedback["performance_profile"]
        workload_signal = profile["workload_signal"]
        self.assertEqual(workload_signal["schema_version"], "workload_signal_profile_v1")
        self.assertEqual(workload_signal["workload_scale"], "tiny")
        self.assertTrue(workload_signal["measurement_noise_dominated"])
        self.assertTrue(workload_signal["launch_overhead_sensitive"])
        self.assertIn("parent_measurement_not_stable", workload_signal["evidence"])
        self.assertEqual(
            profile["agent_summary"]["benchmark_guidance"],
            "use_scaled_workload_or_hardened_pair_rebenchmark_before_promotion",
        )
        self.assertIn("workload_too_tiny_for_stable_promotion", profile["promotion_readiness"]["blockers"])


if __name__ == "__main__":
    unittest.main()
