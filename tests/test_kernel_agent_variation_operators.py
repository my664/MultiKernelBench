import unittest

from kernel_agent.variation_operators import (
    get_variation_operator,
    list_variation_operator_specs,
    normalize_operator_application,
    select_default_variation_operator_id,
    suggest_local_reduce_pack_operator_application,
)


class KernelAgentVariationOperatorTests(unittest.TestCase):
    def test_operator_registry_exposes_json_safe_first_class_specs(self):
        specs = list_variation_operator_specs()
        operator_ids = {spec["operator_id"] for spec in specs}

        self.assertIn("triton_block_shape_mutation", operator_ids)
        self.assertIn("triton_local_reduce_pack_single_program", operator_ids)
        self.assertIn("triton_local_reduce_pack_one_program_per_shard", operator_ids)
        self.assertIn("triton_local_reduce_pack_tiny_static_shape", operator_ids)
        self.assertIn("triton_transpose_layout_aware_mapping", operator_ids)
        self.assertIn("vectorized_load_store", operator_ids)
        self.assertIn("repair_compile_native_cuda", operator_ids)
        self.assertTrue(all(spec["schema_version"] == "variation_operator_v1" for spec in specs))
        self.assertTrue(all("operator_type" in spec for spec in specs))
        self.assertTrue(all("allowed_actions" in spec for spec in specs))

        specs[0]["operator_id"] = "mutated"
        self.assertNotEqual(list_variation_operator_specs()[0]["operator_id"], "mutated")

    def test_default_operator_selection_tracks_action_language_and_task_family(self):
        self.assertEqual(
            select_default_variation_operator_id(
                next_action="optimize",
                task_family="communication",
                language="triton",
                strategy="local_sum_shard_pack triton_comm_local_reduce_pack",
            ),
            "triton_local_reduce_pack_single_program",
        )
        self.assertEqual(
            select_default_variation_operator_id(
                next_action="optimize",
                task_family="communication",
                language="triton",
                strategy="triton_comm_layout_transform",
            ),
            "triton_block_shape_mutation",
        )
        self.assertEqual(
            select_default_variation_operator_id(
                next_action="optimize",
                task_name="transpose_last_two_dims",
                task_family="communication",
                language="triton",
                strategy="triton_comm_layout_transform",
            ),
            "triton_transpose_layout_aware_mapping",
        )
        self.assertEqual(
            select_default_variation_operator_id(
                next_action="optimize",
                task_family="activation",
                language="cuda",
                strategy="inline_cuda_elementwise_kernel",
            ),
            "vectorized_load_store",
        )
        self.assertEqual(
            select_default_variation_operator_id(
                next_action="repair",
                task_family="activation",
                language="cuda",
                strategy="repair_compile_native_cuda",
            ),
            "repair_compile_native_cuda",
        )

    def test_operator_application_normalizes_unknown_params_and_targets(self):
        application = normalize_operator_application(
            {
                "operator_id": "triton_block_shape_mutation",
                "operator_params": {"block_m": 32, "num_warps": 4},
                "target_candidate_ids": ["candidate-a"],
                "parent_candidate_id": "candidate-a",
                "baseline_candidate_id": "candidate-a",
                "expected_effect": "reduce latency",
                "operator_lineage": {"search_reason": "unit_test_lineage"},
            }
        )

        self.assertEqual(application["schema_version"], "variation_operator_application_v1")
        self.assertEqual(application["operator_id"], "triton_block_shape_mutation")
        self.assertEqual(application["operator_type"], "optimize")
        self.assertEqual(application["operator_params"], {"block_m": 32, "num_warps": 4})
        self.assertEqual(application["target_candidate_ids"], ["candidate-a"])
        self.assertEqual(application["parent_candidate_id"], "candidate-a")
        self.assertEqual(application["baseline_candidate_id"], "candidate-a")
        self.assertEqual(application["variation_operator"]["display_name"], get_variation_operator("triton_block_shape_mutation")["display_name"])
        self.assertEqual(application["operator_lineage"]["search_reason"], "unit_test_lineage")

    def test_local_reduce_pack_operator_defaults_are_task_specific(self):
        application = normalize_operator_application(
            None,
            operator_id="triton_local_reduce_pack_single_program",
            next_action="optimize",
            task_family="communication",
            language="triton",
            strategy="triton_comm_local_reduce_pack",
            target_candidate_ids=["local_sum_shard_pack-c001"],
            parent_candidate_id="local_sum_shard_pack-c001",
            baseline_candidate_id="local_sum_shard_pack-c001",
        )

        self.assertEqual(application["operator_id"], "triton_local_reduce_pack_single_program")
        self.assertEqual(application["operator_params"]["block_b"], 4)
        self.assertEqual(application["operator_params"]["block_s"], 8)
        self.assertEqual(application["operator_params"]["block_w"], 16)
        self.assertEqual(application["operator_params"]["num_warps"], 1)
        self.assertEqual(application["operator_params"]["program_mapping"], "single_program_full_tensor")
        self.assertEqual(application["target_candidate_ids"], ["local_sum_shard_pack-c001"])

    def test_local_reduce_pack_search_switches_program_mapping_after_stable_non_improvement(self):
        previous_application = normalize_operator_application(
            None,
            operator_id="triton_local_reduce_pack_single_program",
            next_action="optimize",
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="local_sum_shard_pack local reduce pack",
            target_candidate_ids=["local_sum_shard_pack-c001"],
            parent_candidate_id="local_sum_shard_pack-c001",
            baseline_candidate_id="local_sum_shard_pack-c001",
        )

        application = suggest_local_reduce_pack_operator_application(
            previous_operator_application=previous_application,
            repeated_benchmark_summary={
                "candidate_id": "local_sum_shard_pack-c001",
                "stable_measurement_ready": True,
                "performance_claim_ready": False,
                "performance_claim_reasons": ["speedup_below_threshold"],
                "speedup_mean": 0.661,
            },
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="continue optimizing local_sum_shard_pack",
            target_candidate_ids=["local_sum_shard_pack-c001"],
            parent_candidate_id="local_sum_shard_pack-c001",
            baseline_candidate_id="local_sum_shard_pack-c001",
        )

        self.assertEqual(application["operator_id"], "triton_local_reduce_pack_one_program_per_shard")
        self.assertEqual(application["operator_params"]["program_mapping"], "one_program_per_shard")
        self.assertEqual(application["operator_params"]["num_warps"], 1)
        self.assertEqual(application["operator_params"]["num_stages"], 3)
        self.assertEqual(application["operator_params"]["search_step"], 1)
        self.assertEqual(application["operator_lineage"]["previous_operator_id"], "triton_local_reduce_pack_single_program")
        self.assertEqual(application["operator_lineage"]["previous_speedup_mean"], 0.661)
        self.assertEqual(application["operator_lineage"]["search_reason"], "stable_not_improved_switch_program_mapping")

    def test_local_reduce_pack_search_uses_lesson_avoidance_even_when_measurement_is_unstable(self):
        previous_application = normalize_operator_application(
            None,
            operator_id="triton_local_reduce_pack_single_program",
            next_action="optimize",
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="local_sum_shard_pack local reduce pack",
            target_candidate_ids=["local_sum_shard_pack-c020"],
            parent_candidate_id="local_sum_shard_pack-c020",
            baseline_candidate_id="local_sum_shard_pack-c020",
        )

        application = suggest_local_reduce_pack_operator_application(
            previous_operator_application=previous_application,
            repeated_benchmark_summary={
                "candidate_id": "local_sum_shard_pack-c020",
                "stable_measurement_ready": False,
                "performance_claim_ready": False,
                "stability_reasons": ["latency_spread_ratio"],
                "speedup_mean": 0.518,
            },
            avoid_repeating=[
                "performance_not_improved",
                "triton_local_reduce_pack_single_program",
                "candidate_slower_than_safe_baseline",
            ],
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="continue optimizing local_sum_shard_pack",
            target_candidate_ids=["local_sum_shard_pack-c020"],
            parent_candidate_id="local_sum_shard_pack-c020",
            baseline_candidate_id="local_sum_shard_pack-c020",
        )

        self.assertEqual(application["operator_id"], "triton_local_reduce_pack_one_program_per_shard")
        self.assertEqual(application["operator_params"]["search_step"], 1)
        self.assertEqual(application["operator_lineage"]["search_reason"], "lesson_avoid_repeat_advance_search")

    def test_local_reduce_pack_search_sweeps_triton_params_after_mapping_is_tried(self):
        previous_application = normalize_operator_application(
            None,
            operator_id="triton_local_reduce_pack_one_program_per_shard",
            next_action="optimize",
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="local_sum_shard_pack one_program_per_shard",
            target_candidate_ids=["local_sum_shard_pack-c003"],
            parent_candidate_id="local_sum_shard_pack-c003",
            baseline_candidate_id="local_sum_shard_pack-c003",
            operator_params={
                "block_b": 4,
                "block_w": 16,
                "num_warps": 1,
                "num_stages": 3,
                "program_mapping": "one_program_per_shard",
                "search_step": 1,
            },
        )

        application = suggest_local_reduce_pack_operator_application(
            previous_operator_application=previous_application,
            repeated_benchmark_summary={
                "candidate_id": "local_sum_shard_pack-c003",
                "stable_measurement_ready": True,
                "performance_claim_ready": False,
                "performance_claim_reasons": ["speedup_below_threshold"],
                "speedup_mean": 0.6642,
            },
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="continue optimizing local_sum_shard_pack",
            target_candidate_ids=["local_sum_shard_pack-c003"],
            parent_candidate_id="local_sum_shard_pack-c003",
            baseline_candidate_id="local_sum_shard_pack-c003",
        )

        self.assertEqual(application["operator_id"], "triton_local_reduce_pack_one_program_per_shard")
        self.assertEqual(application["operator_params"]["program_mapping"], "one_program_per_shard")
        self.assertEqual(application["operator_params"]["num_warps"], 2)
        self.assertEqual(application["operator_params"]["num_stages"], 3)
        self.assertEqual(application["operator_params"]["search_step"], 2)
        self.assertEqual(application["operator_lineage"]["previous_operator_id"], "triton_local_reduce_pack_one_program_per_shard")
        self.assertEqual(application["operator_lineage"]["search_reason"], "stable_not_improved_sweep_params")

    def test_local_reduce_pack_search_enters_tiny_static_shape_operator_after_param_sweep(self):
        previous_application = normalize_operator_application(
            None,
            operator_id="triton_local_reduce_pack_single_program",
            next_action="optimize",
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="local_sum_shard_pack static shape tiny workload",
            target_candidate_ids=["local_sum_shard_pack-c010"],
            parent_candidate_id="local_sum_shard_pack-c010",
            baseline_candidate_id="local_sum_shard_pack-c010",
            operator_params={
                "block_b": 4,
                "block_s": 8,
                "block_w": 16,
                "num_warps": 2,
                "num_stages": 3,
                "program_mapping": "single_program_full_tensor",
                "search_step": 5,
            },
        )

        application = suggest_local_reduce_pack_operator_application(
            previous_operator_application=previous_application,
            repeated_benchmark_summary={
                "candidate_id": "local_sum_shard_pack-c010",
                "stable_measurement_ready": True,
                "performance_claim_ready": False,
                "performance_claim_reasons": ["speedup_below_threshold"],
                "speedup_mean": 0.6955,
            },
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="continue optimizing tiny static local_sum_shard_pack",
            target_candidate_ids=["local_sum_shard_pack-c010"],
            parent_candidate_id="local_sum_shard_pack-c010",
            baseline_candidate_id="local_sum_shard_pack-c010",
        )

        self.assertEqual(application["operator_id"], "triton_local_reduce_pack_tiny_static_shape")
        self.assertEqual(application["operator_params"]["program_mapping"], "tiny_static_shape_specialized")
        self.assertTrue(application["operator_params"]["specialize_static_shape"])
        self.assertEqual(application["operator_params"]["search_step"], 6)
        self.assertEqual(application["operator_lineage"]["search_reason"], "stable_not_improved_try_tiny_static_shape")

    def test_local_reduce_pack_search_jumps_to_tiny_static_shape_when_workload_signal_is_tiny(self):
        previous_application = normalize_operator_application(
            None,
            operator_id="triton_local_reduce_pack_one_program_per_shard",
            next_action="optimize",
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="local_sum_shard_pack one_program_per_shard",
            target_candidate_ids=["local_sum_shard_pack-c025"],
            parent_candidate_id="local_sum_shard_pack-c025",
            baseline_candidate_id="local_sum_shard_pack-c025",
            operator_params={
                "block_b": 4,
                "block_w": 16,
                "num_warps": 1,
                "num_stages": 2,
                "program_mapping": "one_program_per_shard",
                "search_step": 3,
            },
        )

        application = suggest_local_reduce_pack_operator_application(
            previous_operator_application=previous_application,
            repeated_benchmark_summary={
                "candidate_id": "local_sum_shard_pack-c025",
                "stable_measurement_ready": True,
                "performance_claim_ready": False,
                "performance_claim_reasons": ["speedup_below_threshold"],
                "speedup_mean": 0.698833,
            },
            workload_signal={
                "workload_scale": "tiny",
                "launch_overhead_sensitive": True,
                "measurement_noise_dominated": True,
            },
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
            strategy="continue optimizing tiny local_sum_shard_pack",
            target_candidate_ids=["local_sum_shard_pack-c025"],
            parent_candidate_id="local_sum_shard_pack-c025",
            baseline_candidate_id="local_sum_shard_pack-c025",
        )

        self.assertEqual(application["operator_id"], "triton_local_reduce_pack_tiny_static_shape")
        self.assertEqual(application["operator_params"]["search_step"], 6)
        self.assertEqual(application["operator_lineage"]["search_reason"], "tiny_workload_jump_to_static_shape")

    def test_transpose_layout_operator_defaults_are_task_specific(self):
        application = normalize_operator_application(
            None,
            operator_id=None,
            next_action="optimize",
            task_name="transpose_last_two_dims",
            task_family="communication",
            language="triton",
            strategy="triton_comm_layout_transform",
            target_candidate_ids=["transpose_last_two_dims-c000"],
            parent_candidate_id="transpose_last_two_dims-c000",
            baseline_candidate_id="transpose_last_two_dims-c000",
        )

        self.assertEqual(application["operator_id"], "triton_transpose_layout_aware_mapping")
        self.assertEqual(application["operator_params"]["program_mapping"], "one_program_per_output_tile")
        self.assertEqual(application["operator_params"]["tile_m"], 16)
        self.assertEqual(application["operator_params"]["tile_n"], 16)
        self.assertEqual(application["operator_params"]["num_warps"], 4)
        self.assertEqual(application["operator_params"]["boundary_check"], "mask_output_tile")
        self.assertIn("coalesced", application["variation_operator"]["expected_effect"])


if __name__ == "__main__":
    unittest.main()
