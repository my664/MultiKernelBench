import unittest

from kernel_agent.primitive_catalog import (
    FUSION_GOAL,
    build_context_resources,
    build_resource_manifest,
    get_fusion_task_profile,
    list_primitives_for_stage,
)


class KernelAgentPrimitiveCatalogTests(unittest.TestCase):
    def test_fusion_goal_names_multi_operator_fusion_as_final_target(self):
        self.assertEqual(FUSION_GOAL["final_target"], "distributed_multi_operator_fusion")
        self.assertEqual(FUSION_GOAL["stage_ladder"][0], "primitive_correctness")
        self.assertEqual(FUSION_GOAL["stage_ladder"][-1], "distributed_fused_operator")

    def test_existing_triton_comm_tasks_map_to_progressive_fusion_stages(self):
        layout_profile = get_fusion_task_profile("transpose_last_two_dims", language="triton")
        fused_pack_profile = get_fusion_task_profile("scaled_interleaved_shard_pack", language="triton")
        reduce_pack_profile = get_fusion_task_profile("local_sum_shard_pack", language="triton")

        self.assertEqual(layout_profile["fusion_stage"], "primitive_correctness")
        self.assertIn("layout_transform", layout_profile["primitive_ids"])
        self.assertEqual(fused_pack_profile["fusion_stage"], "single_fused_operator")
        self.assertIn("elementwise_compute", fused_pack_profile["primitive_ids"])
        self.assertIn("layout_pack", fused_pack_profile["primitive_ids"])
        self.assertEqual(reduce_pack_profile["fusion_stage"], "single_fused_operator")
        self.assertIn("local_reduce", reduce_pack_profile["primitive_ids"])

    def test_catalog_exposes_agent_visible_primitive_descriptions(self):
        primitives = list_primitives_for_stage("single_fused_operator")
        primitive_ids = {primitive["primitive_id"] for primitive in primitives}

        self.assertIn("tile_load", primitive_ids)
        self.assertIn("layout_pack", primitive_ids)
        self.assertIn("elementwise_compute", primitive_ids)
        self.assertTrue(all("optimization_knobs" in primitive for primitive in primitives))

    def test_resource_manifest_exposes_catalog_without_full_primitive_payload(self):
        manifest = build_resource_manifest("scaled_interleaved_shard_pack", language="triton")

        primitive_resource = manifest["knowledge"]["primitive_catalog"]
        self.assertEqual(primitive_resource["tool_name"], "query_primitive_catalog")
        self.assertEqual(primitive_resource["current_stage"], "single_fused_operator")
        self.assertIn("layout_pack", primitive_resource["recommended_primitive_ids"])
        self.assertNotIn("available_primitives", primitive_resource)

    def test_context_resources_groups_contracts_knowledge_experience_and_state(self):
        resources = build_context_resources("transpose_last_two_dims", language="triton")

        self.assertEqual(resources["schema_version"], "context_resources_v1")
        self.assertIn("manifest", resources["contracts"])
        self.assertIn("task_reference", resources["knowledge"])
        self.assertIn("public_knowledge", resources["knowledge"])
        self.assertIn("primitive_catalog", resources["knowledge"])
        self.assertIn("experience_store", resources["experience"])
        self.assertIn("candidate_store", resources["state"])


if __name__ == "__main__":
    unittest.main()
