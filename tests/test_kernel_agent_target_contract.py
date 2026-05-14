import unittest

from kernel_agent.target_contract import build_target_contract


class KernelAgentTargetContractTests(unittest.TestCase):
    def test_build_target_contract_normalizes_kernel_semantics(self):
        manifest = {
            "task_name": "local_sum_shard_pack",
            "category": "communication",
            "input_shapes": [[4, 8, 16]],
            "dtype": "float32",
            "init_args": [],
            "baseline": {"source": "reference_model", "eval_target": "Model"},
            "tolerance": {"atol": 1e-4, "rtol": 1e-4},
            "benchmark_protocol": {"warmup": 1, "reps": 5},
            "required_interface": "ModelNew",
            "reference_interface": "Model",
            "target_contract": {
                "granularity": "kernel",
                "input_symbols": ["batch", "shards", "width"],
                "inputs": [{"name": "x", "shape": ["batch", "shards", "width"], "dtype": "float32"}],
                "outputs": [{"name": "out", "shape": ["shards", "batch"], "dtype": "float32"}],
                "reference_expression": "x.sum(dim=-1).transpose(0, 1).contiguous()",
                "semantic_invariants": ["reduce width dimension before transposing batch and shard axes"],
                "optimization": {
                    "objective": "latency",
                    "allowed_changes": ["rewrite_kernel", "tile_reduce", "change_block_shape"],
                    "forbidden_changes": ["change_output_shape", "change_reduction_axis"],
                },
            },
        }

        contract = build_target_contract(manifest, tier="smoke")

        self.assertEqual(contract["schema_version"], "optimization_target_contract_v1")
        self.assertEqual(contract["target"]["id"], "local_sum_shard_pack")
        self.assertEqual(contract["target"]["granularity"], "kernel")
        self.assertEqual(contract["boundary"]["inputs"][0]["shape"], ["batch", "shards", "width"])
        self.assertEqual(contract["boundary"]["inputs"][0]["concrete_shape"], [4, 8, 16])
        self.assertEqual(contract["boundary"]["outputs"][0]["shape"], ["shards", "batch"])
        self.assertEqual(contract["boundary"]["outputs"][0]["concrete_shape"], [8, 4])
        self.assertEqual(contract["reference"]["expression"], "x.sum(dim=-1).transpose(0, 1).contiguous()")
        self.assertIn("change_reduction_axis", contract["optimization"]["forbidden_changes"])
        self.assertEqual(contract["candidate"]["required_interface"], "ModelNew")
        self.assertEqual(contract["reference"]["interface"], "Model")

    def test_build_target_contract_resolves_simple_symbolic_output_expressions(self):
        manifest = {
            "task_name": "interleaved_shard_pack",
            "category": "communication",
            "input_shapes": [[4, 8, 16]],
            "dtype": "float32",
            "baseline": {"source": "reference_model", "eval_target": "Model"},
            "target_contract": {
                "granularity": "kernel",
                "input_symbols": ["batch", "shards", "width"],
                "outputs": [{"name": "out", "shape": ["shards", "batch*width"]}],
            },
        }

        contract = build_target_contract(manifest, tier="smoke")

        self.assertEqual(contract["boundary"]["outputs"][0]["concrete_shape"], [8, 64])


if __name__ == "__main__":
    unittest.main()
