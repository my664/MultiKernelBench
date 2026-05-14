import unittest

from kernel_agent.task_operator_policy import (
    allowed_operator_ids_for_task,
    coerce_task_operator_id,
    is_local_reduce_pack_task,
    task_specific_default_operator_id,
)


class KernelAgentTaskOperatorPolicyTests(unittest.TestCase):
    def test_local_reduce_pack_policy_exposes_allowed_operator_subset(self):
        allowed = allowed_operator_ids_for_task(
            task_name="local_sum_shard_pack",
            task_family="communication",
            language="triton",
        )

        self.assertIn("triton_local_reduce_pack_single_program", allowed)
        self.assertIn("triton_local_reduce_pack_one_program_per_shard", allowed)
        self.assertIn("triton_local_reduce_pack_tiny_static_shape", allowed)
        self.assertIn("rollback_and_mutate", allowed)
        self.assertNotIn("triton_transpose_layout_aware_mapping", allowed)

    def test_task_specific_default_and_coercion_are_policy_driven(self):
        self.assertTrue(
            is_local_reduce_pack_task(
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                strategy="continue optimizing",
            )
        )
        self.assertEqual(
            task_specific_default_operator_id(
                next_action="optimize",
                task_name="transpose_last_two_dims",
                task_family="communication",
                language="triton",
                strategy="layout transform",
            ),
            "triton_transpose_layout_aware_mapping",
        )
        self.assertEqual(
            coerce_task_operator_id(
                "triton_block_shape_mutation",
                next_action="optimize",
                task_name="local_sum_shard_pack",
                task_family="communication",
                language="triton",
                strategy="local reduce pack",
            ),
            "triton_local_reduce_pack_single_program",
        )


if __name__ == "__main__":
    unittest.main()
