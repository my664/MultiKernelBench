import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from kernel_agent import cli as kernel_cli
from kernel_agent import planner as kernel_planner
from kernel_agent import runner as kernel_runner
from kernel_agent import tools as kernel_tools
from kernel_agent.schemas import PlanDecision
from kernel_agent.schemas import ToolResult


class KernelAgentTritonCommTests(unittest.TestCase):
    def test_choose_initial_plan_routes_triton_communication_tasks_to_layout_transform(self):
        decision = kernel_planner.choose_initial_plan(
            "transpose_last_two_dims",
            "communication",
            language="triton",
        )

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "triton_comm_layout_transform")
        self.assertTrue(decision.must_use_native_kernel)
        self.assertIn("language=triton", decision.notes)
        self.assertIn("task_family=communication", decision.notes)

    def test_choose_initial_plan_routes_triton_fused_pack_tasks_to_fused_pack_strategy(self):
        decision = kernel_planner.choose_initial_plan(
            "scaled_interleaved_shard_pack",
            "communication",
            language="triton",
        )

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "triton_comm_fused_pack")
        self.assertTrue(decision.must_use_native_kernel)

    def test_choose_initial_plan_routes_triton_local_reduce_pack_tasks_to_reduce_pack_strategy(self):
        decision = kernel_planner.choose_initial_plan(
            "local_sum_shard_pack",
            "communication",
            language="triton",
        )

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "triton_comm_local_reduce_pack")
        self.assertTrue(decision.must_use_native_kernel)

    def test_plan_initial_round_routes_triton_communication_tasks_to_layout_transform(self):
        decision = kernel_planner.plan_initial_round(
            task_name="transpose_last_two_dims",
            task_family="communication",
            language="triton",
            task_context={"task_name": "transpose_last_two_dims", "task_family": "communication"},
        )

        self.assertEqual(decision["next_action"], "generate")
        self.assertEqual(decision["strategy"], "triton_comm_layout_transform")
        self.assertFalse(decision["stop"])

    def test_choose_initial_plan_keeps_cuda_defaults_unchanged(self):
        decision = kernel_planner.choose_initial_plan("relu", "activation", language="cuda")

        self.assertIsInstance(decision, PlanDecision)
        self.assertEqual(decision.strategy, "inline_cuda_elementwise_kernel")
        self.assertTrue(decision.must_use_native_kernel)
        self.assertIn("task_family=activation", decision.notes)

    def test_read_reference_accepts_triton_language_and_uses_it_for_reference_files(self):
        with patch.object(
            kernel_tools,
            "get_task_definition",
            return_value={"category": "communication"},
        ), patch.object(
            kernel_tools,
            "read_relavant_files",
            return_value=("task source", "example task source", "example solution source"),
        ) as mock_read:
            result = kernel_tools.read_reference("transpose_last_two_dims", language="triton")

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "read_reference")
        self.assertEqual(result.payload["language"], "triton")
        mock_read.assert_called_once_with("triton", "transpose_last_two_dims", "add")

    def test_generate_candidate_accepts_triton_language_and_records_it(self):
        with patch.object(
            kernel_tools,
            "generate_candidate_with_llm",
            return_value={
                "response_content": "```triton\nprint('ok')\n```",
                "code": "print('ok')",
                "reasoning_content": "used llm",
            },
        ) as mock_generate:
            result = kernel_tools.generate_candidate(
                "transpose_last_two_dims",
                "comm_add_shot",
                "llm",
                language="triton",
            )

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "generate_candidate")
        self.assertEqual(result.payload["language"], "triton")
        mock_generate.assert_called_once_with(
            "transpose_last_two_dims",
            "comm_add_shot",
            feedback=None,
            language="triton",
            cwd=kernel_tools.PROJECT_ROOT,
        )

    def test_evaluate_candidate_forwards_language_to_evaluator(self):
        with patch.object(
            kernel_tools,
            "evaluate_single_task",
            return_value={"task_name": "transpose_last_two_dims", "status": "success"},
        ) as mock_evaluate:
            result = kernel_tools.evaluate_candidate(
                "transpose_last_two_dims",
                "print('ok')",
                language="triton",
            )

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "evaluate_candidate")
        mock_evaluate.assert_called_once_with("print('ok')", "transpose_last_two_dims", "triton")

    def test_run_task_threads_language_through_smoke_loop(self):
        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value={
                "next_action": "generate",
                "strategy": "triton_comm_layout_transform",
                "stop": False,
                "seed_candidate_ids": [],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "notes": ["language=triton", "task_family=communication"],
                "round_id": 0,
                "task_context": {"task_name": "transpose_last_two_dims", "task_family": "communication"},
            },
        ) as mock_plan_initial_round, patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"code": "print('ok')"},
            ),
        ) as mock_generate_candidate, patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"status": "success"},
            ),
        ) as mock_evaluate_candidate, patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"status": "success"},
            ),
        ) as mock_record_result:
            result = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=1,
                tier="smoke",
                language="triton",
            )

        self.assertEqual(result["final_status"], "success")
        mock_plan_initial_round.assert_called_once_with(
            task_name="transpose_last_two_dims",
            task_family="communication",
            language="triton",
            task_context=unittest.mock.ANY,
        )
        mock_generate_candidate.assert_called_once()
        generate_args = mock_generate_candidate.call_args
        self.assertEqual(generate_args.args[:3], ("transpose_last_two_dims", "triton_comm_layout_transform", "demo-model"))
        self.assertEqual(generate_args.kwargs["language"], "triton")
        self.assertEqual(
            generate_args.kwargs["feedback"]["fusion_context"]["fusion_profile"]["fusion_stage"],
            "primitive_correctness",
        )
        mock_evaluate_candidate.assert_called_once_with(
            "transpose_last_two_dims",
            "print('ok')",
            tier="smoke",
            language="triton",
        )
        mock_record_result.assert_called_once()

    def test_run_task_summary_includes_language(self):
        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value={
                "next_action": "generate",
                "strategy": "triton_comm_layout_transform",
                "stop": False,
                "seed_candidate_ids": [],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "notes": ["language=triton", "task_family=communication"],
                "round_id": 0,
                "task_context": {"task_name": "transpose_last_two_dims", "task_family": "communication"},
            },
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"code": "print('ok')"},
            ),
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"status": "success"},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"status": "success"},
            ),
        ):
            result = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=1,
                tier="smoke",
                language="triton",
            )

        self.assertEqual(result["language"], "triton")

    def test_smoke_cli_prints_language_in_result(self):
        stdout = StringIO()

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value={
                "next_action": "generate",
                "strategy": "triton_comm_layout_transform",
                "stop": False,
                "seed_candidate_ids": [],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "notes": ["language=triton", "task_family=communication"],
                "round_id": 0,
                "task_context": {"task_name": "transpose_last_two_dims", "task_family": "communication"},
            },
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"code": "print('ok')"},
            ),
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"status": "success"},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"status": "success"},
            ),
        ), redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                ["smoke", "--task", "transpose_last_two_dims", "--language", "triton", "--model", "demo-model"]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["language"], "triton")

    def test_smoke_cli_forwards_language_to_runner(self):
        with patch.object(kernel_cli, "run_task", return_value={"final_status": "success"}) as mock_run_task:
            exit_code = kernel_cli.main(
                ["smoke", "--task", "transpose_last_two_dims", "--language", "triton", "--model", "demo-model"]
            )

        self.assertEqual(exit_code, 0)
        mock_run_task.assert_called_once_with(
            "transpose_last_two_dims",
            "demo-model",
            max_rounds=2,
            tier="smoke",
            language="triton",
            evolution_mode="auto",
            objective="train_until_correct",
            run_state_path=None,
            resume=False,
        )

    def test_smoke_cli_without_model_uses_default_llm_route(self):
        stdout = StringIO()

        with patch.object(kernel_cli, "run_task", return_value={"final_status": "success", "language": "triton"}) as mock_run_task, redirect_stdout(stdout):
            exit_code = kernel_cli.main(["smoke", "--task", "transpose_last_two_dims", "--language", "triton"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["final_status"], "success")
        self.assertEqual(payload["language"], "triton")
        mock_run_task.assert_called_once_with(
            "transpose_last_two_dims",
            "llm",
            max_rounds=2,
            tier="smoke",
            language="triton",
            evolution_mode="auto",
            objective="train_until_correct",
            run_state_path=None,
            resume=False,
        )


if __name__ == "__main__":
    unittest.main()
