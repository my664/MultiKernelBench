import argparse
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kernel_agent import cli as kernel_cli
from kernel_agent.schemas import PlanDecision, ToolResult


class KernelAgentCliCommandTests(unittest.TestCase):
    def test_legacy_batch_queue_commands_are_not_registered(self):
        parser = kernel_cli.build_parser()
        subparsers_action = next(
            action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
        )

        self.assertNotIn("run-queue", subparsers_action.choices)
        self.assertNotIn("reconcile-runs", subparsers_action.choices)
        self.assertNotIn("create-optimize-campaign", subparsers_action.choices)
        self.assertNotIn("run-worker", subparsers_action.choices)
        self.assertIn("campaign-init", subparsers_action.choices)
        self.assertIn("campaign-run", subparsers_action.choices)
        self.assertIn("campaign-report", subparsers_action.choices)
        self.assertIn("runtime-doctor", subparsers_action.choices)

    def test_campaign_init_creates_queue_from_cli_tasks(self):
        stdout = StringIO()
        with TemporaryDirectory() as temp_dir, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "campaign-init",
                    "--campaign-dir",
                    temp_dir,
                    "--task",
                    "local_sum_shard_pack",
                    "--language",
                    "triton",
                    "--model",
                    "llm",
                    "--objective",
                    "optimize_latency",
                ]
            )
            payload = json.loads(stdout.getvalue())

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["item_count"], 1)
        self.assertIn("campaign_queue.json", payload["queue_path"])

    def test_campaign_run_invokes_orchestrator(self):
        stdout = StringIO()
        with patch.object(
            kernel_cli,
            "run_campaign",
            return_value={"schema_version": "campaign_run_result_v1", "status": "completed"},
        ) as mock_run, redirect_stdout(stdout):
            exit_code = kernel_cli.main(["campaign-run", "--campaign-dir", "/tmp/camp", "--max-items", "2"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["status"], "completed")
        mock_run.assert_called_once_with(campaign_dir="/tmp/camp", max_items=2)

    def test_runtime_doctor_invokes_runtime_diagnostic(self):
        stdout = StringIO()
        with patch.object(
            kernel_cli,
            "diagnose_runtime",
            return_value={"schema_version": "agent_runtime_doctor_v1", "ok": True, "status": "ok"},
        ) as mock_doctor, redirect_stdout(stdout):
            exit_code = kernel_cli.main(["runtime-doctor", "--timeout-sec", "3"])

        self.assertEqual(exit_code, 0)
        self.assertTrue(json.loads(stdout.getvalue())["ok"])
        mock_doctor.assert_called_once_with(timeout_sec=3)

    def test_read_task_returns_combined_context_payload(self):
        stdout = StringIO()

        context_payload = {
            "ok": True,
            "stage": "initial_context",
            "task_name": "transpose_last_two_dims",
            "task_family": "communication",
            "language": "triton",
            "tier": "smoke",
            "reference": {"task_name": "transpose_last_two_dims"},
            "manifest": {"task_name": "transpose_last_two_dims"},
            "experience": {"successes": []},
            "errors": [],
        }

        with patch.object(
            kernel_cli,
            "build_initial_context",
            return_value=context_payload,
        ) as mock_build_context, redirect_stdout(stdout):
            exit_code = kernel_cli.main(["read-task", "--task", "transpose_last_two_dims", "--language", "triton"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["stage"], "read_task")
        self.assertEqual(payload["task_name"], "transpose_last_two_dims")
        self.assertEqual(payload["language"], "triton")
        self.assertEqual(payload["task_family"], "communication")
        self.assertEqual(payload["route"], "local-cli")
        mock_build_context.assert_called_once_with(
            task_name="transpose_last_two_dims",
            language="triton",
            tier="smoke",
            experience_limit=5,
            error_type=None,
        )

    def test_generate_without_model_uses_llm_executor_path(self):
        stdout = StringIO()

        context_payload = {
            "task_name": "transpose_last_two_dims",
            "task_family": "communication",
            "language": "triton",
            "tier": "smoke",
            "contracts": {
                "manifest": {
                    "task_name": "transpose_last_two_dims",
                    "required_interface": "ModelNew",
                    "disallowed_patterns": ["torch.utils.cpp_extension.load_inline"],
                }
            },
        }

        with patch.object(
            kernel_cli,
            "choose_initial_plan",
            return_value=PlanDecision(
                task_name="transpose_last_two_dims",
                round_id=0,
                strategy="triton_comm_layout_transform",
                must_use_native_kernel=True,
                stop=False,
                notes=[],
            ),
        ), patch.object(
            kernel_cli,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "transpose_last_two_dims", "strategy": "triton_comm_layout_transform", "code": "def kernel(): pass"},
            ),
        ) as mock_generate, patch.object(
            kernel_cli,
            "build_initial_context",
            return_value=context_payload,
        ) as mock_build_context, redirect_stdout(stdout):
            exit_code = kernel_cli.main(["generate", "--task", "transpose_last_two_dims", "--language", "triton"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["stage"], "generate_candidate")
        self.assertEqual(payload["payload"]["strategy"], "triton_comm_layout_transform")
        self.assertEqual(payload["payload"]["code"], "def kernel(): pass")
        mock_build_context.assert_called_once_with(
            task_name="transpose_last_two_dims",
            language="triton",
            tier="smoke",
        )
        mock_generate.assert_called_once()
        call_args = mock_generate.call_args
        self.assertEqual(call_args.args[:3], ("transpose_last_two_dims", "triton_comm_layout_transform", "llm"))
        self.assertEqual(call_args.kwargs["language"], "triton")
        feedback = call_args.kwargs["feedback"]
        self.assertIsInstance(feedback, dict)
        self.assertEqual(feedback["evidence_packet"]["contracts"]["manifest"]["required_interface"], "ModelNew")
        self.assertIn("torch.utils.cpp_extension.load_inline", feedback["evidence_packet"]["contracts"]["manifest"]["disallowed_patterns"])

    def test_generate_feedback_json_still_passes_explicit_feedback(self):
        stdout = StringIO()

        with patch.object(
            kernel_cli,
            "choose_initial_plan",
            return_value=PlanDecision(
                task_name="transpose_last_two_dims",
                round_id=0,
                strategy="triton_comm_layout_transform",
                must_use_native_kernel=True,
                stop=False,
                notes=[],
            ),
        ), patch.object(
            kernel_cli,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "transpose_last_two_dims", "strategy": "triton_comm_layout_transform", "code": "def kernel(): pass"},
            ),
        ) as mock_generate, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "generate",
                    "--task",
                    "transpose_last_two_dims",
                    "--language",
                    "triton",
                    "--feedback-json",
                    "{\"explicit\": true}",
                ]
            )

        self.assertEqual(exit_code, 0)
        mock_generate.assert_called_once_with(
            "transpose_last_two_dims",
            "triton_comm_layout_transform",
            "llm",
            feedback={"explicit": True},
            language="triton",
        )

    def test_evaluate_forwards_inline_code_and_language(self):
        stdout = StringIO()

        with patch.object(
            kernel_cli,
            "evaluate_candidate",
            return_value=ToolResult(ok=True, stage="evaluate_candidate", payload={"status": "success"}),
        ) as mock_evaluate, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                ["evaluate", "--task", "transpose_last_two_dims", "--language", "triton", "--code", "print('ok')"]
            )

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertTrue(payload["ok"])
        mock_evaluate.assert_called_once_with(
            "transpose_last_two_dims",
            "print('ok')",
            tier="smoke",
            language="triton",
        )

    def test_evaluate_reads_code_from_file(self):
        stdout = StringIO()

        with TemporaryDirectory() as temp_dir:
            code_path = Path(temp_dir) / "candidate.py"
            code_path.write_text("print('from-file')", encoding="utf-8")

            with patch.object(
                kernel_cli,
                "evaluate_candidate",
                return_value=ToolResult(ok=True, stage="evaluate_candidate", payload={"status": "success"}),
            ) as mock_evaluate, redirect_stdout(stdout):
                exit_code = kernel_cli.main(
                    ["evaluate", "--task", "relu", "--code-file", str(code_path)]
                )

        self.assertEqual(exit_code, 0)
        mock_evaluate.assert_called_once_with(
            "relu",
            "print('from-file')",
            tier="smoke",
            language="cuda",
        )

    def test_run_task_forwards_language_and_rounds(self):
        stdout = StringIO()

        with patch.object(kernel_cli, "run_task", return_value={"final_status": "success"}) as mock_run_task, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                ["run-task", "--task", "transpose_last_two_dims", "--language", "triton", "--model", "demo-model", "--max-rounds", "3"]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"final_status": "success"})
        mock_run_task.assert_called_once_with(
            "transpose_last_two_dims",
            "demo-model",
            max_rounds=3,
            tier="smoke",
            language="triton",
            evolution_mode="auto",
            objective="train_until_correct",
            run_state_path=None,
            resume=False,
        )

    def test_run_task_without_model_uses_llm_default_route(self):
        stdout = StringIO()

        with patch.object(kernel_cli, "run_task", return_value={"final_status": "success"}) as mock_run_task, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                ["run-task", "--task", "transpose_last_two_dims", "--language", "triton", "--max-rounds", "3"]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"final_status": "success"})
        mock_run_task.assert_called_once_with(
            "transpose_last_two_dims",
            "llm",
            max_rounds=3,
            tier="smoke",
            language="triton",
            evolution_mode="auto",
            objective="train_until_correct",
            run_state_path=None,
            resume=False,
        )

    def test_optimize_task_can_disable_memory_guidance_for_ablation(self):
        stdout = StringIO()

        with patch.object(
            kernel_cli,
            "optimize_task_session",
            return_value={"schema_version": "task_optimize_session_v1", "run_status": "ran"},
        ) as mock_optimize, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "optimize-task",
                    "--task",
                    "local_sum_shard_pack",
                    "--language",
                    "triton",
                    "--max-iterations",
                    "1",
                    "--disable-memory-guidance",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["run_status"], "ran")
        self.assertFalse(mock_optimize.call_args.kwargs["memory_guidance"])

    def test_analyze_memory_ablation_cli_emits_pair_report(self):
        stdout = StringIO()

        with patch.object(
            kernel_cli,
            "analyze_memory_ablation_pair",
            return_value={"schema_version": "memory_ablation_pair_report_v1", "memory_changed_operator": True},
        ) as mock_analyze, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "analyze-memory-ablation",
                    "--off-run-state-path",
                    "off/run_state.json",
                    "--on-run-state-path",
                    "on/run_state.json",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertTrue(json.loads(stdout.getvalue())["memory_changed_operator"])
        mock_analyze.assert_called_once_with(
            off_run_state_path="off/run_state.json",
            on_run_state_path="on/run_state.json",
        )

    def test_analyze_memory_ablation_set_cli_accepts_repeated_pairs(self):
        stdout = StringIO()

        with patch.object(
            kernel_cli,
            "analyze_memory_ablation_set_from_paths",
            return_value={"schema_version": "memory_ablation_set_report_v1", "pair_count": 2},
        ) as mock_analyze, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "analyze-memory-ablation-set",
                    "--pair",
                    "v19_off/run_state.json:v19_on/run_state.json",
                    "--pair",
                    "v20_off/run_state.json:v20_on/run_state.json",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["pair_count"], 2)
        mock_analyze.assert_called_once_with(
            [
                ("v19_off/run_state.json", "v19_on/run_state.json"),
                ("v20_off/run_state.json", "v20_on/run_state.json"),
            ]
        )

    def test_optimize_task_dispatches_single_task_optimizer(self):
        stdout = StringIO()

        with patch.object(
            kernel_cli,
            "optimize_task_session",
            return_value={"schema_version": "task_optimize_session_v1", "session_status": "budget_exhausted"},
        ) as mock_optimize, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "optimize-task",
                    "--task",
                    "local_sum_shard_pack",
                    "--language",
                    "triton",
                    "--model",
                    "llm",
                    "--objective",
                    "optimize_latency",
                    "--max-iterations",
                    "3",
                    "--rounds-per-iteration",
                    "2",
                    "--benchmark-warmup-repeats",
                    "2",
                    "--benchmark-trim-fraction",
                    "0.2",
                    "--benchmark-min-pairwise-win-rate",
                    "0.8",
                    "--benchmark-min-pairwise-relative-speedup",
                    "1.0",
                    "--run-state-path",
                    "artifacts/runs/task_optimize/local_sum/run_state.json",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["session_status"], "budget_exhausted")
        mock_optimize.assert_called_once()
        call_kwargs = mock_optimize.call_args.kwargs
        self.assertEqual(call_kwargs["task_name"], "local_sum_shard_pack")
        self.assertEqual(call_kwargs["language"], "triton")
        self.assertEqual(call_kwargs["objective"], "optimize_latency")
        self.assertEqual(call_kwargs["max_iterations"], 3)
        self.assertEqual(call_kwargs["rounds_per_iteration"], 2)
        self.assertEqual(call_kwargs["benchmark_warmup_repeats"], 2)
        self.assertEqual(call_kwargs["benchmark_trim_fraction"], 0.2)
        self.assertEqual(call_kwargs["benchmark_min_pairwise_win_rate"], 0.8)
        self.assertEqual(call_kwargs["benchmark_min_pairwise_relative_speedup"], 1.0)
        self.assertEqual(str(call_kwargs["run_state_path"]), "artifacts/runs/task_optimize/local_sum/run_state.json")

    def test_run_task_forwards_explicit_evolution_mode(self):
        stdout = StringIO()

        with patch.object(kernel_cli, "run_task", return_value={"final_status": "success"}) as mock_run_task, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "run-task",
                    "--task",
                    "transpose_last_two_dims",
                    "--language",
                    "triton",
                    "--model",
                    "demo-model",
                    "--max-rounds",
                    "3",
                    "--evolution-mode",
                    "island_optimize",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"final_status": "success"})
        mock_run_task.assert_called_once_with(
            "transpose_last_two_dims",
            "demo-model",
            max_rounds=3,
            tier="smoke",
            language="triton",
            evolution_mode="island_optimize",
            objective="train_until_correct",
            run_state_path=None,
            resume=False,
        )

    def test_run_task_forwards_run_state_path_and_resume_flag(self):
        stdout = StringIO()

        with patch.object(kernel_cli, "run_task", return_value={"final_status": "success"}) as mock_run_task, redirect_stdout(stdout):
            exit_code = kernel_cli.main(
                [
                    "run-task",
                    "--task",
                    "transpose_last_two_dims",
                    "--language",
                    "triton",
                    "--model",
                    "demo-model",
                    "--max-rounds",
                    "3",
                    "--run-state-path",
                    "/tmp/run_state.json",
                    "--resume",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"final_status": "success"})
        mock_run_task.assert_called_once_with(
            "transpose_last_two_dims",
            "demo-model",
            max_rounds=3,
            tier="smoke",
            language="triton",
            evolution_mode="auto",
            objective="train_until_correct",
            run_state_path="/tmp/run_state.json",
            resume=True,
        )

    def test_rebenchmark_dispatches_benchmark_protocol(self):
        stdout = StringIO()

        with TemporaryDirectory() as temp_dir, patch.object(
            kernel_cli,
            "run_benchmark_protocol",
            return_value={"schema_version": "benchmark_protocol_run_v1", "summary_path": str(Path(temp_dir) / "summary.json")},
        ) as mock_benchmark:
            code_path = Path(temp_dir) / "candidate.py"
            output_dir = Path(temp_dir) / "bench"
            code_path.write_text("class ModelNew: pass", encoding="utf-8")
            with redirect_stdout(stdout):
                exit_code = kernel_cli.main(
                    [
                        "rebenchmark",
                        "--task",
                        "relu",
                        "--language",
                        "triton",
                        "--code-file",
                        str(code_path),
                        "--candidate-id",
                        "relu-c000",
                        "--paired-parent-candidate-id",
                        "relu-parent",
                        "--paired-candidate-id",
                        "relu-c000",
                        "--min-relative-speedup",
                        "1.05",
                        "--warmup-repeats",
                        "2",
                        "--trim-fraction",
                        "0.2",
                        "--min-pairwise-win-rate",
                        "0.8",
                        "--min-pairwise-relative-speedup",
                        "1.0",
                        "--repeats",
                        "5",
                        "--output-dir",
                        str(output_dir),
                    ]
                )

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["schema_version"], "benchmark_protocol_run_v1")
        mock_benchmark.assert_called_once()
        self.assertEqual(mock_benchmark.call_args.kwargs["task_name"], "relu")
        self.assertEqual(mock_benchmark.call_args.kwargs["language"], "triton")
        self.assertEqual(mock_benchmark.call_args.kwargs["repeats"], 5)
        self.assertEqual(mock_benchmark.call_args.kwargs["output_dir"], str(output_dir))
        self.assertEqual(mock_benchmark.call_args.kwargs["paired_parent_candidate_id"], "relu-parent")
        self.assertEqual(mock_benchmark.call_args.kwargs["paired_candidate_id"], "relu-c000")
        self.assertEqual(mock_benchmark.call_args.kwargs["min_relative_speedup"], 1.05)
        self.assertEqual(mock_benchmark.call_args.kwargs["warmup_repeats"], 2)
        self.assertEqual(mock_benchmark.call_args.kwargs["trim_fraction"], 0.2)
        self.assertEqual(mock_benchmark.call_args.kwargs["min_pairwise_win_rate"], 0.8)
        self.assertEqual(mock_benchmark.call_args.kwargs["min_pairwise_relative_speedup"], 1.0)
        self.assertEqual(mock_benchmark.call_args.kwargs["candidates"][0]["candidate_id"], "relu-c000")


if __name__ == "__main__":
    unittest.main()
