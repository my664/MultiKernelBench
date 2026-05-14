import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_agent.benchmark_protocol import (
    build_paired_benchmark_comparison,
    build_candidate_specs_from_run_state,
    run_benchmark_protocol,
    summarize_benchmark_trials,
)
from kernel_agent.schemas import ToolResult


class KernelAgentBenchmarkProtocolTests(unittest.TestCase):
    def test_summarize_benchmark_trials_marks_noisy_tiny_kernel_as_smoke_only(self):
        trials = [
            {
                "status": "success",
                "compiled": True,
                "correctness_passed": True,
                "benchmark_executed": True,
                "latency": latency,
                "speedup": 1.0,
                "hardware": "RTX 4060",
            }
            for latency in [0.03, 0.04, 0.13, 0.05, 0.06]
        ]

        summary = summarize_benchmark_trials(
            "transpose_last_two_dims-c000",
            trials,
            min_repeats=5,
            max_cv=0.25,
            max_spread_ratio=2.0,
        )

        self.assertEqual(summary["candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(summary["trial_count"], 5)
        self.assertTrue(summary["all_correct"])
        self.assertTrue(summary["all_benchmarked"])
        self.assertEqual(summary["claim_readiness"], "smoke_only")
        self.assertFalse(summary["stable_measurement_ready"])
        self.assertFalse(summary["performance_claim_ready"])
        self.assertIn("stable_measurement_not_ready", summary["performance_claim_reasons"])
        self.assertIn("coefficient_of_variation", summary["stability_reasons"])
        self.assertIn("latency_spread_ratio", summary["stability_reasons"])

    def test_summarize_benchmark_trials_splits_stable_measurement_from_performance_claim(self):
        trials = [
            {
                "status": "success",
                "compiled": True,
                "correctness_passed": True,
                "benchmark_executed": True,
                "latency": latency,
                "speedup": 0.88,
                "hardware": "RTX 4060",
            }
            for latency in [0.101, 0.102, 0.1, 0.1015, 0.1005]
        ]

        summary = summarize_benchmark_trials(
            "transpose_last_two_dims-c001",
            trials,
            min_repeats=5,
            max_cv=0.25,
            max_spread_ratio=2.0,
            min_speedup=1.0,
        )

        self.assertEqual(summary["claim_readiness"], "claim_ready")
        self.assertTrue(summary["stable_measurement_ready"])
        self.assertFalse(summary["performance_claim_ready"])
        self.assertIn("speedup_below_threshold", summary["performance_claim_reasons"])

    def test_summarize_benchmark_trials_marks_performance_claim_ready_only_after_speedup_threshold(self):
        trials = [
            {
                "status": "success",
                "compiled": True,
                "correctness_passed": True,
                "benchmark_executed": True,
                "latency": latency,
                "speedup": 1.12,
                "hardware": "RTX 4060",
            }
            for latency in [0.09, 0.091, 0.0895, 0.0905, 0.09]
        ]

        summary = summarize_benchmark_trials(
            "transpose_last_two_dims-c002",
            trials,
            min_repeats=5,
            max_cv=0.25,
            max_spread_ratio=2.0,
            min_speedup=1.0,
        )

        self.assertTrue(summary["stable_measurement_ready"])
        self.assertTrue(summary["performance_claim_ready"])
        self.assertEqual(summary["performance_claim_reasons"], [])

    def test_summarize_benchmark_trials_can_trim_outliers_before_stability_statistics(self):
        trials = [
            {
                "status": "success",
                "compiled": True,
                "correctness_passed": True,
                "benchmark_executed": True,
                "latency": latency,
                "speedup": 1.2,
                "hardware": "RTX 4060",
            }
            for latency in [0.04, 0.041, 0.042, 0.043, 0.2]
        ]

        summary = summarize_benchmark_trials(
            "local_sum_shard_pack-c003",
            trials,
            min_repeats=3,
            max_cv=0.25,
            max_spread_ratio=2.0,
            min_speedup=1.0,
            trim_fraction=0.2,
        )

        self.assertEqual(summary["trial_count"], 5)
        self.assertEqual(summary["analysis_latency_count"], 3)
        self.assertEqual(summary["trimmed_each_side_count"], 1)
        self.assertEqual(summary["latency_mean"], 0.042)
        self.assertTrue(summary["stable_measurement_ready"])
        self.assertTrue(summary["performance_claim_ready"])

    def test_run_benchmark_protocol_writes_summary_and_raw_trials(self):
        calls = []

        def fake_evaluate(task_name, code, *, tier, language):
            calls.append((task_name, code, tier, language))
            latency = 0.05 + len(calls) * 0.001
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "status": "success",
                    "compiled": True,
                    "correctness": {"passed": True},
                    "benchmark": {
                        "executed": True,
                        "latency": latency,
                        "baseline_latency": 0.1,
                        "speedup": 0.1 / latency,
                        "metrics": {
                            "latency": latency,
                            "speedup": 0.1 / latency,
                            "coefficient_of_variation": 0.05,
                        },
                    },
                    "hardware": "RTX 4060",
                    "artifact_dir": "/tmp/eval-artifact",
                },
            )

        with TemporaryDirectory() as temp_dir:
            summary = run_benchmark_protocol(
                task_name="relu",
                candidates=[{"candidate_id": "relu-c000", "code": "class ModelNew: pass"}],
                language="triton",
                repeats=3,
                min_repeats=3,
                output_dir=Path(temp_dir),
                evaluate_fn=fake_evaluate,
            )
            summary_path = Path(summary["summary_path"])
            raw_trial_path = Path(temp_dir) / "relu-c000_trial_0.json"
            summary_exists = summary_path.is_file()
            raw_trial_exists = raw_trial_path.is_file()

        self.assertEqual(len(calls), 6)
        self.assertEqual(summary["schema_version"], "benchmark_protocol_run_v1")
        self.assertEqual(summary["protocol"]["warmup_repeats"], 3)
        self.assertEqual(summary["candidates"]["relu-c000"]["trial_count"], 3)
        self.assertEqual(summary["candidates"]["relu-c000"]["claim_readiness"], "claim_ready")
        self.assertTrue(summary["candidates"]["relu-c000"]["stable_measurement_ready"])
        self.assertTrue(summary["candidates"]["relu-c000"]["performance_claim_ready"])
        self.assertTrue(summary_exists)
        self.assertTrue(raw_trial_exists)

    def test_run_benchmark_protocol_runs_warmups_outside_measured_trials(self):
        calls = []

        def fake_evaluate(task_name, code, *, tier, language):
            calls.append(len(calls))
            latency = 0.2 if len(calls) <= 2 else 0.05
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "status": "success",
                    "compiled": True,
                    "correctness": {"passed": True},
                    "benchmark": {
                        "executed": True,
                        "latency": latency,
                        "baseline_latency": 0.1,
                        "speedup": 0.1 / latency,
                        "metrics": {"latency": latency, "speedup": 0.1 / latency},
                    },
                    "hardware": "RTX 4060",
                },
            )

        with TemporaryDirectory() as temp_dir:
            summary = run_benchmark_protocol(
                task_name="relu",
                candidates=[{"candidate_id": "relu-c000", "code": "class ModelNew: pass"}],
                language="triton",
                repeats=3,
                warmup_repeats=2,
                min_repeats=3,
                output_dir=Path(temp_dir),
                evaluate_fn=fake_evaluate,
            )
            warmup_path = Path(temp_dir) / "relu-c000_warmup_0.json"
            trial_path = Path(temp_dir) / "relu-c000_trial_0.json"
            warmup_exists = warmup_path.is_file()
            trial_exists = trial_path.is_file()

        self.assertEqual(len(calls), 5)
        self.assertTrue(warmup_exists)
        self.assertTrue(trial_exists)
        self.assertEqual(summary["protocol"]["warmup_repeats"], 2)
        self.assertEqual(summary["candidates"]["relu-c000"]["trial_count"], 3)
        self.assertEqual(summary["candidates"]["relu-c000"]["latency_mean"], 0.05)

    def test_build_paired_benchmark_comparison_reports_stable_relative_improvement(self):
        comparison = build_paired_benchmark_comparison(
            {
                "parent-c000": {
                    "candidate_id": "parent-c000",
                    "stable_measurement_ready": True,
                    "all_correct": True,
                    "all_benchmarked": True,
                    "latency_mean": 0.05,
                    "latency_median": 0.05,
                },
                "child-c001": {
                    "candidate_id": "child-c001",
                    "stable_measurement_ready": True,
                    "all_correct": True,
                    "all_benchmarked": True,
                    "latency_mean": 0.04,
                    "latency_median": 0.04,
                },
            },
            parent_candidate_id="parent-c000",
            candidate_id="child-c001",
            min_relative_speedup=1.05,
        )

        self.assertEqual(comparison["schema_version"], "paired_benchmark_comparison_v1")
        self.assertEqual(comparison["parent_candidate_id"], "parent-c000")
        self.assertEqual(comparison["candidate_id"], "child-c001")
        self.assertEqual(comparison["relative_speedup_mean"], 1.25)
        self.assertEqual(comparison["relative_speedup_median"], 1.25)
        self.assertTrue(comparison["stable_relative_measurement_ready"])
        self.assertTrue(comparison["stable_relative_improved"])
        self.assertEqual(comparison["relative_improvement_reasons"], [])

    def test_build_paired_benchmark_comparison_requires_pairwise_confidence(self):
        comparison = build_paired_benchmark_comparison(
            {
                "parent-c000": {
                    "candidate_id": "parent-c000",
                    "stable_measurement_ready": True,
                    "all_correct": True,
                    "all_benchmarked": True,
                    "latency_mean": 0.01,
                    "latency_median": 0.01,
                    "trials": [{"latency": 0.01} for _ in range(5)],
                },
                "child-c001": {
                    "candidate_id": "child-c001",
                    "stable_measurement_ready": True,
                    "all_correct": True,
                    "all_benchmarked": True,
                    "latency_mean": 0.0088,
                    "latency_median": 0.008,
                    "trials": [{"latency": latency} for latency in [0.008, 0.008, 0.008, 0.008, 0.012]],
                },
            },
            parent_candidate_id="parent-c000",
            candidate_id="child-c001",
            min_relative_speedup=1.05,
            min_pairwise_win_rate=0.8,
            min_pairwise_relative_speedup=1.0,
        )

        self.assertEqual(comparison["relative_speedup_mean"], 1.136364)
        self.assertEqual(comparison["pairwise_trial_count"], 5)
        self.assertEqual(comparison["pairwise_win_rate"], 0.8)
        self.assertEqual(comparison["pairwise_relative_speedup_min"], 0.833333)
        self.assertFalse(comparison["stable_relative_improved"])
        self.assertIn("pairwise_relative_speedup_lower_bound_below_threshold", comparison["relative_improvement_reasons"])

    def test_run_benchmark_protocol_includes_paired_parent_candidate_comparison(self):
        def fake_evaluate(task_name, code, *, tier, language):
            latency = 0.05 if code == "parent-code" else 0.04
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "status": "success",
                    "compiled": True,
                    "correctness": {"passed": True},
                    "benchmark": {
                        "executed": True,
                        "latency": latency,
                        "baseline_latency": 0.1,
                        "speedup": 0.1 / latency,
                        "metrics": {"latency": latency, "speedup": 0.1 / latency},
                    },
                    "hardware": "RTX 4060",
                },
            )

        with TemporaryDirectory() as temp_dir:
            summary = run_benchmark_protocol(
                task_name="local_sum_shard_pack",
                candidates=[
                    {"candidate_id": "local_sum_shard_pack-c000", "code": "parent-code"},
                    {"candidate_id": "local_sum_shard_pack-c001", "code": "child-code"},
                ],
                language="triton",
                repeats=5,
                min_repeats=5,
                output_dir=Path(temp_dir),
                paired_parent_candidate_id="local_sum_shard_pack-c000",
                paired_candidate_id="local_sum_shard_pack-c001",
                min_relative_speedup=1.05,
                evaluate_fn=fake_evaluate,
            )

        paired = summary["paired_comparison"]
        self.assertEqual(paired["parent_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(paired["candidate_id"], "local_sum_shard_pack-c001")
        self.assertTrue(paired["stable_relative_improved"])
        self.assertEqual(paired["relative_speedup_mean"], 1.25)

    def test_build_candidate_specs_from_run_state_extracts_requested_candidate_code(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            run_state_path.write_text(
                json.dumps(
                    {
                        "history": [
                            {
                                "candidate_id": "c000",
                                "candidate": {"payload": {"code": "code-0"}},
                            },
                            {
                                "candidate_id": "c001",
                                "candidate": {"payload": {"code": "code-1"}},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            candidates = build_candidate_specs_from_run_state(run_state_path, candidate_ids=["c001"])

        self.assertEqual(candidates, [{"candidate_id": "c001", "code": "code-1", "source": str(run_state_path)}])


if __name__ == "__main__":
    unittest.main()
