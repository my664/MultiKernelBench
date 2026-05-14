import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

from kernel_agent import llm_executor
from kernel_agent import cli
from kernel_agent import tools as kernel_tools
from kernel_agent.schemas import PlanDecision, ToolResult
from utils.experience_store import ExperienceStore


class KernelAgentSchemaTests(unittest.TestCase):
    def test_plan_decision_to_dict_contains_required_fields(self):
        decision = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=["start with minimal kernel"],
        )

        payload = decision.to_dict()

        self.assertEqual(payload["task_name"], "relu")
        self.assertEqual(payload["strategy"], "inline_cuda_elementwise_kernel")
        self.assertTrue(payload["must_use_native_kernel"])

    def test_tool_result_to_dict_contains_status_and_payload(self):
        result = ToolResult(
            ok=True,
            stage="read_manifest",
            payload={"tier": "smoke"},
            error=None,
        )

        payload = result.to_dict()

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["stage"], "read_manifest")
        self.assertEqual(payload["payload"]["tier"], "smoke")

    def test_cli_ping_prints_service_health_payload(self):
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            return_code = cli.main(["ping"])

        self.assertEqual(return_code, 0)
        self.assertEqual(
            json.loads(stdout.getvalue().strip()),
            {"ok": True, "service": "kernel-agent"},
        )


class KernelAgentToolsTests(unittest.TestCase):
    def test_legacy_standalone_retrieval_planner_api_is_not_exposed(self):
        self.assertFalse(hasattr(kernel_tools, "plan_retrieval"))
        self.assertFalse(hasattr(kernel_tools, "plan_retrieval_with_llm"))
        self.assertFalse(hasattr(llm_executor, "plan_retrieval_with_llm"))
        self.assertFalse(hasattr(llm_executor, "_retrieval_schema"))

    def test_read_reference_returns_task_source_and_category(self):
        result = kernel_tools.read_reference("relu")

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "read_reference")
        self.assertEqual(result.payload["task_name"], "relu")
        self.assertIn("category", result.payload)
        self.assertIn("task_source", result.payload)

    def test_read_manifest_returns_tier_input_shapes_and_allowed_libs(self):
        result = kernel_tools.read_manifest("relu", tier="smoke")

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "read_manifest")
        self.assertEqual(result.payload["tier"], "smoke")
        self.assertIn("input_shapes", result.payload)
        self.assertIn("allowed_libs", result.payload)
        self.assertIn("torch", result.payload["allowed_libs"])
        self.assertIsInstance(result.payload["input_shapes"], list)
        self.assertEqual(result.payload["required_interface"], "ModelNew")
        self.assertEqual(result.payload["reference_interface"], "Model")
        self.assertEqual(result.payload["target_contract"]["target"]["granularity"], "kernel")
        self.assertEqual(result.payload["target_contract"]["candidate"]["required_interface"], "ModelNew")

    def test_read_manifest_rejects_non_smoke_tier(self):
        result = kernel_tools.read_manifest("relu", tier="paper")

        self.assertIsInstance(result, ToolResult)
        self.assertFalse(result.ok)
        self.assertEqual(result.stage, "read_manifest")
        self.assertIsNotNone(result.error)

    def test_read_manifest_returns_precise_semantic_contract_for_local_sum_shard_pack(self):
        result = kernel_tools.read_manifest("local_sum_shard_pack", tier="smoke")

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        contract = result.payload["target_contract"]

        self.assertEqual(contract["target"]["granularity"], "kernel")
        self.assertEqual(contract["reference"]["expression"], "x.sum(dim=-1).transpose(0, 1).contiguous()")
        self.assertEqual(contract["boundary"]["inputs"][0]["shape"], ["batch", "shards", "width"])
        self.assertEqual(contract["boundary"]["inputs"][0]["concrete_shape"], [4, 8, 16])
        self.assertEqual(contract["boundary"]["outputs"][0]["shape"], ["shards", "batch"])
        self.assertEqual(contract["boundary"]["outputs"][0]["concrete_shape"], [8, 4])
        self.assertIn("change_reduction_axis", contract["optimization"]["forbidden_changes"])

    def test_query_experience_returns_successes_failures_and_lessons(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            store = ExperienceStore(path=store_path)
            store.record_raw_attempt(
                "relu",
                task_family="activation",
                fusion_stage="primitive_correctness",
                candidate_id="relu-c000",
                parent_candidate_id=None,
                baseline_candidate_id=None,
                generation_round=0,
                strategy="inline_cuda_elementwise_kernel",
                next_action="generate",
                mutation_intent="initial candidate",
                source_role="generator",
                code="def run(): pass",
                status="compile_failed",
                correctness_passed=False,
                compile_passed=False,
                benchmark_executed=False,
                failure_summary={"error_type": "compile_error", "error_message": "missing kernel"},
                source="test",
            )
            store.record_performance_result(
                "relu",
                task_family="activation",
                candidate_id="relu-c001",
                baseline_candidate_id="relu-baseline",
                generation_round=1,
                fusion_stage="primitive_performance",
                evaluation_payload={
                    "task_name": "relu",
                    "status": "success",
                    "benchmark": {
                        "executed": True,
                        "latency": 2.0,
                        "baseline_latency": 3.0,
                        "speedup": 1.5,
                        "latency_stat": "mean",
                        "metrics": {
                            "std_latency": 0.1,
                            "p50_latency": 1.9,
                            "p90_latency": 2.2,
                            "effective_bandwidth_gbps": 88.0,
                            "peak_memory_allocated_mb": 4.0,
                        },
                    },
                    "manifest": {
                        "input_shapes": [[1024]],
                        "dtype": "float32",
                        "benchmark_protocol": {"warmup": 5, "repeat": 20},
                    },
                },
                source="test",
            )
            store.record_success_case(
                "relu",
                task_family="activation",
                candidate_id="relu-c001",
                generation_round=1,
                metadata={"performance": {"speedup": 1.5, "effective_bandwidth_gbps": 88.0}},
                source="test",
            )
            store.record_failure_case(
                "relu",
                task_family="activation",
                candidate_id="relu-c002",
                generation_round=2,
                status="compile_failed",
                error_type="compile_error",
                error_message="missing kernel",
                failure_summary={"error_type": "compile_error", "error_message": "missing kernel"},
                source="test",
            )
            store.record_failure_analysis(
                "relu",
                task_family="activation",
                candidate_id="relu-c002",
                attempt_id="attempt-relu-c002",
                fusion_stage="primitive_correctness",
                generation_round=2,
                status="correctness_failed",
                error_type="correctness_error",
                error_message="wrong shard order",
                failure_stage="evaluate_candidate",
                root_cause_hypotheses=["tile_N change broke layout mapping"],
                broken_invariant="shard order",
                violated_contract="preserve output layout",
                likely_fix_direction="preserve layout mapping when changing tile_N",
                created_by="critic",
                source="test",
            )
            store.record_prompt_lesson(
                task_family="activation",
                lesson="Prefer a compact kernel first",
                note="derived from compile error",
                source="test",
            )
            store.record_optimization_lesson(
                task_family="activation",
                lesson="Increasing tile width only helps when occupancy remains high",
                applies_to=["tile_width", "occupancy"],
                avoid_when=["register pressure is already high"],
                confidence="medium",
                scope="task_family",
                evidence_strength="manual_task_family_lesson",
                operator_family="tile_width",
                bottleneck_type="register_pressure",
                supporting_attempt_ids=["exp-opt-001"],
                contradicted_by=["exp-opt-contradiction"],
                hardware_scope={"gpu": "H100"},
                shape_scope={"input_shapes": [[1024]]},
                fusion_stage_scope="primitive_correctness",
                source="test",
            )
            store.record_optimization_attempt(
                "relu",
                task_family="activation",
                candidate_id="relu-c003",
                baseline_candidate_id="relu-c001",
                status="success",
                optimization_plan={
                    "primary_metric": "latency",
                    "baseline_candidate_id": "relu-c001",
                    "mutation_intent": "increase tile width",
                    "optimization_knobs": {"tile_width": 4},
                    "resource_profile": {"registers_per_thread": 32},
                    "bottleneck_profile": {"bottleneck_type": "memory_bandwidth"},
                    "hardware_scope": {"gpu": "H100"},
                    "fusion_stage": "primitive_correctness",
                    "primitive_ids": ["elementwise_compute"],
                },
                optimization_feedback={
                    "accepted": True,
                    "improved": True,
                    "candidate_metric": 2.0,
                    "baseline_metric": 3.0,
                },
                source="test",
            )
            store.save()

            result = kernel_tools.query_experience("activation", store_path=store_path)

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "query_experience")
        self.assertIn("successes", result.payload)
        self.assertIn("failures", result.payload)
        self.assertIn("lessons", result.payload)
        self.assertIn("raw_attempts", result.payload)
        self.assertIn("performance_records", result.payload)
        self.assertIn("failure_analyses", result.payload)
        self.assertIn("optimizations", result.payload)
        self.assertIn("optimization_lessons", result.payload)
        self.assertIn("experience_capabilities", result.payload)
        self.assertGreaterEqual(len(result.payload["raw_attempts"]), 1)
        self.assertGreaterEqual(len(result.payload["performance_records"]), 1)
        self.assertGreaterEqual(len(result.payload["failure_analyses"]), 1)
        self.assertGreaterEqual(len(result.payload["successes"]), 1)
        self.assertGreaterEqual(len(result.payload["failures"]), 1)
        self.assertGreaterEqual(len(result.payload["lessons"]), 1)
        self.assertGreaterEqual(len(result.payload["optimizations"]), 1)
        self.assertEqual(result.payload["raw_attempts"][0]["candidate_id"], "relu-c000")
        self.assertEqual(result.payload["raw_attempts"][0]["strategy"], "inline_cuda_elementwise_kernel")
        self.assertEqual(result.payload["raw_attempts"][0]["source_role"], "generator")
        self.assertEqual(result.payload["raw_attempts"][0]["compile_passed"], False)
        self.assertIsNotNone(result.payload["raw_attempts"][0]["code_hash"])
        self.assertEqual(result.payload["performance_records"][0]["candidate_id"], "relu-c001")
        self.assertEqual(result.payload["performance_records"][0]["baseline_candidate_id"], "relu-baseline")
        self.assertEqual(result.payload["performance_records"][0]["latency"], 2.0)
        self.assertEqual(result.payload["performance_records"][0]["baseline_latency"], 3.0)
        self.assertEqual(result.payload["performance_records"][0]["speedup"], 1.5)
        self.assertEqual(result.payload["performance_records"][0]["speedup_delta"], 0.5)
        self.assertEqual(result.payload["performance_records"][0]["p90_latency"], 2.2)
        self.assertEqual(result.payload["performance_records"][0]["effective_bandwidth_gbps"], 88.0)
        self.assertEqual(result.payload["performance_records"][0]["input_shape"], [[1024]])
        self.assertEqual(result.payload["performance_records"][0]["dtype"], "float32")
        self.assertEqual(result.payload["failure_analyses"][0]["candidate_id"], "relu-c002")
        self.assertEqual(result.payload["failure_analyses"][0]["broken_invariant"], "shard order")
        self.assertEqual(result.payload["failure_analyses"][0]["violated_contract"], "preserve output layout")
        self.assertEqual(
            result.payload["failure_analyses"][0]["likely_fix_direction"],
            "preserve layout mapping when changing tile_N",
        )
        self.assertGreaterEqual(len(result.payload["optimization_lessons"]), 1)
        self.assertEqual(result.payload["successes"][0]["performance"]["speedup"], 1.5)
        self.assertEqual(result.payload["optimizations"][0]["baseline_candidate_id"], "relu-c001")
        self.assertTrue(result.payload["optimizations"][0]["accepted"])
        self.assertEqual(result.payload["optimizations"][0]["optimization_knobs"], {"tile_width": 4})
        self.assertEqual(result.payload["optimizations"][0]["resource_profile"], {"registers_per_thread": 32})
        self.assertEqual(result.payload["optimizations"][0]["bottleneck_type"], "memory_bandwidth")
        self.assertEqual(result.payload["optimizations"][0]["hardware_scope"], {"gpu": "H100"})
        self.assertEqual(result.payload["optimizations"][0]["fusion_stage"], "primitive_correctness")
        self.assertEqual(result.payload["optimizations"][0]["primitive_ids"], ["elementwise_compute"])
        self.assertEqual(
            result.payload["optimization_lessons"][0]["lesson"],
            "Increasing tile width only helps when occupancy remains high",
        )
        self.assertEqual(result.payload["optimization_lessons"][0]["scope"], "task_family")
        self.assertEqual(result.payload["optimization_lessons"][0]["confidence"], "medium")
        self.assertEqual(result.payload["optimization_lessons"][0]["evidence_strength"], "manual_task_family_lesson")
        self.assertEqual(result.payload["optimization_lessons"][0]["operator_family"], "tile_width")
        self.assertEqual(result.payload["optimization_lessons"][0]["bottleneck_type"], "register_pressure")
        self.assertEqual(result.payload["optimization_lessons"][0]["contradicted_by"], ["exp-opt-contradiction"])
        self.assertEqual(result.payload["optimization_lessons"][0]["shape_scope"], {"input_shapes": [[1024]]})
        self.assertIn("optimization", result.payload["experience_capabilities"]["record_kinds"])
        self.assertIn("optimization_lesson", result.payload["experience_capabilities"]["record_kinds"])
        self.assertIn("raw_attempt", result.payload["experience_capabilities"]["record_kinds"])
        self.assertIn("performance", result.payload["experience_capabilities"]["record_kinds"])
        self.assertIn("failure_analysis", result.payload["experience_capabilities"]["record_kinds"])

    def test_query_experience_ranks_optimization_lessons_by_scope_confidence_and_contradiction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            store = ExperienceStore(path=store_path)
            store.record_optimization_lesson(
                task_family="communication",
                lesson="Cross-task lesson should be a weak hint.",
                scope="cross_task",
                confidence="high",
                evidence_strength="manual_cross_task_lesson",
                operator_family="triton_num_warps",
                source="test",
            )
            store.record_optimization_lesson(
                task_family="communication",
                lesson="Contradicted task-local lesson should be demoted.",
                scope="task_local",
                confidence="high",
                evidence_strength="single_task_local_rejection",
                operator_family="triton_local_reduce_pack",
                contradicted_by=["communication-c999"],
                source="test",
            )
            store.record_optimization_lesson(
                task_family="communication",
                lesson="Task-local high confidence lesson should rank first.",
                scope="task_local",
                confidence="high",
                evidence_strength="single_task_local_rejection",
                operator_family="triton_local_reduce_pack",
                bottleneck_type="candidate_slower_than_safe_baseline",
                source="test",
            )
            store.save()

            result = kernel_tools.query_experience("communication", limit=3, store_path=store_path)

        lessons = result.payload["optimization_lessons"]
        self.assertEqual(lessons[0]["lesson"], "Task-local high confidence lesson should rank first.")
        self.assertEqual(lessons[0]["retrieval_score"], 6.0)
        self.assertGreater(lessons[0]["retrieval_score"], lessons[1]["retrieval_score"])
        self.assertGreater(lessons[1]["retrieval_score"], lessons[2]["retrieval_score"])
        self.assertEqual(lessons[2]["lesson"], "Contradicted task-local lesson should be demoted.")

    def test_query_experience_uses_agent_query_filters(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            store = ExperienceStore(path=store_path)
            store.record_optimization_lesson(
                task_family="communication",
                lesson="Tile widening was slower for this local reduction shape.",
                operator_family="tile_width",
                bottleneck_type="candidate_slower_than_safe_baseline",
                confidence="high",
                source="test",
            )
            store.record_optimization_attempt(
                "local_sum_shard_pack",
                task_family="communication",
                candidate_id="comm-c010",
                baseline_candidate_id="comm-c001",
                status="success",
                optimization_plan={
                    "primary_metric": "latency",
                    "variation_operator_id": "tile_width_sweep",
                    "operator_application": {"operator_id": "tile_width_sweep"},
                    "bottleneck_profile": {"bottleneck_type": "candidate_slower_than_safe_baseline"},
                },
                optimization_feedback={
                    "accepted": False,
                    "improved": False,
                    "rejection_reason": "correct_but_slower",
                    "candidate_metric": 12.0,
                    "baseline_metric": 10.0,
                },
                source="test",
            )
            store.record_optimization_attempt(
                "transpose_last_two_dims",
                task_family="communication",
                candidate_id="comm-c011",
                baseline_candidate_id="comm-c001",
                status="success",
                optimization_plan={"variation_operator_id": "num_warps_sweep"},
                optimization_feedback={"accepted": True, "improved": True},
                source="test",
            )
            store.save()

            result = kernel_tools.query_experience(
                "communication",
                store_path=store_path,
                task_name="local_sum_shard_pack",
                operator_id="tile_width_sweep",
                outcome="correct_but_slower",
                record_kinds=["optimization", "optimization_lesson"],
                bottleneck_type="candidate_slower_than_safe_baseline",
                metric_context={"speedup_delta": -0.12},
                limit=5,
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.payload["query_filter"]["operator_id"], "tile_width_sweep")
        self.assertEqual([record["candidate_id"] for record in result.payload["optimizations"]], ["comm-c010"])
        self.assertEqual(result.payload["optimization_lessons"][0]["operator_family"], "tile_width")
        self.assertEqual(result.payload["raw_attempts"], [])
        self.assertEqual(result.payload["performance_records"], [])

    def test_record_failure_analysis_result_persists_critic_attribution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_failure_analysis_result(
                    "transpose_last_two_dims",
                    candidate_id="comm-c003",
                    attempt_id="attempt-comm-c003",
                    generation_round=5,
                    fusion_stage="primitive_correctness",
                    status="correctness_failed",
                    critic_feedback={
                        "error_type": "correctness_error",
                        "error_message": "wrong shard order",
                        "failure_stage": "evaluate_candidate",
                        "root_cause_hypotheses": ["layout transform changed shard order"],
                        "broken_invariant": "shard order",
                        "violated_contract": "output must match reference layout",
                        "likely_fix_direction": "preserve layout mapping before changing tile_N",
                    },
                    source="kernel_agent",
                )

            store = ExperienceStore(path=store_path)

        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "record_failure_analysis_result")
        records = [record for record in store.to_dict()["records"] if record.get("kind") == "failure_analysis"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["candidate_id"], "comm-c003")
        self.assertEqual(records[0]["attempt_id"], "attempt-comm-c003")
        self.assertEqual(records[0]["error_type"], "correctness_error")
        self.assertEqual(records[0]["failure_stage"], "evaluate_candidate")
        self.assertEqual(records[0]["root_cause_hypotheses"], ["layout transform changed shard order"])
        self.assertEqual(records[0]["broken_invariant"], "shard order")
        self.assertEqual(records[0]["violated_contract"], "output must match reference layout")
        self.assertEqual(records[0]["likely_fix_direction"], "preserve layout mapping before changing tile_N")
        self.assertEqual(records[0]["created_by"], "critic")

    def test_record_performance_result_persists_bench_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_performance_result(
                    "relu",
                    candidate_id="relu-c020",
                    baseline_candidate_id="relu-c001",
                    generation_round=4,
                    fusion_stage="primitive_performance",
                    evaluation_payload={
                        "task_name": "relu",
                        "status": "success",
                        "benchmark": {
                            "executed": True,
                            "latency": 1.5,
                            "baseline_latency": 2.0,
                            "speedup": 1.333,
                            "latency_stat": "mean",
                            "metrics": {
                                "throughput": 1024.0,
                                "std_latency": 0.05,
                                "p50_latency": 1.45,
                                "p90_latency": 1.62,
                                "effective_bandwidth_gbps": 120.0,
                                "peak_memory_allocated_mb": 8.0,
                            },
                        },
                        "manifest": {
                            "input_shapes": [[2048]],
                            "dtype": "float16",
                            "benchmark_protocol": {"warmup": 10, "repeat": 50},
                        },
                    },
                    source="kernel_agent",
                )

            store = ExperienceStore(path=store_path)

        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "record_performance_result")
        records = [record for record in store.to_dict()["records"] if record.get("kind") == "performance"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["candidate_id"], "relu-c020")
        self.assertEqual(records[0]["baseline_candidate_id"], "relu-c001")
        self.assertEqual(records[0]["latency"], 1.5)
        self.assertEqual(records[0]["baseline_latency"], 2.0)
        self.assertEqual(records[0]["speedup"], 1.333)
        self.assertAlmostEqual(records[0]["speedup_delta"], 0.333)
        self.assertEqual(records[0]["throughput"], 1024.0)
        self.assertEqual(records[0]["std_latency"], 0.05)
        self.assertEqual(records[0]["p50_latency"], 1.45)
        self.assertEqual(records[0]["p90_latency"], 1.62)
        self.assertEqual(records[0]["effective_bandwidth_gbps"], 120.0)
        self.assertEqual(records[0]["memory_allocated"], 8.0)
        self.assertEqual(records[0]["input_shape"], [[2048]])
        self.assertEqual(records[0]["dtype"], "float16")

    def test_record_result_persists_candidate_lineage_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_result(
                    "relu",
                    {
                        "task_name": "relu",
                        "status": "success",
                        "stage_reached": "primitive_performance",
                        "benchmark": {"latency": 1.5, "speedup": 1.2},
                    },
                    candidate_id="relu-c020",
                    generation_round=4,
                    parent_candidate_id="relu-c019",
                    baseline_candidate_id="relu-c001",
                    fusion_stage="primitive_performance",
                    mutation_intent="increase tile width",
                    source="kernel_agent",
                )

            store = ExperienceStore(path=store_path)

        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "record_result")
        records = [record for record in store.to_dict()["records"] if record.get("kind") == "success"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["candidate_id"], "relu-c020")
        self.assertEqual(records[0]["generation_round"], 4)
        self.assertEqual(records[0]["parent_candidate_id"], "relu-c019")
        self.assertEqual(records[0]["baseline_candidate_id"], "relu-c001")
        self.assertEqual(records[0]["fusion_stage"], "primitive_performance")
        self.assertEqual(records[0]["mutation_intent"], "increase tile width")
        self.assertEqual(records[0]["metadata"]["performance"]["latency"], 1.5)

    def test_record_attempt_result_persists_raw_attempt_experience(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_attempt_result(
                    "relu",
                    candidate_id="relu-c010",
                    generation_round=3,
                    strategy="repair_compile_native_cuda",
                    next_action="repair",
                    source_role="generator",
                    code="def kernel(x):\n    return x",
                    evaluation_payload={
                        "task_name": "relu",
                        "status": "correctness_failed",
                        "compiled": True,
                        "correctness": {"passed": False},
                        "benchmark": {"executed": False},
                        "failure_summary": {
                            "error_type": "correctness_error",
                            "error_message": "wrong mapping",
                        },
                    },
                    parent_candidate_id="relu-c009",
                    baseline_candidate_id="relu-c001",
                    fusion_stage="primitive_correctness",
                    mutation_intent="preserve launch shape and patch indexing",
                    source="kernel_agent",
                )

            store = ExperienceStore(path=store_path)

        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "record_attempt_result")
        attempts = [record for record in store.to_dict()["records"] if record.get("kind") == "raw_attempt"]
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["candidate_id"], "relu-c010")
        self.assertEqual(attempts[0]["parent_candidate_id"], "relu-c009")
        self.assertEqual(attempts[0]["baseline_candidate_id"], "relu-c001")
        self.assertEqual(attempts[0]["strategy"], "repair_compile_native_cuda")
        self.assertEqual(attempts[0]["next_action"], "repair")
        self.assertEqual(attempts[0]["source_role"], "generator")
        self.assertEqual(attempts[0]["status"], "correctness_failed")
        self.assertTrue(attempts[0]["compile_passed"])
        self.assertFalse(attempts[0]["correctness_passed"])
        self.assertFalse(attempts[0]["benchmark_executed"])
        self.assertEqual(attempts[0]["failure_summary"]["error_type"], "correctness_error")
        self.assertIsNotNone(attempts[0]["code_hash"])

    def test_record_optimization_result_persists_optimization_experience(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_optimization_result(
                    "relu",
                    optimization_plan={
                        "baseline_candidate_id": "relu-c001",
                        "rollback_candidate_id": "relu-c001",
                        "primary_metric": "latency",
                        "mutation_intent": "increase vector width",
                        "optimization_knobs": {"num_warps": 4, "block_m": 32},
                        "resource_profile": {"shared_memory_bytes": 2048},
                        "bottleneck_profile": {"bottleneck_type": "memory_coalescing", "evidence": ["low bandwidth"]},
                        "hardware_scope": {"gpu": "H100", "num_gpus": 1},
                        "fusion_stage": "single_fused_operator",
                        "primitive_ids": ["elementwise_compute", "layout_pack"],
                    },
                    optimization_feedback={
                        "candidate_id": "relu-c002",
                        "accepted": False,
                        "improved": False,
                        "rejection_reason": "performance_not_improved",
                        "candidate_metric": 3.4,
                        "baseline_metric": 3.0,
                    },
                    evaluation_payload={"task_name": "relu", "status": "success"},
                    generation_round=2,
                    parent_candidate_id="relu-c001",
                    optimization_reflection={
                        "schema_version": "optimization_reflection_v1",
                        "task_name": "relu",
                        "task_family": "activation",
                        "candidate_id": "relu-c002",
                        "baseline_candidate_id": "relu-c001",
                        "parent_candidate_id": "relu-c001",
                        "rejection_reason": "performance_not_improved",
                        "suspected_bottleneck": "candidate_slower_than_safe_baseline",
                        "bottleneck_type": "candidate_slower_than_safe_baseline",
                        "lesson": (
                            "relu candidate relu-c002 was rejected with performance_not_improved; "
                            "suspected bottleneck is candidate_slower_than_safe_baseline."
                        ),
                        "avoid_repeating": [
                            "performance_not_improved",
                            "candidate_slower_than_safe_baseline",
                        ],
                        "scope": "task_local",
                        "confidence": "medium",
                        "evidence_strength": "single_task_local_rejection",
                        "operator_family": None,
                        "recommended_next_operator": "switch_operator_or_params_from_safe_baseline",
                        "memory_write_decision": {
                            "schema_version": "memory_write_decision_v1",
                            "should_write": True,
                            "memory_type": "hypothesis_update",
                            "write_reason": "agent judged the rejection as reusable optimization evidence",
                            "retrieval_keys": ["relu", "performance_not_improved"],
                            "reuse_when": ["same task or similar activation kernel"],
                            "avoid_when": ["performance_not_improved"],
                            "rebenchmark_when": [],
                        },
                    },
                    source="kernel_agent",
                )

            store = ExperienceStore(path=store_path)
            records = store.to_dict()["records"]
            lesson_family = [
                record.get("task_family")
                for record in records
                if record.get("kind") == "optimization_lesson"
            ][0]
            query = kernel_tools.query_experience(lesson_family, store_path=store_path)

        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "record_optimization_result")
        optimization_records = [record for record in records if record.get("kind") == "optimization"]
        self.assertEqual(len(optimization_records), 1)
        self.assertEqual(optimization_records[0]["baseline_candidate_id"], "relu-c001")
        self.assertEqual(optimization_records[0]["candidate_id"], "relu-c002")
        self.assertEqual(optimization_records[0]["generation_round"], 2)
        self.assertEqual(optimization_records[0]["parent_candidate_id"], "relu-c001")
        self.assertEqual(optimization_records[0]["rejection_reason"], "performance_not_improved")
        self.assertEqual(optimization_records[0]["optimization_knobs"], {"num_warps": 4, "block_m": 32})
        self.assertEqual(optimization_records[0]["resource_profile"], {"shared_memory_bytes": 2048})
        self.assertEqual(optimization_records[0]["bottleneck_type"], "memory_coalescing")
        self.assertEqual(optimization_records[0]["hardware_scope"], {"gpu": "H100", "num_gpus": 1})
        self.assertEqual(optimization_records[0]["fusion_stage"], "single_fused_operator")
        self.assertEqual(optimization_records[0]["primitive_ids"], ["elementwise_compute", "layout_pack"])
        lesson_records = [record for record in records if record.get("kind") == "optimization_lesson"]
        self.assertEqual(len(lesson_records), 1)
        self.assertIn("performance_not_improved", lesson_records[0]["lesson"])
        self.assertIn("relu-c002", lesson_records[0]["supporting_attempt_ids"])
        self.assertIn("performance_not_improved", lesson_records[0]["avoid_when"])
        self.assertEqual(lesson_records[0]["metadata"]["optimization_reflection"]["candidate_id"], "relu-c002")
        self.assertEqual(lesson_records[0]["scope"], "task_local")
        self.assertEqual(lesson_records[0]["confidence"], "medium")
        self.assertEqual(lesson_records[0]["evidence_strength"], "single_task_local_rejection")
        self.assertEqual(lesson_records[0]["operator_family"], None)
        self.assertEqual(lesson_records[0]["bottleneck_type"], "candidate_slower_than_safe_baseline")
        self.assertEqual(
            lesson_records[0]["metadata"]["optimization_reflection"]["suspected_bottleneck"],
            "candidate_slower_than_safe_baseline",
        )
        self.assertTrue(query.ok)
        self.assertEqual(query.payload["optimization_lessons"][0]["scope"], "task_local")
        self.assertEqual(query.payload["optimization_lessons"][0]["confidence"], "medium")
        self.assertEqual(
            query.payload["optimization_lessons"][0]["evidence_strength"],
            "single_task_local_rejection",
        )
        self.assertEqual(
            query.payload["optimization_lessons"][0]["bottleneck_type"],
            "candidate_slower_than_safe_baseline",
        )
        self.assertEqual(
            query.payload["optimization_lessons"][0]["suspected_bottleneck"],
            "candidate_slower_than_safe_baseline",
        )
        self.assertEqual(
            query.payload["optimization_lessons"][0]["recommended_next_operator"],
            "switch_operator_or_params_from_safe_baseline",
        )
        self.assertEqual(query.payload["optimization_lessons"][0]["optimization_reflection"]["candidate_id"], "relu-c002")

    def test_record_optimization_result_skips_lesson_when_agent_declines_memory_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_optimization_result(
                    "relu",
                    optimization_plan={
                        "baseline_candidate_id": "relu-c001",
                        "rollback_candidate_id": "relu-c001",
                        "primary_metric": "latency",
                    },
                    optimization_feedback={
                        "candidate_id": "relu-c002",
                        "accepted": False,
                        "improved": None,
                        "rejection_reason": "measurement_unstable",
                    },
                    evaluation_payload={"task_name": "relu", "status": "success"},
                    generation_round=2,
                    parent_candidate_id="relu-c001",
                    optimization_reflection={
                        "candidate_id": "relu-c002",
                        "lesson": "Do not store this noisy observation as reusable memory.",
                        "should_write_to_experience": False,
                        "memory_write_decision": {
                            "schema_version": "memory_write_decision_v1",
                            "should_write": False,
                            "memory_type": "skip",
                            "write_reason": "single noisy observation should stay in trace only",
                            "retrieval_keys": ["relu", "measurement_unstable"],
                            "reuse_when": [],
                            "avoid_when": [],
                            "rebenchmark_when": ["repeat with paired benchmark"],
                        },
                    },
                    source="kernel_agent",
                )

            records = ExperienceStore(path=store_path).to_dict()["records"]

        self.assertTrue(result.ok)
        self.assertIsNone(result.payload["lesson_record"])
        self.assertEqual(result.payload["memory_write_decision"]["should_write"], False)
        self.assertEqual(len([record for record in records if record.get("kind") == "optimization"]), 1)
        self.assertEqual(len([record for record in records if record.get("kind") == "optimization_lesson"]), 0)

    def test_record_optimization_result_does_not_write_lesson_without_agent_memory_decision(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_optimization_result(
                    "relu",
                    optimization_plan={
                        "baseline_candidate_id": "relu-c001",
                        "rollback_candidate_id": "relu-c001",
                        "primary_metric": "latency",
                    },
                    optimization_feedback={
                        "candidate_id": "relu-c002",
                        "accepted": False,
                        "improved": False,
                        "rejection_reason": "correct_but_slower",
                    },
                    evaluation_payload={"task_name": "relu", "status": "success"},
                    generation_round=2,
                    parent_candidate_id="relu-c001",
                    optimization_reflection={
                        "candidate_id": "relu-c002",
                        "lesson": "This plain reflection text alone is not an agent memory write decision.",
                    },
                    source="kernel_agent",
                )

            records = ExperienceStore(path=store_path).to_dict()["records"]

        self.assertTrue(result.ok)
        self.assertIsNone(result.payload["lesson_record"])
        self.assertEqual(result.payload["memory_write_decision"]["source"], "missing_agent_memory_decision")
        self.assertEqual(result.payload["memory_write_decision"]["should_write"], False)
        self.assertEqual(len([record for record in records if record.get("kind") == "optimization"]), 1)
        self.assertEqual(len([record for record in records if record.get("kind") == "optimization_lesson"]), 0)

    def test_record_optimization_result_uses_agent_memory_write_decision_for_lesson_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_optimization_result(
                    "local_sum_shard_pack",
                    optimization_plan={
                        "baseline_candidate_id": "local_sum_shard_pack-c000",
                        "rollback_candidate_id": "local_sum_shard_pack-c000",
                        "primary_metric": "latency",
                    },
                    optimization_feedback={
                        "candidate_id": "local_sum_shard_pack-c001",
                        "accepted": True,
                        "improved": True,
                        "search_hypothesis_outcome": {
                            "hypothesis_id": "H1_static_maskless_single_cta",
                            "outcome": "inconclusive",
                            "reason": "paired_rebenchmark_measurement_unstable",
                        },
                    },
                    evaluation_payload={"task_name": "local_sum_shard_pack", "status": "success"},
                    generation_round=1,
                    parent_candidate_id="local_sum_shard_pack-c000",
                    optimization_reflection={
                        "candidate_id": "local_sum_shard_pack-c001",
                        "operator_id": "triton_static_maskless_single_cta",
                        "operator_family": "triton_static_maskless_single_cta",
                        "bottleneck_type": "measurement_noise",
                        "scope": "task_local",
                        "confidence": "medium",
                        "evidence_strength": "agent_curated_hypothesis_outcome",
                        "memory_write_decision": {
                            "schema_version": "memory_write_decision_v1",
                            "should_write": True,
                            "memory_type": "hypothesis_update",
                            "write_reason": "agent judged this as useful noisy hypothesis evidence",
                            "lesson_summary": "H1 had a correct candidate with parent-relative signal, but promotion needs stable paired rebenchmark.",
                            "retrieval_keys": [
                                "local_sum_shard_pack",
                                "H1_static_maskless_single_cta",
                                "paired_rebenchmark_measurement_unstable",
                            ],
                            "reuse_when": ["same task and static-shape single CTA hypothesis"],
                            "avoid_when": ["do not promote from single noisy paired result"],
                            "rebenchmark_when": ["increase paired repeats before treating as supported"],
                        },
                    },
                    source="kernel_agent",
                )

            records = ExperienceStore(path=store_path).to_dict()["records"]

        lesson_records = [record for record in records if record.get("kind") == "optimization_lesson"]
        self.assertTrue(result.ok)
        self.assertEqual(len(lesson_records), 1)
        self.assertEqual(
            lesson_records[0]["lesson"],
            "H1 had a correct candidate with parent-relative signal, but promotion needs stable paired rebenchmark.",
        )
        self.assertIn("H1_static_maskless_single_cta", lesson_records[0]["applies_to"])
        self.assertIn("do not promote from single noisy paired result", lesson_records[0]["avoid_when"])
        self.assertEqual(lesson_records[0]["metadata"]["memory_type"], "hypothesis_update")
        self.assertEqual(
            lesson_records[0]["metadata"]["retrieval_keys"],
            ["local_sum_shard_pack", "H1_static_maskless_single_cta", "paired_rebenchmark_measurement_unstable"],
        )
        self.assertEqual(
            lesson_records[0]["metadata"]["rebenchmark_when"],
            ["increase paired repeats before treating as supported"],
        )

    def test_record_optimization_result_normalizes_agent_memory_proposal_before_lesson_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_optimization_result(
                    "local_sum_shard_pack",
                    optimization_plan={
                        "baseline_candidate_id": "local_sum_shard_pack-c000",
                        "rollback_candidate_id": "local_sum_shard_pack-c000",
                        "primary_metric": "latency",
                    },
                    optimization_feedback={"candidate_id": "local_sum_shard_pack-c001"},
                    evaluation_payload={"task_name": "local_sum_shard_pack", "status": "success"},
                    generation_round=1,
                    parent_candidate_id="local_sum_shard_pack-c000",
                    optimization_reflection={
                        "candidate_id": "local_sum_shard_pack-c001",
                        "operator_id": "triton_static_maskless_single_cta",
                        "scope": "task_local",
                        "confidence": "medium",
                        "evidence_strength": "agent_curated_hypothesis_outcome",
                        "agent_memory_proposal": {
                            "should_remember": True,
                            "memory_kind": "noisy hypothesis note",
                            "raw_lesson": "Static maskless single CTA has weak positive signal but needs paired confirmation.",
                            "why_this_matters": "Do not discard it as useless, but do not promote it from one noisy result.",
                            "retrieval_hints": ["local_sum_shard_pack", "static_maskless_single_cta", "noise"],
                            "reuse_when": ["same task and fixed smoke shape"],
                            "avoid_when": ["promotion from one noisy paired comparison"],
                            "rebenchmark_when": ["paired gate unstable"],
                            "hypothesis_interpretation": "inconclusive_due_to_measurement_noise",
                        },
                    },
                    source="kernel_agent",
                )

            records = ExperienceStore(path=store_path).to_dict()["records"]

        lesson_records = [record for record in records if record.get("kind") == "optimization_lesson"]
        self.assertTrue(result.ok)
        self.assertEqual(result.payload["memory_write_decision"]["memory_type"], "measurement_noise")
        self.assertEqual(len(lesson_records), 1)
        self.assertEqual(
            lesson_records[0]["lesson"],
            "Static maskless single CTA has weak positive signal but needs paired confirmation.",
        )
        self.assertEqual(lesson_records[0]["metadata"]["memory_type"], "measurement_noise")
        self.assertEqual(
            lesson_records[0]["metadata"]["agent_memory_proposal"]["memory_kind"],
            "noisy hypothesis note",
        )
        self.assertIn("static_maskless_single_cta", lesson_records[0]["applies_to"])

    def test_query_experience_exposes_schema_even_when_store_is_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            ExperienceStore(path=store_path).save()

            result = kernel_tools.query_experience("communication", store_path=store_path)

        self.assertTrue(result.ok)
        self.assertEqual(result.payload["successes"], [])
        self.assertEqual(result.payload["raw_attempts"], [])
        self.assertEqual(result.payload["performance_records"], [])
        self.assertEqual(result.payload["failure_analyses"], [])
        self.assertEqual(result.payload["optimizations"], [])
        self.assertEqual(result.payload["optimization_lessons"], [])
        capabilities = result.payload["experience_capabilities"]
        self.assertIn("strategy", capabilities["raw_attempt_fields"])
        self.assertIn("code_hash", capabilities["raw_attempt_fields"])
        self.assertIn("latency", capabilities["performance_fields"])
        self.assertIn("hardware_fingerprint", capabilities["performance_fields"])
        self.assertIn("broken_invariant", capabilities["failure_analysis_fields"])
        self.assertIn("likely_fix_direction", capabilities["failure_analysis_fields"])
        self.assertIn("optimization_knobs", capabilities["optimization_fields"])
        self.assertIn("bottleneck_profile", capabilities["optimization_fields"])
        self.assertIn("resource_profile", capabilities["optimization_fields"])
        self.assertIn("query_experience", capabilities["read_tools"])
        self.assertIn("record_optimization_result", capabilities["write_tools"])

    def test_query_primitive_catalog_returns_jit_catalog_payload(self):
        result = kernel_tools.query_primitive_catalog(
            task_name="scaled_interleaved_shard_pack",
            language="triton",
            primitive_ids=["layout_pack", "elementwise_compute"],
        )

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "query_primitive_catalog")
        self.assertEqual(result.payload["fusion_profile"]["fusion_stage"], "single_fused_operator")
        self.assertEqual(
            [primitive["primitive_id"] for primitive in result.payload["primitives"]],
            ["layout_pack", "elementwise_compute"],
        )

    def test_generate_candidate_rejects_external_provider_models(self):
        result = kernel_tools.generate_candidate(
            "relu",
            "inline_cuda_elementwise_kernel",
            "demo-model",
            feedback={"error_type": "compile_error"},
        )

        self.assertIsInstance(result, ToolResult)
        self.assertFalse(result.ok)
        self.assertEqual(result.stage, "generate_candidate")
        self.assertIn("LLM agent runtime", result.error)

    def test_generate_candidate_uses_llm_executor_when_model_is_llm(self):
        with patch.object(
            kernel_tools,
            "generate_candidate_with_llm",
            return_value={
                "code": "def kernel():\n    return x",
                "response_content": "def kernel():\n    return x",
                "reasoning_content": "used llm",
            },
        ) as mock_generate_with_llm:
            result = kernel_tools.generate_candidate(
                "relu",
                "inline_cuda_elementwise_kernel",
                "llm",
                feedback={"error_type": "compile_error"},
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.payload["model"], "llm")
        self.assertEqual(result.payload["code"], "def kernel():\n    return x")
        mock_generate_with_llm.assert_called_once()

    def test_evaluate_candidate_rejects_non_smoke_tier(self):
        result = kernel_tools.evaluate_candidate("relu", "print('ok')", tier="paper")

        self.assertIsInstance(result, ToolResult)
        self.assertFalse(result.ok)
        self.assertEqual(result.stage, "evaluate_candidate")
        self.assertIsNotNone(result.error)

    def test_evaluate_candidate_wraps_smoke_evaluation_result(self):
        with patch.object(
            kernel_tools,
            "evaluate_single_task",
            return_value={"task_name": "relu", "status": "success", "stage_reached": "done"},
        ) as mock_evaluate:
            result = kernel_tools.evaluate_candidate("relu", "print('ok')", tier="smoke")

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "evaluate_candidate")
        self.assertEqual(result.payload["status"], "success")
        self.assertEqual(result.payload["tier"], "smoke")
        self.assertEqual(mock_evaluate.call_count, 1)

    def test_record_result_persists_evaluation_payload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experience_store.json"
            with patch.object(kernel_tools, "STORE_PATH", store_path):
                result = kernel_tools.record_result(
                    "relu",
                    {"task_name": "relu", "status": "success", "stage_reached": "done"},
                    source="kernel_agent",
                )

            store = ExperienceStore(path=store_path)

        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "record_result")
        records = store.to_dict()["records"]
        self.assertTrue(any(record.get("task_name") == "relu" and record.get("status") == "success" for record in records))


if __name__ == "__main__":
    unittest.main()
