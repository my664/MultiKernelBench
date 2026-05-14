import json
import unittest
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import ANY, patch

from kernel_agent import cli as kernel_cli
from kernel_agent import runner as kernel_runner
from kernel_agent.candidate_store import CandidateStore
from kernel_agent.evidence_packet import build_agent_context_view, build_evidence_packet
from kernel_agent.schemas import PlanDecision, ToolResult


def _initial_agent_decision(strategy="inline_cuda_elementwise_kernel", task_name="relu", task_family="activation"):
    return {
        "next_action": "generate",
        "strategy": strategy,
        "stop": False,
        "seed_candidate_ids": [],
        "retrieve_experience": False,
        "retrieve_knowledge": False,
        "notes": [f"task_family={task_family}"],
        "round_id": 0,
        "task_context": {"task_name": task_name, "task_family": task_family},
    }


def _episode_agent_result(
    *,
    operator_id="agent_static_shape_reduce_pack",
    hypothesis_id="h_agent_static_shape",
    parent_candidate_id="relu-c000",
):
    return ToolResult(
        ok=True,
        stage="optimization_episode_agent",
        payload={
            "schema_version": "optimization_episode_agent_result_v1",
            "episode_decision": {
                "schema_version": "optimization_episode_decision_v1",
                "action": "create_operator",
                "rationale": "Let the optimization episode agent propose the operator without using the fixed catalog.",
                "confidence": "medium",
                "created_operator": {
                    "operator_id": operator_id,
                    "purpose": "Agent-proposed optimization operator.",
                    "implementation_sketch": "Use the current correct checkpoint and change only the performance path.",
                    "expected_hardware_effect": "lower latency",
                    "risk_level": "medium",
                    "operator_params": {"source": "agent_proposal"},
                },
                "selected_hypothesis": {
                    "hypothesis_id": hypothesis_id,
                    "claim": "The agent-proposed operator should reduce latency while preserving correctness.",
                    "expected_signal": "latency decreases",
                    "prune_when": ["correct but slower"],
                    "expand_when": ["stable paired improvement"],
                },
                "generator_directive": {
                    "parent_candidate_id": parent_candidate_id,
                    "safe_baseline_candidate_id": parent_candidate_id,
                    "implementation_intent": "Generate from the agent-proposed operator.",
                    "contract_requirements": ["preserve output shape"],
                    "code_change_plan": ["apply the agent-proposed performance change"],
                    "performance_hypothesis": "lower latency",
                    "correctness_risks": ["wrong shape"],
                    "avoid_repeating": [],
                    "fusion_plan": {
                        "plan_author": "agent",
                        "tile_plan": {"policy": "episode_static_tile_cut"},
                        "buffer_plan": {"policy": "episode_shared_staging"},
                        "overlap_schedule": {"policy": "episode_ag_overlap"},
                    },
                    "fusion_rationale": "The tile cluster is communication-bound, so the episode agent keeps the tile cut stable and deepens overlap.",
                    "handoff_to_generator": "Use the operator proposed by the episode agent.",
                },
                "resource_requests": [],
                "stop_reason": "",
            },
        },
    )


class KernelAgentRunnerTests(unittest.TestCase):
    def test_candidate_store_payload_exposes_tile_fusion_focus_state(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        base = store.append_candidate(code="base", generation_round=0)
        tuned = store.append_candidate(code="tuned", generation_round=1, parent_candidate_id=base["candidate_id"])
        store.attach_evaluation(
            base["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"latency": 1.0, "speedup": 1.0},
            },
        )
        store.attach_evaluation(
            tuned["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"latency": 0.8, "speedup": 1.25},
            },
        )
        tuned_record = store.get_candidate(tuned["candidate_id"])
        tuned_record["tile_graph"] = {
            "nodes": [{"tile_id": "ag_tile_0"}, {"tile_id": "gemm_tile_0"}],
            "edges": [{"kind": "producer_consumer", "src": "ag_tile_0", "dst": "gemm_tile_0"}],
        }
        tuned_record["tile_community"] = {
            "communities": [{"community_id": "comm_compute_overlap", "tile_ids": ["ag_tile_0", "gemm_tile_0"]}],
        }
        tuned_record["fusion_plan"] = {
            "tile_plan": {"cta_tile": [128, 128]},
            "buffer_plan": {"staging": "shared"},
            "overlap_schedule": {"policy": "ag_preload_then_gemm_pipeline"},
        }
        tuned_record["lesson"] = {"status": "pending"}

        payload = kernel_runner._candidate_store_payload(store, active_candidate_ids=[tuned["candidate_id"]])
        tile_fusion_state = payload["population_summary"]["tile_fusion_state"]

        self.assertEqual(tile_fusion_state["focus_candidate_id"], tuned["candidate_id"])
        self.assertEqual(tile_fusion_state["safe_baseline_candidate_id"], base["candidate_id"])
        self.assertEqual(tile_fusion_state["focus_candidate"]["lifecycle_stage"], "measurement")
        self.assertEqual(
            tile_fusion_state["focus_candidate"]["fusion_plan"]["overlap_schedule"]["policy"],
            "ag_preload_then_gemm_pipeline",
        )
        self.assertEqual(
            tile_fusion_state["target_candidates"][0]["tile_graph"]["nodes"][0]["tile_id"],
            "ag_tile_0",
        )

    def test_generator_iteration_state_tracks_same_hypothesis_previous_attempts(self):
        history = [
            {
                "candidate_id": "relu-c001",
                "parent_candidate_id": "relu-c000",
                "status": "success",
                "optimization_hypothesis": {
                    "selected_hypothesis_id": "h_static_offsets",
                    "selected_hypothesis": {"hypothesis_id": "h_static_offsets"},
                },
                "search_hypothesis_outcome": {
                    "hypothesis_id": "h_static_offsets",
                    "outcome": "rejected",
                    "reason": "correct_but_not_faster_than_safe_baseline",
                    "relative_speedup": 0.92,
                },
                "optimization_feedback": {
                    "correctness_passed": True,
                    "accepted": False,
                    "improved": False,
                    "candidate_metric": 1.2,
                    "baseline_metric": 1.0,
                    "rejection_reason": "performance_not_improved",
                },
                "input_feedback": {
                    "generator_thought_action": {
                        "action": {
                            "implementation_intent": "Try static offsets.",
                            "local_iteration_decision": {
                                "continuation_mode": "first_attempt",
                            },
                        }
                    },
                    "generator_plan": {"implementation_intent": "Use static offsets."},
                },
                "basic_perception": {
                    "status": "success",
                    "agent_summary": "correct but slower",
                    "performance_summary": {"latency": 1.2},
                },
            },
            {
                "candidate_id": "relu-c999",
                "search_hypothesis_outcome": {
                    "hypothesis_id": "other",
                    "outcome": "supported",
                },
            },
        ]
        feedback = {
            "optimization_hypothesis": {
                "selected_hypothesis_id": "h_static_offsets",
                "selected_hypothesis": {"hypothesis_id": "h_static_offsets"},
            },
            "evidence_packet": {"agent_trace": {}},
        }

        updated = kernel_runner._attach_generator_iteration_state(feedback, history)

        state = updated["generator_iteration_state"]
        self.assertEqual(state["schema_version"], "generator_iteration_state_v1")
        self.assertEqual(state["hypothesis_id"], "h_static_offsets")
        self.assertEqual(state["attempt_index"], 2)
        self.assertEqual(state["previous_attempts"][0]["candidate_id"], "relu-c001")
        self.assertEqual(state["previous_attempts"][0]["outcome"], "rejected")
        self.assertEqual(
            updated["evidence_packet"]["agent_trace"]["generator_iteration_state"]["latest_attempt"]["reason"],
            "correct_but_not_faster_than_safe_baseline",
        )

    def test_population_exclusion_guard_rewrites_bad_promotion_evidence_continuation_parent(self):
        safe_candidate_id = "local_sum_shard_pack-c000"
        bad_candidate_id = "local_sum_shard_pack-c029"
        decision = {
            "next_action": "optimize",
            "seed_candidate_ids": [bad_candidate_id],
            "target_candidate_ids": [bad_candidate_id],
            "optimization_plan": {
                "baseline_candidate_id": bad_candidate_id,
                "rollback_candidate_id": bad_candidate_id,
            },
            "operator_application": {
                "parent_candidate_id": bad_candidate_id,
                "baseline_candidate_id": bad_candidate_id,
                "target_candidate_ids": [bad_candidate_id],
            },
        }
        population_update = {
            "seed_candidate_ids": [safe_candidate_id, bad_candidate_id],
            "lineage_state": {
                "best_to_continue_candidate_id": safe_candidate_id,
                "candidates": {
                    safe_candidate_id: {
                        "lineage_state": "active_frontier",
                        "promotion_evidence_state": "baseline_claim_ready",
                    },
                    bad_candidate_id: {
                        "lineage_state": "promoted",
                        "promotion_evidence_state": "contradicted_by_later_rebench",
                    },
                },
            },
        }

        guarded = kernel_runner._apply_population_exclusions_to_agent_decision(decision, population_update)

        self.assertIn(bad_candidate_id, guarded["excluded_candidate_ids"])
        self.assertEqual(guarded["seed_candidate_ids"], [safe_candidate_id])
        self.assertEqual(guarded["target_candidate_ids"], [])
        self.assertEqual(guarded["optimization_plan"]["baseline_candidate_id"], safe_candidate_id)
        self.assertEqual(guarded["optimization_plan"]["rollback_candidate_id"], safe_candidate_id)
        self.assertNotIn("operator_application", guarded)
        self.assertTrue(guarded["use_episode_agent"])
        self.assertIn("promotion_evidence_guard", guarded["notes"])
        guard_trace = guarded["promotion_evidence_guard"]
        self.assertEqual(guard_trace["replacement_candidate_id"], safe_candidate_id)
        self.assertEqual(guard_trace["excluded_candidate_ids"], [bad_candidate_id])
        self.assertEqual(
            guard_trace["excluded_candidates"][bad_candidate_id]["promotion_evidence_state"],
            "contradicted_by_later_rebench",
        )
        rewritten_fields = {entry["field"]: entry for entry in guard_trace["rewrites"]}
        self.assertEqual(
            rewritten_fields["optimization_plan.baseline_candidate_id"],
            {
                "field": "optimization_plan.baseline_candidate_id",
                "from": bad_candidate_id,
                "to": safe_candidate_id,
            },
        )
        self.assertEqual(
            rewritten_fields["operator_application.parent_candidate_id"],
            {
                "field": "operator_application.parent_candidate_id",
                "from": bad_candidate_id,
                "to": safe_candidate_id,
            },
        )

    def test_runtime_state_payload_preserves_rebenchmark_history_for_lineage_ledger(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        candidate = store.append_candidate(code="class ModelNew: pass", generation_round=0)
        store.attach_evaluation(
            candidate["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"latency": 1.25, "speedup": 1.1},
            },
        )
        rebenchmark_history = [
            {
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c000",
                "summary": {"performance_claim_ready": False},
                "paired_comparison": {
                    "candidate_id": "local_sum_shard_pack-c000",
                    "stable_relative_measurement_ready": True,
                    "stable_relative_improved": True,
                },
            }
        ]

        payload = kernel_runner._build_runtime_state_payload(
            task_name="local_sum_shard_pack",
            model="demo-model",
            tier="smoke",
            language="triton",
            evolution_mode="auto",
            objective="optimize_latency",
            candidate_store=store,
            history=[],
            final_status="success",
            final_result=None,
            final_critic=None,
            final_agent_decision={},
            current_plan=PlanDecision(
                task_name="local_sum_shard_pack",
                round_id=0,
                strategy="optimize",
                must_use_native_kernel=True,
                stop=False,
            ),
            active_task_context={},
            active_agent_decision={},
            active_critic_feedback={},
            active_population_summary={},
            active_selection_summary={},
            active_feedback_base=None,
            active_repair_policy={},
            active_candidate_ids=[],
            latest_population_update={},
            pending_parent_candidate_id=None,
            pending_origin="optimize",
            latest_rollback_candidate_id=None,
            next_round_index=1,
            terminal=False,
            rebenchmark_history=rebenchmark_history,
        )

        self.assertEqual(payload["rebenchmark_history"], rebenchmark_history)
        self.assertEqual(
            payload["candidate_store"]["candidates"][0]["generated_implementation"]["generated_kernel_code"],
            "class ModelNew: pass",
        )
        self.assertEqual(payload["candidate_store"]["candidates"][0]["measurement"]["status"], "success")

    def test_candidate_store_payload_exposes_tile_fusion_population_metadata(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        first = store.append_candidate(code="first", generation_round=0)
        second = store.append_candidate(code="second", generation_round=1, parent_candidate_id=first["candidate_id"])
        store.attach_evaluation(
            second["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"latency": 0.9, "speedup": 1.2},
            },
        )

        payload = kernel_runner._candidate_store_payload(store, active_candidate_ids=[second["candidate_id"]])

        self.assertEqual(payload["population_summary"]["candidate_kinds"], {"tile_fusion_candidate": 2})
        self.assertEqual(
            payload["population_summary"]["lifecycle_stage_counts"],
            {"generated_implementation": 1, "measurement": 1},
        )
        self.assertEqual(payload["population_summary"]["active_candidate_ids"], [second["candidate_id"]])
        self.assertEqual(payload["population_summary"]["tile_fusion_state"]["focus_candidate_id"], second["candidate_id"])
        self.assertEqual(
            payload["population_summary"]["tile_fusion_state"]["safe_baseline_candidate_id"],
            second["candidate_id"],
        )

    def test_agent_context_view_surfaces_tile_fusion_state_for_planner_generator_and_critic(self):
        tile_fusion_state = {
            "schema_version": "tile_fusion_agent_state_v1",
            "focus_candidate_id": "local_sum_shard_pack-c001",
            "safe_baseline_candidate_id": "local_sum_shard_pack-c000",
            "target_candidate_ids": ["local_sum_shard_pack-c001"],
            "active_candidate_ids": ["local_sum_shard_pack-c001"],
            "lifecycle_stage_counts": {"generated_implementation": 1, "measurement": 1},
            "focus_candidate": {
                "candidate_id": "local_sum_shard_pack-c001",
                "candidate_kind": "tile_fusion_candidate",
                "lifecycle_stage": "measurement",
                "tile_graph": {"nodes": [{"tile_id": "ag_tile_0"}, {"tile_id": "gemm_tile_0"}]},
                "tile_community": {"communities": [{"community_id": "overlap_cluster"}]},
                "fusion_plan": {"overlap_schedule": {"policy": "ag_preload_then_gemm_pipeline"}},
                "generated_implementation": {"generated_kernel_code": "def kernel(): pass"},
                "measurement": {"status": "success"},
                "lesson": {"next_focus": "reduce_shared_memory_pressure"},
            },
            "safe_baseline_candidate": {
                "candidate_id": "local_sum_shard_pack-c000",
                "lifecycle_stage": "measurement",
            },
            "target_candidates": [
                {
                    "candidate_id": "local_sum_shard_pack-c001",
                    "fusion_plan": {"overlap_schedule": {"policy": "ag_preload_then_gemm_pipeline"}},
                }
            ],
        }
        evidence_packet = build_evidence_packet(
            task_context={"task_name": "local_sum_shard_pack", "task_family": "communication", "language": "triton", "tier": "smoke"},
            candidate_summary={"best_candidate_id": "local_sum_shard_pack-c001"},
            population_summary={"best_correct_candidate_id": "local_sum_shard_pack-c000"},
            selection_summary={"seed_candidate_ids": ["local_sum_shard_pack-c001"]},
            tile_fusion_state=tile_fusion_state,
            agent_decision={"next_action": "optimize", "seed_candidate_ids": ["local_sum_shard_pack-c001"]},
        )

        planner_view = build_agent_context_view("planner", evidence_packet=evidence_packet)
        generator_view = build_agent_context_view("generator", evidence_packet=evidence_packet)
        critic_view = build_agent_context_view("critic", evidence_packet=evidence_packet)

        self.assertEqual(
            planner_view["role_view"]["planner"]["tile_fusion_state"]["focus_candidate"]["tile_graph"]["nodes"][0]["tile_id"],
            "ag_tile_0",
        )
        self.assertEqual(
            generator_view["role_view"]["generator"]["tile_fusion_state"]["focus_candidate"]["fusion_plan"]["overlap_schedule"]["policy"],
            "ag_preload_then_gemm_pipeline",
        )
        self.assertEqual(
            critic_view["role_view"]["critic"]["tile_fusion_state"]["focus_candidate"]["measurement"]["status"],
            "success",
        )
        self.assertEqual(
            planner_view["must_read"]["tile_fusion_focus"]["focus_candidate_id"],
            "local_sum_shard_pack-c001",
        )

    def test_cli_smoke_calls_run_task_and_prints_json(self):
        stdout = StringIO()
        summary = {
            "task_name": "relu",
            "model": "demo-model",
            "tier": "smoke",
            "final_status": "success",
            "round_count": 1,
            "history": [],
            "final_result": {"status": "success"},
        }

        with patch.object(kernel_cli, "run_task", return_value=summary) as mock_run_task, redirect_stdout(stdout):
            exit_code = kernel_cli.main(["smoke", "--task", "relu", "--model", "demo-model", "--max-rounds", "3"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), summary)
        mock_run_task.assert_called_once_with(
            "relu",
            "demo-model",
            max_rounds=3,
            tier="smoke",
            evolution_mode="auto",
            objective="train_until_correct",
            run_state_path=None,
            resume=False,
        )

    def test_run_task_stops_after_single_success_round_when_objective_is_train_until_correct(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "relu", "strategy": "inline_cuda_elementwise_kernel", "code": "print('ok')"},
            ),
        ) as mock_generate, patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done"},
            ),
        ) as mock_evaluate, patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": "relu", "status": "success"},
            ),
        ) as mock_record, patch.object(
            kernel_runner,
            "record_attempt_result",
            return_value=ToolResult(
                ok=True,
                stage="record_attempt_result",
                payload={"record": {"kind": "raw_attempt", "candidate_id": "relu-c000"}},
            ),
        ) as mock_record_attempt, patch.object(kernel_runner, "plan_next_round") as mock_repair:
            with patch.object(
                kernel_runner,
                "record_performance_result",
                return_value=ToolResult(
                    ok=True,
                    stage="record_performance_result",
                    payload={"record": {"kind": "performance", "candidate_id": "relu-c000"}},
                ),
            ) as mock_record_performance:
                summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke", objective="train_until_correct")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(summary["round_count"], 1)
        self.assertEqual(summary["history"][0]["status"], "success")
        self.assertEqual(summary["best_correct_candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(mock_generate.call_count, 1)
        self.assertEqual(mock_evaluate.call_count, 1)
        self.assertEqual(mock_record.call_count, 1)
        self.assertEqual(mock_record.call_args.args[0], "relu")
        self.assertEqual(mock_record.call_args.kwargs["candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(mock_record.call_args.kwargs["generation_round"], 0)
        self.assertIsNone(mock_record.call_args.kwargs["parent_candidate_id"])
        self.assertIsNone(mock_record.call_args.kwargs["baseline_candidate_id"])
        mock_record_attempt.assert_called_once()
        mock_record_performance.assert_called_once()
        self.assertEqual(mock_record_attempt.call_args.args[0], "relu")
        self.assertEqual(mock_record_attempt.call_args.kwargs["candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(mock_record_attempt.call_args.kwargs["generation_round"], 0)
        self.assertEqual(mock_record_attempt.call_args.kwargs["strategy"], "inline_cuda_elementwise_kernel")
        self.assertEqual(mock_record_attempt.call_args.kwargs["next_action"], "generate")
        self.assertEqual(mock_record_attempt.call_args.kwargs["source_role"], "generator")
        self.assertEqual(mock_record_attempt.call_args.kwargs["evaluation_payload"]["status"], "success")
        self.assertIn("raw_attempt_record", summary["history"][0])
        self.assertEqual(mock_record_performance.call_args.args[0], "relu")
        self.assertEqual(mock_record_performance.call_args.kwargs["candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(mock_record_performance.call_args.kwargs["generation_round"], 0)
        self.assertEqual(mock_record_performance.call_args.kwargs["evaluation_payload"]["status"], "success")
        self.assertIn("performance_record", summary["history"][0])
        self.assertEqual(summary["agent_decision"]["next_action"], "generate")
        self.assertEqual(summary["objective"], "train_until_correct")
        mock_repair.assert_not_called()

    def test_run_task_passes_model_into_critic_analysis(self):
        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "relu", "strategy": "inline_cuda_elementwise_kernel", "code": "print('ok')"},
            ),
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done"},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={
                "task_name": "relu",
                "status": "success",
                "error_type": None,
                "next_action": "rewrite",
                "next_action_reason": "optimize",
                "recommended_action": "optimize_from_candidate",
                "recommended_strategy": None,
                "next_actions": [],
                "should_repair": False,
                "should_query_knowledge": False,
                "should_query_experience": False,
                "should_retrieve_knowledge": False,
                "should_retrieve_experience": False,
                "should_switch_strategy": True,
                "should_switch_island": False,
                "target_candidate_ids": [],
                "root_cause_hypotheses": [],
                "analysis_notes": [],
                "severity": "success",
                "failure_stage": "evaluate_candidate",
                "candidate_summary": {},
            },
        ) as mock_analyze:
            kernel_runner.run_task("relu", "llm", max_rounds=1, tier="smoke")

        self.assertEqual(mock_analyze.call_args.kwargs["model"], "llm")

    def test_run_task_passes_model_into_next_round_planner(self):
        planner_decision = {
            "next_action": "stop",
            "strategy": None,
            "stop": True,
            "seed_candidate_ids": [],
            "retrieve_experience": False,
            "retrieve_knowledge": False,
            "notes": [],
            "round_id": 1,
            "task_context": {"stage": "repair_context"},
            "population_summary": {},
            "repair_policy": None,
            "rollback_candidate_id": None,
            "resource_requests": [],
            "agent_role": {"role": "planner", "backend": "llm", "status": "invoked"},
        }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "relu", "strategy": "inline_cuda_elementwise_kernel", "code": "print('ok')"},
            ),
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "compile_failed", "failure_summary": {"error_type": "compile_error"}},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "compile_failed"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "repair", "error_type": "compile_error", "target_candidate_ids": ["relu-c000"]},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value=planner_decision,
        ) as mock_plan_next_round:
            kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(mock_plan_next_round.call_args.kwargs["model"], "llm")

    def test_run_task_records_agent_role_statuses_for_loop(self):
        planner_decision = {
            "next_action": "stop",
            "strategy": None,
            "stop": True,
            "seed_candidate_ids": [],
            "retrieve_experience": False,
            "retrieve_knowledge": False,
            "resource_requests": [],
            "notes": ["stop"],
            "round_id": 1,
            "task_context": {"stage": "repair_context"},
            "population_summary": {},
            "repair_policy": None,
            "rollback_candidate_id": None,
            "agent_role": {"role": "planner", "backend": "llm", "status": "invoked"},
        }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={
                    "task_name": "relu",
                    "strategy": "inline_cuda_elementwise_kernel",
                    "code": "print('ok')",
                    "agent_role": {"role": "generator", "backend": "llm", "status": "invoked"},
                },
            ),
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "compile_failed", "failure_summary": {"error_type": "compile_error"}},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "compile_failed"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={
                "task_name": "relu",
                "status": "compile_failed",
                "error_type": "compile_error",
                "next_action": "repair",
                "target_candidate_ids": ["relu-c000"],
                "agent_role": {"role": "critic", "backend": "llm", "status": "invoked"},
            },
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value=planner_decision,
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=1, tier="smoke", objective="train_then_optimize")

        roles = summary["history"][0]["agent_roles"]
        self.assertEqual(roles["generator"]["status"], "invoked")
        self.assertEqual(roles["critic"]["status"], "invoked")
        self.assertEqual(roles["planner"]["status"], "invoked")
        self.assertEqual(summary["history"][0]["next_loop"]["order"], ["critic", "planner", "resource_requests", "generator", "bench"])

    def test_run_task_persists_run_state_to_disk(self):
        with TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "relu_run_state.json"

            with patch.object(
                kernel_runner,
                "plan_initial_round",
                return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
            ), patch.object(
                kernel_runner,
                "generate_candidate",
                return_value=ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": "relu", "strategy": "inline_cuda_elementwise_kernel", "code": "print('ok')"},
                ),
            ), patch.object(
                kernel_runner,
                "evaluate_candidate",
                return_value=ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={"task_name": "relu", "status": "compile_failed", "failure_summary": {"error_type": "compile_error"}},
                ),
            ), patch.object(
                kernel_runner,
                "record_result",
                return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "compile_failed"}),
            ), patch.object(
                kernel_runner,
                "analyze_round_outcome",
                return_value={"next_action": "repair", "error_type": "compile_error", "target_candidate_ids": ["relu-c000"]},
            ), patch.object(
                kernel_runner,
                "plan_next_round",
                return_value={
                    "next_action": "stop",
                    "strategy": None,
                    "stop": True,
                    "seed_candidate_ids": [],
                    "retrieve_experience": False,
                    "retrieve_knowledge": False,
                    "resource_requests": [],
                    "repair_policy": None,
                },
            ):
                summary = kernel_runner.run_task(
                    "relu",
                    "llm",
                    max_rounds=1,
                    tier="smoke",
                    run_state_path=str(state_path),
                )
            self.assertEqual(summary["final_status"], "compile_failed")
            self.assertTrue(state_path.exists())
            state_payload = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state_payload["task_name"], "relu")
            self.assertEqual(state_payload["model"], "llm")
            self.assertEqual(state_payload["history"][-1]["status"], "compile_failed")
            self.assertEqual(state_payload["candidate_store"]["task_name"], "relu")
            self.assertEqual(state_payload["candidate_store"]["candidates"][0]["candidate_id"], "relu-c000")
            self.assertEqual(
                state_payload["candidate_store"]["candidates"][0]["candidate_kind"],
                "tile_fusion_candidate",
            )
            self.assertEqual(
                state_payload["candidate_store"]["candidates"][0]["generated_implementation"]["generated_kernel_code"],
                "print('ok')",
            )
            self.assertEqual(
                state_payload["candidate_store"]["candidates"][0]["measurement"]["status"],
                "compile_failed",
            )
            self.assertEqual(
                state_payload["active_population_summary"]["candidate_kinds"],
                {"tile_fusion_candidate": 1},
            )

    def test_run_task_can_resume_from_persisted_run_state(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append((task_name, strategy, feedback))
            code = "print('initial')" if len(generate_calls) == 1 else "print('repair')"
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": code},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if code == "print('initial')":
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={"task_name": task_name, "status": "compile_failed", "failure_summary": {"error_type": "compile_error"}},
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        with TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "relu_resume_state.json"
            with patch.object(
                kernel_runner,
                "plan_initial_round",
                return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
            ), patch.object(
                kernel_runner, "generate_candidate", side_effect=fake_generate), patch.object(
                kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
            ), patch.object(
                kernel_runner,
                "record_result",
                side_effect=[
                    ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "compile_failed"}),
                    ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
                ],
            ), patch.object(
                kernel_runner,
                "analyze_round_outcome",
                side_effect=[
                    {"next_action": "repair", "error_type": "compile_error", "target_candidate_ids": ["relu-c000"]},
                    {"next_action": "optimize", "error_type": None, "target_candidate_ids": ["relu-c001"]},
                ],
            ), patch.object(
                kernel_runner,
                "plan_next_round",
                return_value={
                    "next_action": "repair",
                    "strategy": "repair_compile_native_cuda",
                    "stop": False,
                    "seed_candidate_ids": ["relu-c000"],
                    "retrieve_experience": False,
                    "retrieve_knowledge": False,
                    "resource_requests": [],
                    "repair_policy": {"target_candidate_ids": ["relu-c000"]},
                },
            ), patch.object(
                kernel_runner,
                "run_memory_reading_session",
                return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
            ), patch.object(
                kernel_runner,
                "run_generator_plan_agent",
                return_value=ToolResult(ok=False, stage="generator_plan_agent", error="skip generator plan in resume test"),
            ):
                first_summary = kernel_runner.run_task(
                    "relu",
                    "llm",
                    max_rounds=1,
                    tier="smoke",
                    run_state_path=str(state_path),
                )
                resumed_summary = kernel_runner.run_task(
                    "relu",
                    "llm",
                    max_rounds=2,
                    tier="smoke",
                    run_state_path=str(state_path),
                    resume=True,
                )

        self.assertEqual(first_summary["final_status"], "compile_failed")
        self.assertEqual(resumed_summary["final_status"], "success")
        self.assertEqual(resumed_summary["round_count"], 2)
        self.assertEqual(len(generate_calls), 2)
        self.assertEqual(resumed_summary["history"][0]["status"], "compile_failed")
        self.assertEqual(resumed_summary["history"][1]["status"], "success")

    def test_run_task_plans_optimization_after_single_success_round_when_objective_is_train_then_optimize(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "relu", "strategy": "inline_cuda_elementwise_kernel", "code": "print('ok')"},
            ),
        ) as mock_generate, patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done"},
            ),
        ) as mock_evaluate, patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": "relu", "status": "success"},
            ),
        ) as mock_record, patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "inline_cuda_elementwise_kernel",
                "stop": True,
                "seed_candidate_ids": ["relu-c000"],
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "resource_requests": [],
                "notes": ["success-enters-optimization"],
                "repair_policy": {},
            },
        ) as mock_repair:
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(summary["round_count"], 1)
        self.assertEqual(summary["history"][0]["status"], "success")
        self.assertEqual(mock_generate.call_count, 1)
        self.assertEqual(mock_evaluate.call_count, 1)
        self.assertEqual(mock_record.call_count, 1)
        self.assertEqual(summary["agent_decision"]["next_action"], "optimize")
        self.assertEqual(summary["objective"], "train_then_optimize")
        mock_repair.assert_called_once()

    def test_run_task_executes_agent_retrieval_phase_before_initial_generation(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('ok')"},
            )

        initial_decision = _initial_agent_decision(
            strategy="triton_comm_layout_transform",
            task_name="transpose_last_two_dims",
            task_family="communication",
        )
        initial_decision["resource_request_notes"] = ["inspect communication priors"]
        initial_decision["resource_requests"] = [
            {
                "tool_name": "query_knowledge",
                "arguments": {
                    "task_family": "communication",
                    "language": "triton",
                    "error_type": None,
                    "limit": 2,
                    "tags": ["communication", "layout", "surprising-tag"],
                },
                "reason": "inspect communication priors",
            },
            {
                "tool_name": "query_experience",
                "arguments": {"task_family": "communication", "error_type": None, "limit": 1},
                "reason": "reuse prior layout lessons",
            },
            {
                "tool_name": "query_primitive_catalog",
                "arguments": {
                    "task_name": "transpose_last_two_dims",
                    "language": "triton",
                    "primitive_ids": ["layout_transform"],
                },
                "reason": "inspect task primitive",
            },
            {
                "tool_name": "read_reference",
                "arguments": {"task_name": "transpose_last_two_dims", "language": "triton"},
                "reason": "verify task semantics",
            },
        ]

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=initial_decision,
        ), patch.object(
            kernel_runner,
            "query_knowledge",
            return_value=ToolResult(
                ok=True,
                stage="query_knowledge",
                payload={"entries": [{"title": "layout prior"}]},
            ),
        ) as mock_query_knowledge, patch.object(
            kernel_runner,
            "query_experience",
            return_value=ToolResult(
                ok=True,
                stage="query_experience",
                payload={
                    "raw_attempts": [{"candidate_id": "comm-c000", "strategy": "triton_comm_layout_transform"}],
                    "performance_records": [{"candidate_id": "comm-c000", "latency": 2.0, "speedup": 1.1}],
                    "failure_analyses": [{"candidate_id": "comm-c001", "broken_invariant": "shard order"}],
                    "lessons": [{"lesson": "reuse shard ordering"}],
                    "successes": [],
                    "failures": [],
                    "optimizations": [{"mutation_intent": "coalesce tile load"}],
                    "optimization_lessons": [{"lesson": "coalesce only after correctness is stable"}],
                    "experience_capabilities": {"record_kinds": ["optimization", "optimization_lesson"]},
                },
            ),
        ) as mock_query_experience, patch.object(
            kernel_runner,
            "query_primitive_catalog",
            return_value=ToolResult(
                ok=True,
                stage="query_primitive_catalog",
                payload={"primitives": [{"primitive_id": "layout_transform"}]},
            ),
        ) as mock_query_primitive_catalog, patch.object(
            kernel_runner,
            "read_reference",
            return_value=ToolResult(
                ok=True,
                stage="read_reference",
                payload={"task_name": "transpose_last_two_dims", "task_source": "reference source"},
            ),
        ) as mock_read_reference, patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "transpose_last_two_dims", "status": "success", "stage_reached": "done"},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "transpose_last_two_dims", "status": "success"}),
        ):
            summary = kernel_runner.run_task("transpose_last_two_dims", "demo-model", max_rounds=1, tier="smoke", language="triton")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(mock_query_knowledge.call_count, 1)
        self.assertEqual(mock_query_experience.call_count, 1)
        self.assertEqual(mock_query_primitive_catalog.call_count, 1)
        self.assertEqual(mock_read_reference.call_count, 1)
        mock_query_knowledge.assert_called_once_with(
            task_family="communication",
            language="triton",
            error_type=None,
            limit=2,
            tags=["communication", "layout", "surprising-tag"],
        )
        mock_query_experience.assert_called_once_with(task_family="communication", error_type=None, limit=1)
        self.assertIn("retrieved_knowledge", generate_calls[0]["feedback"])
        self.assertIn("retrieved_experience", generate_calls[0]["feedback"])
        self.assertIn("retrieved_primitive_catalog", generate_calls[0]["feedback"])
        self.assertNotIn("retrieved_reference", generate_calls[0]["feedback"])
        self.assertIn("task_reference", generate_calls[0]["feedback"]["retrieved_knowledge"])
        self.assertEqual(
            generate_calls[0]["feedback"]["fusion_context"]["fusion_profile"]["fusion_stage"],
            "primitive_correctness",
        )
        self.assertIn("context_resources", generate_calls[0]["feedback"]["fusion_context"])
        self.assertIn("primitive_catalog", generate_calls[0]["feedback"]["fusion_context"]["context_resources"]["knowledge"])
        self.assertIn("manifest", generate_calls[0]["feedback"]["fusion_context"]["context_resources"]["contracts"])
        self.assertIn("contracts", generate_calls[0]["feedback"]["fusion_context"])
        self.assertIn("manifest", generate_calls[0]["feedback"]["fusion_context"]["contracts"])
        self.assertNotIn("primitive_catalog", generate_calls[0]["feedback"]["fusion_context"])
        evidence_packet = generate_calls[0]["feedback"]["evidence_packet"]
        self.assertEqual(evidence_packet["schema_version"], "generation_evidence_v1")
        self.assertEqual(evidence_packet["task"]["task_name"], "transpose_last_two_dims")
        self.assertEqual(evidence_packet["task"]["fusion_profile"]["fusion_stage"], "primitive_correctness")
        self.assertIn("manifest", evidence_packet["contracts"])
        self.assertIn("available_resources", evidence_packet["knowledge"])
        self.assertIn("primitive_catalog", evidence_packet["knowledge"]["available_resources"])
        self.assertEqual(evidence_packet["knowledge"]["retrieved"]["task_reference"]["task_source"], "reference source")
        self.assertEqual(evidence_packet["knowledge"]["retrieved"]["entries"][0]["title"], "layout prior")
        self.assertEqual(
            evidence_packet["experience"]["retrieved"]["raw_attempts"][0]["strategy"],
            "triton_comm_layout_transform",
        )
        self.assertEqual(evidence_packet["experience"]["retrieved"]["performance_records"][0]["latency"], 2.0)
        self.assertEqual(evidence_packet["experience"]["retrieved"]["failure_analyses"][0]["broken_invariant"], "shard order")
        self.assertEqual(evidence_packet["experience"]["retrieved"]["lessons"][0]["lesson"], "reuse shard ordering")
        self.assertEqual(
            evidence_packet["experience"]["retrieved"]["optimizations"][0]["mutation_intent"],
            "coalesce tile load",
        )
        self.assertEqual(
            evidence_packet["experience"]["retrieved"]["optimization_lessons"][0]["lesson"],
            "coalesce only after correctness is stable",
        )
        self.assertEqual(
            evidence_packet["experience"]["retrieved"]["experience_capabilities"]["record_kinds"],
            ["optimization", "optimization_lesson"],
        )
        self.assertEqual(evidence_packet["agent_trace"]["retrieval_plan"]["notes"], ["inspect communication priors"])
        self.assertEqual(
            generate_calls[0]["feedback"]["retrieved_primitive_catalog"]["primitives"][0]["primitive_id"],
            "layout_transform",
        )
        self.assertEqual(generate_calls[0]["feedback"]["retrieved_knowledge"]["task_reference"]["task_source"], "reference source")
        self.assertEqual(generate_calls[0]["feedback"]["retrieved_knowledge"]["entries"][0]["title"], "layout prior")
        self.assertEqual(generate_calls[0]["feedback"]["retrieved_experience"]["lessons"][0]["lesson"], "reuse shard ordering")
        self.assertEqual(summary["history"][0]["retrieval"]["stage"], "planner_resource_requests")

    def test_agent_retrieval_phase_reports_resource_execution_failures(self):
        agent_decision = _initial_agent_decision(task_name="transpose_last_two_dims", task_family="communication")
        agent_decision["resource_requests"] = [
            {
                "tool_name": "query_knowledge",
                "arguments": {"task_family": "communication", "limit": 2},
                "reason": "inspect priors",
            },
            {
                "tool_name": "unknown_resource_tool",
                "arguments": {"task_family": "communication"},
                "reason": "planner requested unsupported resource",
            },
            "malformed-request",
        ]

        with patch.object(
            kernel_runner,
            "query_knowledge",
            return_value=ToolResult(
                ok=False,
                stage="query_knowledge",
                payload={},
                error="knowledge index unavailable",
            ),
        ):
            retrieval_phase = kernel_runner._plan_and_execute_retrieval_phase(
                task_name="transpose_last_two_dims",
                model="demo-model",
                language="triton",
                task_context={"task_name": "transpose_last_two_dims", "task_family": "communication"},
                agent_decision=agent_decision,
                critic_feedback={},
                population_summary={},
                selection_summary={},
            )

        execution = retrieval_phase["resource_execution"]
        self.assertEqual(execution["schema_version"], "resource_execution_v1")
        self.assertEqual(execution["requested_count"], 3)
        self.assertEqual(execution["success_count"], 0)
        self.assertEqual(execution["failure_count"], 3)
        self.assertEqual([entry["status"] for entry in execution["entries"]], ["failed", "unknown_tool", "invalid_request"])
        self.assertEqual(execution["entries"][0]["failure_reason"], "tool_result_not_ok")
        self.assertEqual(execution["entries"][0]["error"], "knowledge index unavailable")
        self.assertEqual(execution["entries"][1]["failure_reason"], "unknown_tool")
        self.assertEqual(execution["entries"][2]["failure_reason"], "invalid_request")

    def test_agent_retrieval_phase_validates_resource_request_arguments_before_execution(self):
        agent_decision = _initial_agent_decision(task_name="transpose_last_two_dims", task_family="communication")
        agent_decision["resource_requests"] = [
            {
                "tool_name": "query_experience",
                "arguments": {"task_family": "communication", "limit": "many"},
                "reason": "bad limit type",
            },
            {
                "tool_name": "read_reference",
                "arguments": {"language": "triton"},
                "reason": "missing task name",
            },
            {
                "tool_name": "query_knowledge",
                "arguments": {"task_family": "communication", "language": "triton", "tags": "layout"},
                "reason": "bad tags type",
            },
        ]

        with patch.object(kernel_runner, "query_experience") as mock_query_experience, patch.object(
            kernel_runner,
            "read_reference",
        ) as mock_read_reference, patch.object(kernel_runner, "query_knowledge") as mock_query_knowledge:
            retrieval_phase = kernel_runner._plan_and_execute_retrieval_phase(
                task_name="transpose_last_two_dims",
                model="demo-model",
                language="triton",
                task_context={"task_name": "transpose_last_two_dims", "task_family": "communication"},
                agent_decision=agent_decision,
                critic_feedback={},
                population_summary={},
                selection_summary={},
            )

        execution = retrieval_phase["resource_execution"]
        self.assertEqual(execution["failure_count"], 3)
        self.assertEqual([entry["status"] for entry in execution["entries"]], ["schema_invalid", "schema_invalid", "schema_invalid"])
        self.assertEqual([entry["failure_reason"] for entry in execution["entries"]], ["schema_invalid", "schema_invalid", "schema_invalid"])
        self.assertIn("limit", execution["entries"][0]["error"])
        self.assertIn("task_name", execution["entries"][1]["error"])
        self.assertIn("tags", execution["entries"][2]["error"])
        mock_query_experience.assert_not_called()
        mock_read_reference.assert_not_called()
        mock_query_knowledge.assert_not_called()

    def test_planner_resource_action_loop_can_search_then_handoff(self):
        agent_decision = _initial_agent_decision(task_name="transpose_last_two_dims", task_family="communication")
        agent_decision["resource_requests"] = [
            {
                "tool_name": "query_experience",
                "arguments": {"task_family": "communication", "limit": 1},
                "reason": "compatibility fallback",
            }
        ]
        agent_actions = [
            {
                "action": "search_resource",
                "reason": "Need layout knowledge before planning.",
                "resource_question": "Which layout constraint matters?",
                "tool_name": "query_knowledge",
                "query_intent": "find layout constraints",
                "query": {"task_family": "communication", "language": "triton", "tags": ["layout"], "limit": 1},
            },
            {
                "action": "finish_search",
                "reason": "Knowledge is enough for planner.",
                "resource_question": "Which layout constraint matters?",
                "tool_name": "query_knowledge",
                "query": {"task_family": "communication", "language": "triton", "limit": 1},
                "finish_report": {
                    "resource_question": "Which layout constraint matters?",
                    "accepted_lessons": [
                        {
                            "lesson_id": "k-layout-1",
                            "claim": "Keep shard order stable before vectorizing.",
                            "why_relevant": "Current critic mentions wrong shard order.",
                            "constraint_for_next_action": "Planner should prefer correctness-preserving layout operators.",
                        }
                    ],
                    "rejected_lessons": [],
                    "recommended_direction": "Prefer a layout-safe operator before aggressive packing.",
                    "avoid_repeating": ["aggressive pack without shard-order check"],
                    "open_questions": [],
                    "next_action_hint": {"action": "optimize", "operator_preference": "layout_safe_pack"},
                    "handoff": {
                        "next_stage": "planner",
                        "ready_for_generation": False,
                        "reason": "Planner should decide next action with this constraint.",
                        "required_context": ["retrieved_knowledge"],
                    },
                },
            },
        ]

        def fake_action_backend(prompt_payload, schema, role, cwd=None):
            self.assertEqual(role, "planner_resource_agent")
            return agent_actions.pop(0)

        with patch.object(
            kernel_runner,
            "query_knowledge",
            return_value=ToolResult(
                ok=True,
                stage="query_knowledge",
                payload={
                    "entries": [
                        {
                            "title": "Shard order invariant",
                            "summary": "Do not reorder shards while packing.",
                            "task_family": "communication",
                            "language": "triton",
                            "tags": ["layout"],
                        }
                    ]
                },
            ),
        ) as mock_query_knowledge, patch.object(kernel_runner, "query_experience") as mock_query_experience:
            retrieval_phase = kernel_runner._plan_and_execute_retrieval_phase(
                task_name="transpose_last_two_dims",
                model="llm",
                language="triton",
                task_context={"task_name": "transpose_last_two_dims", "task_family": "communication"},
                agent_decision=agent_decision,
                critic_feedback={"error_type": "correctness_error", "error_message": "wrong shard order"},
                population_summary={"best_correct_candidate_id": "transpose_last_two_dims-c000"},
                selection_summary={"best_candidate_id": "transpose_last_two_dims-c000"},
                action_backend=fake_action_backend,
            )

        self.assertEqual(retrieval_phase["stage"], "planner_resource_action_loop")
        self.assertEqual(retrieval_phase["payload"]["source"], "planner.resource_action_loop")
        self.assertEqual(len(retrieval_phase["payload"]["resource_actions"]), 2)
        self.assertEqual(retrieval_phase["retrieved_knowledge"]["entries"][0]["title"], "Shard order invariant")
        self.assertEqual(
            retrieval_phase["planner_resource_report"]["recommended_direction"],
            "Prefer a layout-safe operator before aggressive packing.",
        )
        self.assertEqual(retrieval_phase["resource_execution"]["success_count"], 1)
        mock_query_knowledge.assert_called_once_with(
            task_family="communication",
            language="triton",
            error_type="correctness_error",
            tags=["layout"],
            limit=1,
        )
        mock_query_experience.assert_not_called()

    def test_optimize_path_skips_generator_preflight_and_uses_episode_agent(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('ok')"},
            )

        episode_result = _episode_agent_result(
            operator_id="agent_vectorized_probe",
            hypothesis_id="h_agent_vectorized_probe",
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
                "use_episode_agent": True,
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ) as mock_preflight, patch.object(
            kernel_runner,
            "run_optimization_episode_agent",
            return_value=episode_result,
        ) as mock_episode:
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(summary["round_count"], 2)
        mock_preflight.assert_not_called()
        mock_episode.assert_called_once()
        second_feedback = generate_calls[1]["feedback"]
        self.assertEqual(second_feedback["optimization_episode"]["action"], "create_operator")
        self.assertEqual(second_feedback["operator_application"]["operator_id"], "agent_vectorized_probe")
        self.assertEqual(summary["history"][1]["optimization_episode"]["stage"], "optimization_episode_agent")
        self.assertIsNone(summary["history"][1]["generator_preflight"])

    def test_generator_plan_agent_adds_plan_to_generation_feedback(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('planned')"},
            )

        generator_plan_result = ToolResult(
            ok=True,
            stage="generator_plan_agent",
            payload={
                "schema_version": "generator_plan_agent_result_v1",
                "generator_plan": {
                    "schema_version": "generator_plan_v1",
                    "parent_candidate_id": "relu-c000",
                    "safe_baseline_candidate_id": "relu-c000",
                    "operator_id": "vectorized_load_store",
                    "implementation_intent": "Apply vectorized load/store without changing output shape.",
                    "contract_requirements": ["preserve ModelNew", "preserve output shape"],
                    "evidence_used": ["generator_preflight_report", "operator_application"],
                    "code_change_plan": ["reuse parent interface", "change memory access pattern"],
                    "performance_hypothesis": "Reduce memory transaction overhead.",
                    "correctness_risks": ["wrong output shape"],
                    "avoid_repeating": ["wrong output shape"],
                    "fusion_plan": {
                        "tile_plan": {"vector_width": 4},
                        "overlap_schedule": {"policy": "vectorized_load_then_compute"},
                    },
                    "fusion_rationale": "This shape is memory-bound, so widen the load tile and overlap vectorized fetch with compute.",
                    "expected_effect": "lower latency",
                    "handoff_to_generator": "Generate code following this plan, then let evaluator judge.",
                    "confidence": "medium",
                },
                "agent_thought": {
                    "schema_version": "agent_thought_v1",
                    "role": "generator_plan",
                    "stage": "before_generation",
                    "observation": "Apply vectorized load/store without changing output shape.",
                    "hypothesis": "Reduce memory transaction overhead.",
                    "decision_reason": "lower latency",
                    "risk": "wrong output shape",
                    "recommended_next": "Generate code following this plan, then let evaluator judge.",
                    "confidence": 0.65,
                    "input_refs": ["evidence_packet", "operator_application"],
                    "evidence_refs": ["generator_plan"],
                    "created_by": "generator_plan_agent",
                },
            },
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
                "disable_episode_agent": True,
                "variation_operator_id": "vectorized_load_store",
                "optimization_plan": {
                    "schema_version": "optimization_plan_v1",
                    "baseline_candidate_id": "relu-c000",
                    "rollback_candidate_id": "relu-c000",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "fusion_plan": {"tile_plan": {"vector_width": 2}},
                    "acceptance_criteria": {"must_pass_correctness": True},
                },
                "operator_application": {
                    "operator_id": "vectorized_load_store",
                    "operator_params": {},
                    "parent_candidate_id": "relu-c000",
                    "baseline_candidate_id": "relu-c000",
                },
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_optimization_episode_agent",
            return_value=ToolResult(ok=False, stage="optimization_episode_agent", error="episode disabled in compatibility test"),
        ) as mock_episode, patch.object(
            kernel_runner,
            "run_optimization_explorer_agent",
            return_value=ToolResult(ok=False, stage="optimization_explorer_agent", error="skip explorer in generator-plan compatibility test"),
        ), patch.object(
            kernel_runner,
            "run_generator_plan_agent",
            return_value=generator_plan_result,
        ) as mock_plan_agent, patch.object(
            kernel_runner,
            "run_reflection_lesson_agent",
            return_value=ToolResult(ok=False, stage="reflection_lesson_agent", error="skip reflection in compatibility test"),
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(summary["round_count"], 2)
        mock_episode.assert_not_called()
        mock_plan_agent.assert_called_once()
        second_feedback = generate_calls[1]["feedback"]
        self.assertEqual(second_feedback["generator_plan"]["operator_id"], "vectorized_load_store")
        self.assertEqual(
            second_feedback["generator_plan"]["fusion_plan"]["overlap_schedule"]["policy"],
            "vectorized_load_then_compute",
        )
        self.assertIn("memory-bound", second_feedback["generator_plan"]["fusion_rationale"])
        self.assertEqual(
            second_feedback["evidence_packet"]["agent_trace"]["generator_plan"]["implementation_intent"],
            "Apply vectorized load/store without changing output shape.",
        )
        self.assertEqual(summary["history"][1]["generator_plan"]["stage"], "generator_plan_agent")
        self.assertEqual(summary["history"][1]["input_feedback"]["generator_plan"]["confidence"], "medium")
        self.assertEqual(
            summary["candidate_results"][1]["fusion_plan"]["tile_plan"]["vector_width"],
            4,
        )
        thought_roles = [thought["role"] for thought in summary["history"][1]["agent_thoughts"]]
        self.assertIn("generator_plan", thought_roles)
        self.assertIn(
            "generator_plan_agent",
            [thought["created_by"] for thought in second_feedback["evidence_packet"]["agent_trace"]["thoughts"]],
        )

    def test_planner_generated_fusion_plan_persists_without_generator_override(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": deepcopy(feedback)})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('planner-fusion')"},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "communication"},
                "disable_episode_agent": True,
                "variation_operator_id": "vectorized_load_store",
                "optimization_plan": {
                    "schema_version": "optimization_plan_v1",
                    "baseline_candidate_id": "relu-c000",
                    "rollback_candidate_id": "relu-c000",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "fusion_plan": {
                        "planner_generated": True,
                        "planner_generation_source": "heuristic",
                        "tile_plan": {"target_tile_ids": ["ag_tile_0"]},
                        "buffer_plan": {"planner_policy": "double_buffer_shared_staging"},
                        "overlap_schedule": {"planner_policy": "increase_comm_compute_overlap"},
                    },
                    "acceptance_criteria": {"must_pass_correctness": True},
                },
                "operator_application": {
                    "operator_id": "vectorized_load_store",
                    "operator_params": {},
                    "parent_candidate_id": "relu-c000",
                    "baseline_candidate_id": "relu-c000",
                },
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_optimization_episode_agent",
            return_value=ToolResult(ok=False, stage="optimization_episode_agent", error="episode disabled"),
        ), patch.object(
            kernel_runner,
            "run_optimization_explorer_agent",
            return_value=ToolResult(ok=False, stage="optimization_explorer_agent", error="skip explorer"),
        ), patch.object(
            kernel_runner,
            "run_generator_plan_agent",
            return_value=ToolResult(
                ok=True,
                stage="generator_plan_agent",
                payload={
                    "generator_plan": {
                        "schema_version": "generator_plan_v1",
                        "parent_candidate_id": "relu-c000",
                        "safe_baseline_candidate_id": "relu-c000",
                        "operator_id": "vectorized_load_store",
                        "implementation_intent": "Preserve planner fusion intent.",
                        "contract_requirements": [],
                        "evidence_used": ["optimization_plan"],
                        "code_change_plan": [],
                        "performance_hypothesis": "improve overlap",
                        "correctness_risks": [],
                        "avoid_repeating": [],
                        "expected_effect": "lower latency",
                        "handoff_to_generator": "Follow planner fusion plan.",
                        "confidence": "medium",
                    }
                },
            ),
        ), patch.object(
            kernel_runner,
            "run_reflection_lesson_agent",
            return_value=ToolResult(ok=False, stage="reflection_lesson_agent", error="skip reflection"),
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        second_feedback = generate_calls[1]["feedback"]
        self.assertEqual(
            second_feedback["generator_plan"]["fusion_plan"]["overlap_schedule"]["planner_policy"],
            "increase_comm_compute_overlap",
        )
        self.assertEqual(
            summary["candidate_results"][1]["fusion_plan"]["buffer_plan"]["planner_policy"],
            "double_buffer_shared_staging",
        )

    def test_generator_uses_agent_thought_action_instead_of_harness_generated_thought(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"feedback": deepcopy(feedback)})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('thought')"},
            )

        thought_result = ToolResult(
            ok=True,
            stage="generator_thought_agent",
            payload={
                "schema_version": "generator_thought_agent_result_v1",
                "generator_thought_action": {
                    "schema_version": "generator_thought_action_v1",
                    "thought": {
                        "observation": "Agent sees a correct parent and must implement the operator carefully.",
                        "contract_understanding": "Preserve ModelNew and output shape.",
                        "operator_understanding": "Apply the episode operator literally.",
                        "evidence_used": ["operator_application", "target_contract"],
                        "implementation_hypothesis": "The requested mapping can lower latency.",
                        "uncertainty": "Benchmark will decide performance.",
                        "decision_reason": "Use the agent-owned implementation thought before code.",
                        "confidence": "medium",
                    },
                    "action": {
                        "parent_candidate_id": "relu-c000",
                        "safe_baseline_candidate_id": "relu-c000",
                        "implementation_intent": "Implement the agent thought action.",
                        "code_change_plan": ["preserve interface", "apply operator"],
                        "correctness_risks": ["wrong shape"],
                        "avoid_repeating": ["harness generated thought"],
                        "fusion_plan": {
                            "plan_author": "agent",
                            "tile_plan": {"policy": "thought_owned_tile_cut"},
                            "overlap_schedule": {"policy": "thought_owned_overlap"},
                        },
                        "fusion_rationale": "The generator keeps the tile cut stable and changes only the overlap schedule for this same hypothesis.",
                        "required_checks_before_code": ["target_contract"],
                        "handoff_to_code_generator": "Follow this thought action.",
                    },
                },
                "agent_thought": {
                    "schema_version": "agent_thought_v1",
                    "role": "generator",
                    "stage": "before_generation",
                    "observation": "Agent sees a correct parent and must implement the operator carefully.",
                    "hypothesis": "The requested mapping can lower latency.",
                    "decision_reason": "Use the agent-owned implementation thought before code.",
                    "risk": "wrong shape",
                    "recommended_next": "generate_candidate",
                    "confidence": 0.66,
                    "input_refs": ["evidence_packet"],
                    "evidence_refs": ["generator_thought_action"],
                    "created_by": "generator_thought_agent",
                },
            },
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "run_generator_thought_agent",
            return_value=thought_result,
        ) as mock_thought, patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "stop", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={"next_action": "stop", "strategy": "stop", "stop": True, "resource_requests": []},
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=1, tier="smoke")

        mock_thought.assert_called_once()
        feedback = generate_calls[0]["feedback"]
        self.assertEqual(feedback["generator_thought_action"]["action"]["implementation_intent"], "Implement the agent thought action.")
        self.assertEqual(feedback["generator_thought_action"]["action"]["fusion_plan"]["plan_author"], "agent")
        self.assertIn("changes only the overlap schedule", feedback["generator_thought_action"]["action"]["fusion_rationale"])
        self.assertEqual(
            feedback["evidence_packet"]["agent_trace"]["generator_thought_action"]["thought"]["observation"],
            "Agent sees a correct parent and must implement the operator carefully.",
        )
        self.assertEqual(summary["history"][0]["generator_thought"]["stage"], "generator_thought_agent")
        self.assertEqual(summary["history"][0]["agent_thoughts"][0]["created_by"], "generator_thought_agent")
        self.assertNotIn("Generating candidate with strategy=", summary["history"][0]["agent_thoughts"][0]["observation"])

    def test_critic_uses_agent_thought_action_instead_of_harness_generated_thought(self):
        critic_thought_result = ToolResult(
            ok=True,
            stage="critic_thought_agent",
            payload={
                "schema_version": "critic_thought_agent_result_v1",
                "critic_thought_action": {
                    "schema_version": "critic_thought_action_v1",
                    "thought": {
                        "observation": "The critic agent sees a correct but slower candidate.",
                        "failure_interpretation": "Optimization regression, not interface breakage.",
                        "root_cause_hypothesis": "The selected mapping likely added overhead.",
                        "evidence_used": ["evaluation_summary", "basic_perception"],
                        "uncertainty": "No profiler signal yet.",
                        "decision_reason": "Planner should prune this variant.",
                        "confidence": "medium",
                    },
                    "action": {
                        "error_type": "performance_regression",
                        "failure_stage": "benchmark",
                        "next_action": "optimize",
                        "repair_focus": "Change optimization hypothesis.",
                        "resource_requests": [],
                        "risk_to_next_generator": ["repeat slow mapping"],
                        "handoff_to_planner": "Try a different latency hypothesis.",
                    },
                },
                "agent_thought": {
                    "schema_version": "agent_thought_v1",
                    "role": "critic",
                    "stage": "post_evaluation",
                    "observation": "The critic agent sees a correct but slower candidate.",
                    "hypothesis": "The selected mapping likely added overhead.",
                    "decision_reason": "Planner should prune this variant.",
                    "risk": "repeat slow mapping",
                    "recommended_next": "optimize",
                    "confidence": 0.66,
                    "input_refs": ["evidence_packet"],
                    "evidence_refs": ["critic_thought_action"],
                    "created_by": "critic_thought_agent",
                },
            },
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "relu", "strategy": "inline_cuda_elementwise_kernel", "code": "print('critic')"},
            ),
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": "performance_regression", "failure_stage": "benchmark"},
        ), patch.object(
            kernel_runner,
            "run_critic_thought_agent",
            return_value=critic_thought_result,
        ) as mock_critic_thought, patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={"next_action": "stop", "strategy": "stop", "stop": True, "resource_requests": []},
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_generator_thought_agent",
            return_value=ToolResult(ok=False, stage="generator_thought_agent", error="skip generator thought"),
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=1, tier="smoke")

        mock_critic_thought.assert_called_once()
        self.assertEqual(summary["history"][0]["critic_thought"]["stage"], "critic_thought_agent")
        self.assertEqual(summary["history"][0]["critic_thought_action"]["action"]["next_action"], "optimize")
        self.assertEqual(summary["history"][0]["agent_thoughts"][0]["created_by"], "critic_thought_agent")
        self.assertNotEqual(summary["history"][0]["agent_thoughts"][0]["created_by"], "heuristic")

    def test_optimization_explorer_adds_search_hypotheses_before_generator_plan(self):
        generate_calls = []
        generator_plan_feedbacks = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('explore')"},
            )

        def fake_generator_plan(**kwargs):
            generator_plan_feedbacks.append(kwargs.get("generation_feedback"))
            return ToolResult(
                ok=True,
                stage="generator_plan_agent",
                payload={
                    "generator_plan": {
                        "parent_candidate_id": "relu-c000",
                        "safe_baseline_candidate_id": "relu-c000",
                        "operator_id": "vectorized_load_store",
                        "implementation_intent": "Use selected search hypothesis h1.",
                        "contract_requirements": ["preserve output shape"],
                        "evidence_used": ["search_hypotheses"],
                        "code_change_plan": ["implement h1"],
                        "performance_hypothesis": "Reduce memory traffic.",
                        "correctness_risks": ["wrong output shape"],
                        "avoid_repeating": [],
                        "expected_effect": "lower latency",
                        "handoff_to_generator": "Generate and let evaluator judge.",
                        "confidence": "medium",
                    },
                    "agent_thought": {
                        "schema_version": "agent_thought_v1",
                        "role": "generator_plan",
                        "stage": "before_generation",
                        "observation": "Use selected search hypothesis h1.",
                        "hypothesis": "Reduce memory traffic.",
                        "decision_reason": "lower latency",
                        "risk": "wrong output shape",
                        "recommended_next": "Generate and let evaluator judge.",
                        "confidence": 0.65,
                        "input_refs": ["search_hypotheses"],
                        "evidence_refs": ["generator_plan"],
                        "created_by": "generator_plan_agent",
                    },
                },
            )

        explorer_result = ToolResult(
            ok=True,
            stage="optimization_explorer_agent",
            payload={
                "schema_version": "optimization_explorer_agent_result_v1",
                "search_hypotheses": {
                    "schema_version": "search_hypotheses_v1",
                    "hypotheses": [
                        {
                            "hypothesis_id": "h1",
                            "claim": "Vectorized load/store may reduce memory traffic.",
                            "why": "The current candidate is correct and memory access dominates the strategy.",
                            "evidence_used": ["selection_summary", "operator_application"],
                            "proposed_experiments": ["vectorized_load_store"],
                            "expected_signal": "latency decreases while correctness holds",
                            "risks": ["wrong output shape"],
                            "prune_when": ["two failed correctness attempts"],
                            "expand_when": ["small improvement with noisy measurement"],
                            "new_operator_candidates": [
                                {
                                    "operator_id": "diagnostic_vectorized_store_probe",
                                    "is_new": True,
                                    "purpose": "Probe whether store mapping dominates latency.",
                                    "implementation_sketch": "Generate two equivalent store schedules.",
                                }
                            ],
                        }
                    ],
                    "search_policy": {
                        "next_hypothesis_id": "h1",
                        "selection_reason": "Highest evidence and low implementation risk.",
                        "exploration_mode": "directed_experiment",
                        "when_to_expand": "If h1 gives a small correct improvement.",
                        "when_to_abandon": "If repeated correctness failures occur.",
                    },
                },
                "agent_thought": {
                    "schema_version": "agent_thought_v1",
                    "role": "optimization_explorer",
                    "stage": "before_generation",
                    "observation": "Highest evidence and low implementation risk.",
                    "hypothesis": "Vectorized load/store may reduce memory traffic.",
                    "decision_reason": "The current candidate is correct and memory access dominates the strategy.",
                    "risk": "wrong output shape",
                    "recommended_next": "h1",
                    "confidence": 0.65,
                    "input_refs": ["prior_hypothesis_outcomes"],
                    "evidence_refs": ["search_hypotheses"],
                    "created_by": "optimization_explorer_agent",
                },
            },
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
                "disable_episode_agent": True,
                "variation_operator_id": "vectorized_load_store",
                "operator_application": {
                    "operator_id": "vectorized_load_store",
                    "operator_params": {},
                    "parent_candidate_id": "relu-c000",
                    "baseline_candidate_id": "relu-c000",
                },
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_optimization_explorer_agent",
            return_value=explorer_result,
        ) as mock_explorer, patch.object(
            kernel_runner,
            "run_generator_plan_agent",
            side_effect=fake_generator_plan,
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(summary["round_count"], 2)
        mock_explorer.assert_called_once()
        second_feedback = generate_calls[1]["feedback"]
        self.assertEqual(second_feedback["search_hypotheses"]["search_policy"]["next_hypothesis_id"], "h1")
        self.assertEqual(second_feedback["optimization_hypothesis"]["selected_hypothesis"]["hypothesis_id"], "h1")
        self.assertEqual(
            second_feedback["evidence_packet"]["agent_trace"]["optimization_hypothesis"]["selected_hypothesis"]["claim"],
            "Vectorized load/store may reduce memory traffic.",
        )
        self.assertEqual(
            second_feedback["evidence_packet"]["agent_trace"]["search_hypotheses"]["hypotheses"][0]["hypothesis_id"],
            "h1",
        )
        self.assertEqual(generator_plan_feedbacks[0]["search_hypotheses"]["hypotheses"][0]["claim"], "Vectorized load/store may reduce memory traffic.")
        self.assertEqual(
            generator_plan_feedbacks[0]["optimization_hypothesis"]["selected_operator_candidate"]["operator_id"],
            "diagnostic_vectorized_store_probe",
        )
        self.assertEqual(
            summary["history"][1]["optimization_hypothesis"]["selected_hypothesis"]["hypothesis_id"],
            "h1",
        )
        self.assertEqual(summary["history"][1]["optimization_explorer"]["stage"], "optimization_explorer_agent")
        thought_roles = [thought["role"] for thought in summary["history"][1]["agent_thoughts"]]
        self.assertIn("optimization_explorer", thought_roles)
        self.assertIn("generator_plan", thought_roles)

    def test_episode_agent_can_replace_old_explorer_and_generator_plan_on_optimize_path(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('episode')"},
            )

        episode_result = ToolResult(
            ok=True,
            stage="optimization_episode_agent",
            payload={
                "schema_version": "optimization_episode_agent_result_v1",
                "episode_decision": {
                    "schema_version": "optimization_episode_decision_v1",
                    "action": "create_operator",
                    "rationale": "Invent a bounded static-shape operator instead of using the fixed catalog.",
                    "confidence": "medium",
                    "created_operator": {
                        "operator_id": "agent_static_shape_reduce_pack",
                        "purpose": "Specialize fixed tiny shape.",
                        "implementation_sketch": "Use static offsets.",
                        "expected_hardware_effect": "reduce indexing overhead",
                        "risk_level": "medium",
                        "operator_params": {"program_mapping": "agent_static_shape"},
                    },
                    "selected_hypothesis": {
                        "hypothesis_id": "h_agent_static_shape",
                        "claim": "Static shape mapping reduces overhead.",
                        "expected_signal": "latency decreases",
                        "prune_when": ["correct but slower"],
                        "expand_when": ["stable paired improvement"],
                    },
                    "generator_directive": {
                        "parent_candidate_id": "relu-c000",
                        "safe_baseline_candidate_id": "relu-c000",
                        "implementation_intent": "Generate using the agent-created operator.",
                        "contract_requirements": ["preserve output shape"],
                        "code_change_plan": ["replace generic indexing"],
                        "performance_hypothesis": "less indexing overhead",
                        "correctness_risks": ["wrong shape"],
                        "avoid_repeating": ["vectorized_load_store"],
                        "fusion_plan": {
                            "plan_author": "agent",
                            "target_tile_ids": ["ag_tile_0"],
                            "tile_plan": {"policy": "static_offset_tile_cut"},
                            "buffer_plan": {"policy": "shared_staging_double_buffer"},
                            "overlap_schedule": {"policy": "ag_preload_then_compute"},
                        },
                        "fusion_rationale": "The tile cluster is tiny, so preserve the tile cut and increase overlap plus shared staging reuse.",
                        "handoff_to_generator": "Use the created operator and let evaluator judge.",
                    },
                    "resource_requests": [],
                    "stop_reason": "",
                },
                "agent_thought": {
                    "schema_version": "agent_thought_v1",
                    "role": "optimization_episode",
                    "stage": "before_generation",
                    "observation": "Invent a bounded static-shape operator instead of using the fixed catalog.",
                    "hypothesis": "Static shape mapping reduces overhead.",
                    "decision_reason": "Invent a bounded static-shape operator instead of using the fixed catalog.",
                    "risk": "wrong shape",
                    "recommended_next": "Use the created operator and let evaluator judge.",
                    "confidence": 0.65,
                    "input_refs": ["evidence_packet", "hypothesis_ledger", "operator_ledger"],
                    "evidence_refs": ["episode_decision", "selected_hypothesis"],
                    "created_by": "optimization_episode_agent",
                },
            },
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ) as mock_preflight, patch.object(
            kernel_runner,
            "run_optimization_episode_agent",
            return_value=episode_result,
        ) as mock_episode, patch.object(
            kernel_runner,
            "run_optimization_explorer_agent",
        ) as mock_explorer, patch.object(
            kernel_runner,
            "run_generator_plan_agent",
        ) as mock_plan_agent:
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        mock_episode.assert_called_once()
        mock_preflight.assert_not_called()
        mock_explorer.assert_not_called()
        mock_plan_agent.assert_not_called()
        second_feedback = generate_calls[1]["feedback"]
        self.assertEqual(second_feedback["optimization_episode"]["action"], "create_operator")
        self.assertEqual(second_feedback["recent_basic_perceptions"][0]["schema_version"], "basic_perception_v1")
        self.assertEqual(second_feedback["recent_basic_perceptions"][0]["candidate_id"], "relu-c000")
        self.assertEqual(second_feedback["operator_application"]["operator_id"], "agent_static_shape_reduce_pack")
        self.assertEqual(second_feedback["generator_plan"]["operator_id"], "agent_static_shape_reduce_pack")
        self.assertEqual(second_feedback["generator_plan"]["fusion_plan"]["plan_author"], "agent")
        self.assertIn("increase overlap", second_feedback["generator_plan"]["fusion_rationale"])
        self.assertEqual(second_feedback["search_hypotheses"]["search_policy"]["next_hypothesis_id"], "h_agent_static_shape")
        self.assertEqual(
            second_feedback["evidence_packet"]["agent_trace"]["optimization_episode"]["created_operator"]["operator_id"],
            "agent_static_shape_reduce_pack",
        )
        self.assertEqual(summary["history"][1]["optimization_episode"]["stage"], "optimization_episode_agent")
        self.assertEqual(summary["history"][1]["basic_perception"]["schema_version"], "basic_perception_v1")
        self.assertEqual(summary["history"][1]["basic_perception"]["candidate_id"], "relu-c001")
        self.assertIsNone(summary["history"][1]["optimization_explorer"])
        self.assertIsNone(summary["history"][1]["generator_plan"])
        self.assertEqual(summary["history"][1]["agent_thoughts"][0]["created_by"], "optimization_episode_agent")

    def test_episode_agent_can_search_resources_before_creating_operator(self):
        generate_calls = []
        episode_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"feedback": deepcopy(feedback)})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}')"},
            )

        search_first = ToolResult(
            ok=True,
            stage="optimization_episode_agent",
            payload={
                "schema_version": "optimization_episode_agent_result_v1",
                "episode_decision": {
                    "schema_version": "optimization_episode_decision_v1",
                    "action": "read_memory",
                    "rationale": "Need to check rejected local_sum_shard_pack operators first.",
                    "confidence": "medium",
                    "created_operator": {
                        "operator_id": "",
                        "purpose": "",
                        "implementation_sketch": "",
                        "expected_hardware_effect": "",
                        "risk_level": "medium",
                        "operator_params": {},
                    },
                    "selected_hypothesis": {
                        "hypothesis_id": "h_need_memory",
                        "claim": "Past rejected operators should constrain the next one.",
                        "expected_signal": "avoid known rejected mapping",
                        "prune_when": [],
                        "expand_when": [],
                    },
                    "generator_directive": {
                        "parent_candidate_id": "",
                        "safe_baseline_candidate_id": "",
                        "implementation_intent": "",
                        "contract_requirements": [],
                        "code_change_plan": [],
                        "performance_hypothesis": "",
                        "correctness_risks": [],
                        "avoid_repeating": [],
                        "handoff_to_generator": "",
                    },
                    "resource_requests": [
                        {
                            "tool_name": "query_experience",
                            "reason": "Find rejected operators for this task family.",
                            "arguments": {
                                "task_family": "activation",
                                "task_name": "relu",
                                "record_kinds": ["optimization_lesson"],
                                "limit": 2,
                            },
                        }
                    ],
                    "stop_reason": "",
                },
            },
        )
        create_after_search = ToolResult(
            ok=True,
            stage="optimization_episode_agent",
            payload={
                "schema_version": "optimization_episode_agent_result_v1",
                "episode_decision": {
                    "schema_version": "optimization_episode_decision_v1",
                    "action": "create_operator",
                    "rationale": "Memory says vectorized_load_store was rejected; try static mapping instead.",
                    "confidence": "medium",
                    "created_operator": {
                        "operator_id": "agent_memory_aware_static_pack",
                        "purpose": "Use memory to avoid a rejected operator family.",
                        "implementation_sketch": "Generate static offsets for the fixed benchmark shape.",
                        "expected_hardware_effect": "Lower index arithmetic without repeating vectorized_load_store.",
                        "risk_level": "medium",
                        "operator_params": {"avoid": "vectorized_load_store"},
                    },
                    "selected_hypothesis": {
                        "hypothesis_id": "h_memory_aware_static_pack",
                        "claim": "Static mapping is a better branch than rejected vectorized loads.",
                        "expected_signal": "lower paired latency",
                        "prune_when": ["paired_rebenchmark_not_improved"],
                        "expand_when": ["stable improvement"],
                    },
                    "generator_directive": {
                        "parent_candidate_id": "relu-c000",
                        "safe_baseline_candidate_id": "relu-c000",
                        "implementation_intent": "Generate from the memory-aware static-pack operator.",
                        "contract_requirements": ["preserve output shape"],
                        "code_change_plan": ["avoid vectorized_load_store", "use static output offsets"],
                        "performance_hypothesis": "less index overhead",
                        "correctness_risks": ["wrong shape"],
                        "avoid_repeating": ["vectorized_load_store"],
                        "handoff_to_generator": "Use the retrieved lesson as a hard avoid constraint.",
                    },
                    "resource_requests": [],
                    "stop_reason": "",
                },
            },
        )

        def fake_episode(**kwargs):
            episode_calls.append(deepcopy(kwargs))
            return [search_first, create_after_search][len(episode_calls) - 1]

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
                "use_episode_agent": True,
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_optimization_episode_agent",
            side_effect=fake_episode,
        ), patch.object(
            kernel_runner,
            "query_experience",
            return_value=ToolResult(
                ok=True,
                stage="query_experience",
                payload={
                    "optimization_lessons": [
                        {
                            "lesson_id": "l_reject_vectorized_load_store",
                            "claim": "vectorized_load_store was rejected by paired rebenchmark.",
                        }
                    ]
                },
            ),
        ) as mock_query_experience:
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(len(episode_calls), 2)
        mock_query_experience.assert_called_once()
        second_feedback = episode_calls[1]["generation_feedback"]
        observations = second_feedback["evidence_packet"]["agent_trace"]["optimization_episode_resource_observations"]
        self.assertEqual(observations[0]["tool_name"], "query_experience")
        self.assertEqual(observations[0]["status"], "success")
        self.assertEqual(generate_calls[1]["feedback"]["operator_application"]["operator_id"], "agent_memory_aware_static_pack")
        self.assertEqual(summary["history"][1]["optimization_episode"]["stage"], "optimization_episode_agent")

    def test_episode_agent_can_inspect_performance_before_creating_operator(self):
        generate_calls = []
        episode_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"feedback": deepcopy(feedback)})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}')"},
            )

        inspect_first = ToolResult(
            ok=True,
            stage="optimization_episode_agent",
            payload={
                "schema_version": "optimization_episode_agent_result_v1",
                "episode_decision": {
                    "schema_version": "optimization_episode_decision_v1",
                    "action": "inspect_performance",
                    "rationale": "Basic perception is not enough to choose a useful operator.",
                    "confidence": "medium",
                    "created_operator": {
                        "operator_id": "",
                        "purpose": "",
                        "implementation_sketch": "",
                        "expected_hardware_effect": "",
                        "risk_level": "medium",
                        "operator_params": {},
                    },
                    "selected_hypothesis": {
                        "hypothesis_id": "h_need_perf_observation",
                        "claim": "The next operator should be chosen after reading current performance signals.",
                        "expected_signal": "latency and relative baseline signals are available",
                        "prune_when": [],
                        "expand_when": [],
                    },
                    "generator_directive": {
                        "parent_candidate_id": "",
                        "safe_baseline_candidate_id": "",
                        "implementation_intent": "",
                        "contract_requirements": [],
                        "code_change_plan": [],
                        "performance_hypothesis": "",
                        "correctness_risks": [],
                        "avoid_repeating": [],
                        "handoff_to_generator": "",
                    },
                    "resource_requests": [
                        {
                            "tool_name": "inspect_kernel_performance",
                            "reason": "Read benchmark-derived perception before choosing the next optimization hypothesis.",
                            "arguments": {
                                "candidate_id": "relu-c000",
                                "depth": "basic",
                                "question": "Is the current correct checkpoint slower than its baseline or parent?",
                            },
                        }
                    ],
                    "stop_reason": "",
                },
            },
        )
        create_after_inspect = _episode_agent_result(
            operator_id="agent_perception_guided_static_map",
            hypothesis_id="h_perception_guided_static_map",
            parent_candidate_id="relu-c000",
        )

        def fake_episode(**kwargs):
            episode_calls.append(deepcopy(kwargs))
            return [inspect_first, create_after_inspect][len(episode_calls) - 1]

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "task_name": "relu",
                    "status": "success",
                    "stage_reached": "done",
                    "latency": 1.25,
                    "benchmark": {"latency": 1.25, "speedup": 0.8},
                },
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
                "use_episode_agent": True,
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_optimization_episode_agent",
            side_effect=fake_episode,
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(len(episode_calls), 2)
        second_feedback = episode_calls[1]["generation_feedback"]
        observations = second_feedback["evidence_packet"]["agent_trace"]["performance_observations"]
        self.assertEqual(observations[0]["payload"]["schema_version"], "kernel_performance_observation_v1")
        self.assertEqual(observations[0]["payload"]["candidate_id"], "relu-c000")
        self.assertIn("basic_perception", observations[0]["payload"]["available_signals"])
        self.assertEqual(
            second_feedback["evidence_packet"]["agent_trace"]["optimization_episode_resource_observations"][0]["tool_name"],
            "inspect_kernel_performance",
        )
        self.assertEqual(generate_calls[1]["feedback"]["operator_application"]["operator_id"], "agent_perception_guided_static_map")
        self.assertEqual(summary["history"][1]["optimization_episode"]["stage"], "optimization_episode_agent")

    def test_episode_resource_loop_can_run_third_layer_inspection_tools(self):
        decision = {
            "action": "inspect_performance",
            "resource_requests": [
                {
                    "tool_name": "inspect_runtime_environment",
                    "reason": "Need hardware context.",
                    "arguments": {"depth": "basic", "question": "what GPU/runtime is active?"},
                },
                {
                    "tool_name": "inspect_tensor_workload",
                    "reason": "Need workload size and IO.",
                    "arguments": {"task_name": "local_sum_shard_pack", "depth": "basic"},
                },
                {
                    "tool_name": "inspect_candidate_source",
                    "reason": "Need source structure.",
                    "arguments": {"candidate_id": "local_sum_shard_pack-c000", "depth": "basic"},
                },
                {
                    "tool_name": "inspect_benchmark_stability",
                    "reason": "Need measurement reliability.",
                    "arguments": {"candidate_id": "local_sum_shard_pack-c000", "depth": "basic"},
                },
            ],
        }
        manifest = {
            "task_name": "local_sum_shard_pack",
            "input_shapes": [[4, 8, 16]],
            "dtype": "float32",
            "benchmark_protocol": {"warmup": 3, "reps": 20},
            "target_contract": {
                "inputs": [{"name": "x", "shape": ["batch", "shards", "width"], "dtype": "float32"}],
                "outputs": [{"name": "out", "shape": ["shards", "batch"], "dtype": "float32"}],
            },
        }
        candidate_feedback = {
            "candidate_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _kernel(x, out, BLOCK_SIZE:tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(x + offs, mask=offs < BLOCK_SIZE, other=0.0)
    tl.store(out + offs, vals, mask=offs < BLOCK_SIZE)
""",
            "evidence_packet": {
                "contracts": {"manifest": manifest},
                "agent_trace": {
                    "basic_perception": {
                        "schema_version": "basic_perception_v1",
                        "candidate_id": "local_sum_shard_pack-c000",
                        "correctness_passed": True,
                        "metrics": {"candidate_latency": 1.25, "baseline_latency": 1.0, "speedup": 0.8},
                        "relative_to_baseline": {"available": True, "result": "slower", "latency_ratio": 1.25},
                        "bottleneck_guess": "memory_or_index_overhead_candidate",
                    },
                    "performance_profile": {
                        "metrics": {
                            "latency": 1.25,
                            "baseline_latency": 1.0,
                            "std_latency": 0.02,
                            "coefficient_of_variation": 0.016,
                        }
                    },
                },
            },
        }

        result = kernel_runner._execute_episode_resource_requests(decision, candidate_feedback)

        self.assertEqual(result["resource_execution"]["success_count"], 4)
        payloads = [observation["payload"] for observation in result["observations"]]
        self.assertEqual(payloads[0]["schema_version"], "runtime_environment_observation_v1")
        self.assertEqual(payloads[1]["schema_version"], "tensor_workload_observation_v1")
        self.assertEqual(payloads[1]["workload_summary"]["total_input_elements"], 512)
        self.assertEqual(payloads[1]["workload_summary"]["estimated_input_bytes"], 2048)
        self.assertEqual(payloads[2]["schema_version"], "candidate_source_observation_v1")
        self.assertTrue(payloads[2]["source_summary"]["uses_triton"])
        self.assertIn("tl.load", payloads[2]["source_summary"]["triton_ops"])
        self.assertEqual(payloads[3]["schema_version"], "benchmark_stability_observation_v1")
        self.assertEqual(payloads[3]["stability_summary"]["relative_to_baseline"], "slower")
        merged_feedback = kernel_runner._merge_episode_resource_into_feedback(candidate_feedback, decision, result)
        third_layer = merged_feedback["evidence_packet"]["agent_trace"]["third_layer_observations"]
        self.assertEqual(len(third_layer), 4)
        self.assertEqual(third_layer[1]["payload"]["schema_version"], "tensor_workload_observation_v1")

    def test_reflection_lesson_agent_enriches_optimization_reflection_before_recording(self):
        optimization_records = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}')"},
            )

        def fake_record_optimization_result(task_name, optimization_plan, optimization_feedback, **kwargs):
            optimization_records.append(
                {
                    "task_name": task_name,
                    "optimization_plan": optimization_plan,
                    "optimization_feedback": optimization_feedback,
                    "optimization_reflection": kwargs.get("optimization_reflection"),
                }
            )
            return ToolResult(
                ok=True,
                stage="record_optimization_result",
                payload={
                    "record": {"kind": "optimization", "candidate_id": optimization_feedback.get("candidate_id")},
                    "optimization_reflection": kwargs.get("optimization_reflection"),
                },
            )

        reflection_result = ToolResult(
            ok=True,
            stage="reflection_lesson_agent",
            payload={
                "schema_version": "reflection_lesson_agent_result_v1",
                "agent_lesson": {
                    "schema_version": "reflection_lesson_v1",
                    "lesson_status": "accepted_lesson",
                    "claim": "vectorized_load_store preserved correctness but did not beat the safe baseline.",
                    "why": "The candidate passed correctness, but measured latency was not better than the selected baseline.",
                    "scope": "task_local",
                    "confidence": "medium",
                    "evidence_strength": "single_task_local_observation",
                    "conditions": ["same task contract", "same operator family"],
                    "avoid_when": ["baseline latency is already lower"],
                    "do_next": ["try a different operator parameterization"],
                    "related_prior_lessons": [],
                    "contradicted_lessons": [],
                    "should_write_to_experience": True,
                },
            },
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="seed_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done", "latency": 2.0, "baseline_latency": 1.0},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
                "disable_episode_agent": True,
                "variation_operator_id": "vectorized_load_store",
                "operator_application": {
                    "operator_id": "vectorized_load_store",
                    "operator_params": {},
                    "parent_candidate_id": "relu-c000",
                },
                "optimization_plan": {
                    "baseline_candidate_id": "relu-c000",
                    "rollback_candidate_id": "relu-c000",
                    "primary_metric": "latency",
                    "direction": "minimize",
                },
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_optimization_explorer_agent",
            return_value=ToolResult(ok=False, stage="optimization_explorer_agent", error="skip explorer in reflection test"),
        ), patch.object(
            kernel_runner,
            "run_generator_plan_agent",
            return_value=ToolResult(ok=False, stage="generator_plan_agent", error="skip generator plan in reflection test"),
        ), patch.object(
            kernel_runner,
            "run_reflection_lesson_agent",
            return_value=reflection_result,
        ) as mock_reflection_agent, patch.object(
            kernel_runner,
            "record_optimization_result",
            side_effect=fake_record_optimization_result,
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        self.assertEqual(summary["round_count"], 2)
        mock_reflection_agent.assert_called_once()
        reflection = summary["history"][1]["optimization_reflection"]
        self.assertEqual(reflection["agent_lesson"]["lesson_status"], "accepted_lesson")
        self.assertEqual(reflection["lesson_status"], "accepted_lesson")
        self.assertIn("try a different operator parameterization", reflection["do_next"])
        self.assertEqual(optimization_records[0]["optimization_reflection"], reflection)
        self.assertEqual(summary["history"][1]["reflection_lesson_agent"]["stage"], "reflection_lesson_agent")

    def test_search_hypothesis_outcome_flows_to_reflection_and_record(self):
        optimization_records = []
        reflection_inputs = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}')"},
            )

        def fake_record_optimization_result(task_name, optimization_plan, optimization_feedback, **kwargs):
            optimization_records.append(
                {
                    "optimization_feedback": optimization_feedback,
                    "optimization_reflection": kwargs.get("optimization_reflection"),
                }
            )
            return ToolResult(
                ok=True,
                stage="record_optimization_result",
                payload={"record": {"kind": "optimization", "candidate_id": optimization_feedback.get("candidate_id")}},
            )

        def fake_reflection_lesson_agent(**kwargs):
            reflection_inputs.append(kwargs)
            return ToolResult(ok=False, stage="reflection_lesson_agent", error="skip agent in test")

        explorer_result = ToolResult(
            ok=True,
            stage="optimization_explorer_agent",
            payload={
                "schema_version": "optimization_explorer_agent_result_v1",
                "search_hypotheses": {
                    "schema_version": "search_hypotheses_v1",
                    "hypotheses": [
                        {
                            "hypothesis_id": "h1",
                            "claim": "Use vectorized store to reduce memory transactions.",
                            "why": "Latency is dominated by simple memory traffic.",
                            "evidence_used": ["performance_profile"],
                            "proposed_experiments": ["vectorized_store"],
                            "expected_signal": "latency lower than safe baseline",
                            "risks": ["shape mismatch"],
                            "prune_when": ["correct but slower"],
                            "expand_when": ["correct and faster"],
                            "new_operator_candidates": [],
                        }
                    ],
                    "search_policy": {
                        "next_hypothesis_id": "h1",
                        "selection_reason": "Low risk and measurable.",
                        "exploration_mode": "agent_defined_vectorization_probe",
                        "when_to_expand": "If faster and correct.",
                        "when_to_abandon": "If correct but slower.",
                    },
                },
            },
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="seed_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "task_name": "relu",
                    "status": "success",
                    "stage_reached": "done",
                    "correctness": {"passed": True},
                    "benchmark": {"latency": 0.8},
                },
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "success"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={"next_action": "optimize", "error_type": None},
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "optimize",
                "strategy": "optimize_latency",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
                "disable_episode_agent": True,
                "variation_operator_id": "vectorized_load_store",
                "operator_application": {
                    "operator_id": "vectorized_load_store",
                    "operator_params": {},
                    "parent_candidate_id": "relu-c000",
                    "baseline_candidate_id": "relu-c000",
                },
                "optimization_plan": {
                    "baseline_candidate_id": "relu-c000",
                    "rollback_candidate_id": "relu-c000",
                    "primary_metric": "latency",
                    "direction": "minimize",
                    "baseline_metrics": {"latency": 1.0},
                },
            },
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_preflight_resource_session",
            return_value=ToolResult(ok=True, stage="generator_preflight_resource_session", payload={}),
        ), patch.object(
            kernel_runner,
            "run_optimization_explorer_agent",
            return_value=explorer_result,
        ), patch.object(
            kernel_runner,
            "run_generator_plan_agent",
            return_value=ToolResult(ok=True, stage="generator_plan_agent", payload={"generator_plan": {}}),
        ), patch.object(
            kernel_runner,
            "run_reflection_lesson_agent",
            side_effect=fake_reflection_lesson_agent,
        ), patch.object(
            kernel_runner,
            "record_optimization_result",
            side_effect=fake_record_optimization_result,
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke", objective="train_then_optimize")

        outcome = summary["history"][1]["search_hypothesis_outcome"]
        hypothesis = summary["history"][1]["optimization_hypothesis"]
        self.assertEqual(outcome["hypothesis_id"], "h1")
        self.assertEqual(outcome["outcome"], "supported")
        self.assertTrue(outcome["expand_next"])
        self.assertEqual(outcome["optimization_hypothesis"]["selected_hypothesis_id"], "h1")
        self.assertEqual(hypothesis["selected_hypothesis_id"], "h1")
        self.assertEqual(summary["history"][1]["optimization_feedback"]["search_hypothesis_outcome"], outcome)
        self.assertEqual(summary["history"][1]["optimization_feedback"]["optimization_hypothesis"], hypothesis)
        self.assertEqual(summary["history"][1]["optimization_reflection"]["search_hypothesis_outcome"], outcome)
        self.assertEqual(summary["history"][1]["optimization_reflection"]["optimization_hypothesis"], hypothesis)
        ledger = summary["hypothesis_ledger"]
        self.assertEqual(ledger["active_hypothesis_id"], "h1")
        self.assertEqual(ledger["hypotheses"]["h1"]["status"], "supported")
        self.assertIn("expand", ledger["hypotheses"]["h1"]["next_allowed_actions"])
        self.assertEqual(summary["history"][1]["hypothesis_ledger"], ledger)
        self.assertEqual(summary["history"][1]["optimization_feedback"]["hypothesis_ledger"], ledger)
        self.assertEqual(summary["history"][1]["optimization_reflection"]["hypothesis_ledger"], ledger)
        operator_ledger = summary["operator_ledger"]
        self.assertIsNone(operator_ledger["active_operator_id"])
        self.assertNotIn("vectorized_load_store", operator_ledger["operators"])
        self.assertEqual(summary["history"][1]["operator_ledger"], operator_ledger)
        self.assertEqual(summary["history"][1]["optimization_feedback"]["operator_ledger"], operator_ledger)
        self.assertEqual(summary["history"][1]["optimization_reflection"]["operator_ledger"], operator_ledger)
        self.assertEqual(reflection_inputs[0]["heuristic_reflection"]["search_hypothesis_outcome"], outcome)
        self.assertEqual(reflection_inputs[0]["heuristic_reflection"]["optimization_hypothesis"], hypothesis)
        self.assertEqual(reflection_inputs[0]["heuristic_reflection"]["hypothesis_ledger"], ledger)
        self.assertEqual(reflection_inputs[0]["heuristic_reflection"]["operator_ledger"], operator_ledger)
        self.assertEqual(optimization_records[0]["optimization_feedback"]["search_hypothesis_outcome"], outcome)
        self.assertEqual(optimization_records[0]["optimization_feedback"]["optimization_hypothesis"], hypothesis)
        self.assertEqual(optimization_records[0]["optimization_feedback"]["hypothesis_ledger"], ledger)
        self.assertEqual(optimization_records[0]["optimization_feedback"]["operator_ledger"], operator_ledger)
        self.assertEqual(optimization_records[0]["optimization_reflection"]["search_hypothesis_outcome"], outcome)
        self.assertEqual(optimization_records[0]["optimization_reflection"]["optimization_hypothesis"], hypothesis)
        self.assertEqual(optimization_records[0]["optimization_reflection"]["hypothesis_ledger"], ledger)
        self.assertEqual(optimization_records[0]["optimization_reflection"]["operator_ledger"], operator_ledger)

    def test_run_task_shares_agent_trajectory_across_roles_and_generation_feedback(self):
        generate_calls = []
        critic_trajectories = []
        critic_packets = []
        planner_trajectories = []
        planner_packets = []
        failure_analysis_records = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={
                    "task_name": task_name,
                    "strategy": strategy,
                    "code": "print('broken')",
                    "agent_role": {"role": "generator", "backend": "llm", "status": "invoked"},
                },
            )

        def fake_critic(**kwargs):
            critic_trajectories.append(kwargs.get("agent_trajectory"))
            critic_packets.append(kwargs.get("evidence_packet"))
            return {
                "task_name": kwargs["task_name"],
                "status": kwargs["final_status"],
                "error_type": "compile_error",
                "error_message": "missing semicolon",
                "failure_stage": "evaluate_candidate",
                "next_action": "repair",
                "root_cause_hypotheses": ["syntax issue"],
                "broken_invariant": "valid CUDA syntax",
                "violated_contract": "candidate must compile",
                "likely_fix_direction": "repair generated syntax",
                "target_candidate_ids": [kwargs["candidate_id"]],
                "agent_role": {"role": "critic", "backend": "llm", "status": "invoked"},
            }

        def fake_record_failure_analysis_result(task_name, **kwargs):
            failure_analysis_records.append({"task_name": task_name, **kwargs})
            return ToolResult(
                ok=True,
                stage="record_failure_analysis_result",
                payload={"record": {"kind": "failure_analysis", "candidate_id": kwargs.get("candidate_id")}},
            )

        def fake_planner(**kwargs):
            planner_trajectories.append(kwargs.get("agent_trajectory"))
            planner_packets.append(kwargs.get("evidence_packet"))
            return {
                "next_action": "stop",
                "strategy": None,
                "stop": True,
                "seed_candidate_ids": [],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "resource_requests": [],
                "notes": [],
                "round_id": kwargs["round_id"],
                "task_context": kwargs["task_context"],
                "population_summary": kwargs["population_summary"],
                "repair_policy": None,
                "rollback_candidate_id": None,
                "agent_role": {"role": "planner", "backend": "llm", "status": "invoked"},
            }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "compile_failed", "failure_summary": {"error_type": "compile_error"}},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "compile_failed"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            side_effect=fake_critic,
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            side_effect=fake_planner,
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(
                ok=True,
                stage="memory_reading_session",
                payload={
                    "retrieved_experience": {
                        "optimization_lessons": [
                            {
                                "lesson": "Avoid repeating the same compile-risk operator without new evidence.",
                                "operator_id": "repair_compile_native_cuda",
                                "avoid_repeating": ["compile_error"],
                            }
                        ],
                        "raw_attempts": [],
                        "performance_records": [],
                        "failure_analyses": [],
                        "successes": [],
                        "failures": [],
                        "lessons": [],
                        "optimizations": [],
                    },
                    "memory_reading_report": {
                        "recommended_direction": "repair generated syntax",
                        "avoid_repeating": ["compile_error"],
                    },
                },
            ),
        ), patch.object(
            kernel_runner,
            "record_failure_analysis_result",
            side_effect=fake_record_failure_analysis_result,
        ) as mock_record_failure_analysis_result:
            summary = kernel_runner.run_task("relu", "llm", max_rounds=1, tier="smoke")

        self.assertEqual(critic_trajectories[0]["schema_version"], "agent_trajectory_v1")
        self.assertEqual(critic_trajectories[0]["loop_stage"], "critic")
        self.assertEqual(critic_packets[0]["schema_version"], "generation_evidence_v1")
        self.assertEqual(critic_packets[0]["evaluation"]["evaluation_snapshot"]["payload"]["status"], "compile_failed")
        self.assertEqual(planner_trajectories[0]["loop_stage"], "planner")
        self.assertEqual(planner_packets[0]["agent_trace"]["critic_feedback"]["next_action"], "repair")
        self.assertEqual(
            planner_packets[0]["experience"]["retrieved"]["optimization_lessons"][0]["operator_id"],
            "repair_compile_native_cuda",
        )
        self.assertNotIn("thoughts", planner_packets[0]["agent_trace"])
        self.assertEqual(planner_trajectories[0]["last_critic"]["next_action"], "repair")
        evidence_trajectory = generate_calls[0]["feedback"]["evidence_packet"]["agent_trace"]["trajectory"]
        self.assertEqual(evidence_trajectory["loop_stage"], "generator")
        self.assertNotIn("thoughts", generate_calls[0]["feedback"]["evidence_packet"]["agent_trace"])
        self.assertEqual(evidence_trajectory["current_goal"], "produce_first_correct_candidate")
        self.assertEqual(generate_calls[0]["feedback"]["variation_operator_id"], "generate_initial_candidate")
        self.assertEqual(generate_calls[0]["feedback"]["operator_application"]["operator_id"], "generate_initial_candidate")
        self.assertEqual(generate_calls[0]["feedback"]["evidence_packet"]["agent_trace"]["variation_operator_id"], "generate_initial_candidate")
        self.assertEqual(summary["history"][0]["candidate_plan"]["operator_application"]["operator_id"], "generate_initial_candidate")
        self.assertEqual(summary["history"][0]["agent_trajectory"]["loop_stage"], "critic")
        self.assertEqual(len(failure_analysis_records), 1)
        self.assertEqual(failure_analysis_records[0]["candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(failure_analysis_records[0]["status"], "compile_failed")
        self.assertEqual(failure_analysis_records[0]["critic_feedback"]["broken_invariant"], "valid CUDA syntax")
        self.assertIn("failure_analysis_record", summary["history"][0])
        mock_record_failure_analysis_result.assert_called_once()

    def test_run_task_supports_multi_candidate_expansion_with_single_round_selection(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if "variant_a" in code:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {"error_type": "compile_error", "error_message": "bad launch"},
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "task_name": task_name,
                    "status": "success",
                    "stage_reached": "done",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": 1.2, "latency": 3.0},
                },
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value={
                **_initial_agent_decision(strategy="triton_comm_layout_transform", task_name="transpose_last_two_dims", task_family="communication"),
                "expansion_factor": 2,
                "candidate_strategies": ["variant_a", "variant_b"],
            },
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            side_effect=fake_evaluate,
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ):
            summary = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=1,
                tier="smoke",
                language="triton",
                evolution_mode="island_optimize",
            )

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(summary["round_count"], 1)
        self.assertEqual(len(summary["history"]), 2)
        self.assertEqual(summary["history"][0]["round"], 0)
        self.assertEqual(summary["history"][1]["round"], 0)
        self.assertEqual(summary["population_summary"]["total_candidates"], 2)
        self.assertEqual(summary["selection_summary"]["best_candidate_id"], summary["history"][1]["candidate_id"])
        self.assertEqual(generate_calls[0]["strategy"], "variant_a")
        self.assertEqual(generate_calls[1]["strategy"], "variant_b")

    def test_run_task_uses_best_candidate_from_batch_for_next_round_selection(self):
        generate_calls = []
        captured_selection_summary = {}

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}-{len(generate_calls)}')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) <= 2:
                if "variant_a" in code:
                    return ToolResult(
                        ok=True,
                        stage="evaluate_candidate",
                        payload={
                            "task_name": task_name,
                            "status": "compile_failed",
                            "failure_summary": {"error_type": "compile_error", "error_message": "bad launch"},
                        },
                    )
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "correctness_failed",
                        "failure_summary": {"error_type": "correctness_error", "error_message": "wrong answer"},
                        "correctness": {"passed": False},
                        "compiled": True,
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        def fake_plan_next_round(**kwargs):
            captured_selection_summary.update(kwargs["selection_summary"])
            return {
                "next_action": "repair",
                "strategy": "repair_compile_triton_comm",
                "stop": False,
                "seed_candidate_ids": [kwargs["selection_summary"]["best_candidate_id"]],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "repair_policy": {
                    "mode": "local_patch",
                    "operator": "repair_compile_triton_comm",
                    "target_candidate_ids": [kwargs["selection_summary"]["best_candidate_id"]],
                    "feedback_mode": "reuse_failure_feedback",
                    "lineage_action": "continue_lineage",
                },
                "notes": ["batch-selection"],
            }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value={
                **_initial_agent_decision(strategy="triton_comm_layout_transform", task_name="transpose_last_two_dims", task_family="communication"),
                "expansion_factor": 2,
                "candidate_strategies": ["variant_a", "variant_b"],
            },
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            side_effect=fake_plan_next_round,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            side_effect=fake_evaluate,
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ):
            summary = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=2,
                tier="smoke",
                language="triton",
                evolution_mode="island_optimize",
            )

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(summary["round_count"], 2)
        self.assertEqual(captured_selection_summary["best_candidate_id"], summary["history"][1]["candidate_id"])

    def test_run_task_population_update_tracks_active_and_archived_candidates(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if "variant_a" in code:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {"error_type": "compile_error", "error_message": "bad launch"},
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "task_name": task_name,
                    "status": "success",
                    "stage_reached": "done",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": 1.2, "latency": 3.0},
                },
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value={
                **_initial_agent_decision(strategy="triton_comm_layout_transform", task_name="transpose_last_two_dims", task_family="communication"),
                "expansion_factor": 2,
                "candidate_strategies": ["variant_a", "variant_b"],
                "survivor_limit": 1,
            },
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            side_effect=fake_evaluate,
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ):
            summary = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=1,
                tier="smoke",
                language="triton",
                evolution_mode="island_optimize",
            )

        self.assertEqual(summary["population_summary"]["active_population_size"], 1)
        self.assertEqual(summary["population_summary"]["active_candidate_ids"], [summary["history"][1]["candidate_id"]])
        self.assertEqual(summary["population_summary"]["archived_candidate_ids"], [summary["history"][0]["candidate_id"]])

    def test_run_task_excludes_hardened_gate_rejected_continuation_candidate_from_population(self):
        with TemporaryDirectory() as tmpdir:
            run_state_path = Path(tmpdir) / "run_state.json"
            store = CandidateStore(
                task_name="local_sum_shard_pack",
                language="triton",
                task_family="communication",
            )
            safe_parent = store.append_candidate(code="safe", generation_round=0, strategy="safe_parent")
            failed_a = store.append_candidate(
                code="failed-a",
                generation_round=1,
                parent_candidate_id=safe_parent["candidate_id"],
                origin="optimize",
                strategy="failed_a",
            )
            failed_b = store.append_candidate(
                code="failed-b",
                generation_round=2,
                parent_candidate_id=safe_parent["candidate_id"],
                origin="optimize",
                strategy="failed_b",
            )
            rejected_correct = store.append_candidate(
                code="correct-but-hardened-rejected",
                generation_round=3,
                parent_candidate_id=safe_parent["candidate_id"],
                origin="optimize",
                strategy="short_measurement_relative_improved",
            )
            store.attach_evaluation(
                safe_parent["candidate_id"],
                {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": 0.7, "latency": 0.042},
                },
            )
            store.attach_evaluation(
                failed_a["candidate_id"],
                {"status": "compile_failed", "failure_summary": {"error_type": "compile_error"}},
            )
            store.attach_evaluation(
                failed_b["candidate_id"],
                {
                    "status": "correctness_failed",
                    "compiled": True,
                    "correctness": {"passed": False},
                    "failure_summary": {"error_type": "correctness_error"},
                },
            )
            store.attach_evaluation(
                rejected_correct["candidate_id"],
                {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": 0.9, "latency": 0.039},
                },
            )
            continuation_policy = {
                "schema_version": "task_optimizer_continuation_policy_v1",
                "best_correct_candidate_id": rejected_correct["candidate_id"],
                "continuation_candidate_id": safe_parent["candidate_id"],
                "reason": "paired_relative_improvement_rejected",
                "paired_comparison": {
                    "parent_candidate_id": safe_parent["candidate_id"],
                    "candidate_id": rejected_correct["candidate_id"],
                    "stable_relative_measurement_ready": True,
                    "stable_relative_improved": False,
                },
            }
            active_agent_decision = {
                "next_action": "optimize",
                "strategy": "continue from safe parent",
                "seed_candidate_ids": [safe_parent["candidate_id"]],
                "rollback_candidate_id": safe_parent["candidate_id"],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "resource_requests": [],
                "task_family": "communication",
                "language": "triton",
                "continuation_policy": continuation_policy,
                "optimization_plan": {
                    "objective": "optimize_latency",
                    "baseline_candidate_id": safe_parent["candidate_id"],
                    "rollback_candidate_id": safe_parent["candidate_id"],
                    "continuation_policy": continuation_policy,
                },
                "agent_thoughts": [
                    {
                        "schema_version": "agent_thought_v1",
                        "role": "rollback_memory",
                        "stage": "before_generation",
                        "observation": "Continue code from safe parent and use rejected candidate memory.",
                        "hypothesis": "rollback resets code state, not memory state",
                        "decision_reason": "avoid repeating rejected descendant operator",
                        "risk": "may repeat failed operator",
                        "recommended_next": "switch_operator",
                        "confidence": 0.75,
                        "input_refs": ["optimization_plan.rollback_surviving_memory"],
                        "evidence_refs": ["latest_rebenchmark"],
                        "created_by": "heuristic",
                    }
                ],
            }
            run_state_path.write_text(
                json.dumps(
                    {
                        "task_name": "local_sum_shard_pack",
                        "model": "demo-model",
                        "tier": "smoke",
                        "language": "triton",
                        "evolution_mode": "auto",
                        "objective": "optimize_latency",
                        "candidate_store": store.to_state(),
                        "history": [
                            {"round": 0, "candidate_id": safe_parent["candidate_id"], "status": "success"},
                            {"round": 1, "candidate_id": failed_a["candidate_id"], "status": "compile_failed"},
                            {"round": 2, "candidate_id": failed_b["candidate_id"], "status": "correctness_failed"},
                            {"round": 3, "candidate_id": rejected_correct["candidate_id"], "status": "success"},
                        ],
                        "final_status": "success",
                        "final_result": {"status": "success"},
                        "critic_feedback": {},
                        "agent_decision": active_agent_decision,
                        "current_plan": {
                            "task_name": "local_sum_shard_pack",
                            "round_id": 4,
                            "strategy": "continue from safe parent",
                            "must_use_native_kernel": True,
                            "stop": False,
                            "notes": [],
                        },
                        "active_task_context": {"task_name": "local_sum_shard_pack", "task_family": "communication"},
                        "active_agent_decision": active_agent_decision,
                        "active_critic_feedback": {},
                        "active_population_summary": {
                            "has_correct_candidate": True,
                            "best_correct_candidate_id": safe_parent["candidate_id"],
                        },
                        "active_selection_summary": {
                            "best_candidate_id": safe_parent["candidate_id"],
                            "seed_candidate_ids": [safe_parent["candidate_id"]],
                        },
                        "active_feedback_base": None,
                        "active_repair_policy": {},
                        "active_candidate_ids": [safe_parent["candidate_id"]],
                        "population_update": {"excluded_candidate_ids": [failed_b["candidate_id"]]},
                        "pending_parent_candidate_id": safe_parent["candidate_id"],
                        "pending_origin": "optimize",
                        "latest_rollback_candidate_id": safe_parent["candidate_id"],
                        "next_round_index": 4,
                        "terminal": False,
                    }
                ),
                encoding="utf-8",
            )

            generate_calls = []

            def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
                generate_calls.append({"strategy": strategy, "feedback": feedback})
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "new slower candidate"},
                )

            def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "success",
                        "correctness": {"passed": True},
                        "benchmark": {"executed": True, "speedup": 0.65, "latency": 0.05},
                    },
                )

            planner_selection_summaries = []

            def fake_plan_next_round(**kwargs):
                planner_selection_summaries.append(kwargs["selection_summary"])
                return {
                    "next_action": "stop",
                    "strategy": "stop after population update regression",
                    "stop": True,
                    "seed_candidate_ids": [
                        kwargs["selection_summary"]["best_candidate_id"],
                        rejected_correct["candidate_id"],
                    ],
                    "retrieve_experience": False,
                    "retrieve_knowledge": False,
                    "resource_requests": [],
                    "repair_policy": {},
                    "notes": ["regression-stop"],
                }

            with patch.object(kernel_runner, "generate_candidate", side_effect=fake_generate), patch.object(
                kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
            ), patch.object(
                kernel_runner,
                "record_result",
                side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                    ok=True,
                    stage="record_result",
                    payload={"task_name": task_name, "status": evaluation_payload.get("status")},
                ),
            ), patch.object(
                kernel_runner,
                "record_attempt_result",
                return_value=ToolResult(ok=True, stage="record_attempt_result", payload={"record": {}}),
            ), patch.object(
                kernel_runner,
                "record_performance_result",
                return_value=ToolResult(ok=True, stage="record_performance_result", payload={"record": {}}),
            ), patch.object(
                kernel_runner,
                "record_optimization_result",
                return_value=ToolResult(ok=True, stage="record_optimization_result", payload={"record": {}}),
            ), patch.object(
                kernel_runner,
                "plan_next_round",
                side_effect=fake_plan_next_round,
            ):
                summary = kernel_runner.run_task(
                    "local_sum_shard_pack",
                    "demo-model",
                    max_rounds=5,
                    tier="smoke",
                    language="triton",
                    evolution_mode="auto",
                    objective="optimize_latency",
                    run_state_path=str(run_state_path),
                    resume=True,
                )

        self.assertIn(rejected_correct["candidate_id"], summary["population_update"]["excluded_candidate_ids"])
        self.assertEqual(
            summary["population_update"]["lineage_state"]["candidates"][rejected_correct["candidate_id"]]["lineage_state"],
            "excluded_branch_root",
        )
        self.assertEqual(
            summary["population_summary"]["lineage_state"]["best_to_continue_candidate_id"],
            safe_parent["candidate_id"],
        )
        self.assertEqual(
            planner_selection_summaries[-1]["best_to_continue_candidate_id"],
            safe_parent["candidate_id"],
        )
        self.assertNotIn(rejected_correct["candidate_id"], summary["population_update"]["active_candidate_ids"])
        self.assertNotIn(rejected_correct["candidate_id"], summary["population_update"]["seed_candidate_ids"])
        self.assertIn(rejected_correct["candidate_id"], summary["population_update"]["archived_candidate_ids"])
        self.assertEqual(summary["population_update"]["best_candidate_id"], safe_parent["candidate_id"])
        self.assertEqual(summary["history"][-1]["parent_candidate_id"], safe_parent["candidate_id"])
        self.assertEqual(planner_selection_summaries[-1]["best_candidate_id"], safe_parent["candidate_id"])
        thought_roles = {
            thought["role"]
            for thought in generate_calls[0]["feedback"]["evidence_packet"]["agent_trace"]["thoughts"]
        }
        self.assertIn("rollback_memory", thought_roles)
        self.assertNotIn(rejected_correct["candidate_id"], summary["agent_decision"]["seed_candidate_ids"])
        self.assertIn(rejected_correct["candidate_id"], summary["agent_decision"]["excluded_candidate_ids"])
        self.assertIn(failed_b["candidate_id"], summary["population_update"]["excluded_candidate_ids"])
        self.assertIn(failed_b["candidate_id"], summary["agent_decision"]["excluded_candidate_ids"])

    def test_run_task_serial_train_mode_keeps_single_candidate_per_round(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}')"},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value={
                **_initial_agent_decision(strategy="triton_comm_layout_transform", task_name="transpose_last_two_dims", task_family="communication"),
                "expansion_factor": 3,
                "candidate_strategies": ["variant_a", "variant_b", "variant_c"],
            },
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "transpose_last_two_dims", "status": "success", "stage_reached": "done"},
            ),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "transpose_last_two_dims", "status": "success"}),
        ):
            summary = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=1,
                tier="smoke",
                language="triton",
                evolution_mode="serial_train",
            )

        self.assertEqual(summary["evolution_mode"], "serial_train")
        self.assertEqual(summary["round_count"], 1)
        self.assertEqual(len(summary["history"]), 1)
        self.assertEqual(summary["population_summary"]["total_candidates"], 1)
        self.assertEqual(generate_calls[0]["strategy"], "variant_a")
        self.assertEqual(summary["history"][0]["effective_evolution_mode"], "serial_train")

    def test_run_task_auto_mode_switches_to_optimization_after_first_correct_candidate(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}-{len(generate_calls)}')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if "triton_comm_layout_transform-1" in code:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "success",
                        "stage_reached": "done",
                        "correctness": {"passed": True},
                        "benchmark": {"executed": True, "speedup": 1.1, "latency": 3.0},
                    },
                )
            if "opt_variant_a" in code:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "correctness_failed",
                        "compiled": True,
                        "correctness": {"passed": False},
                        "failure_summary": {"error_type": "correctness_error", "error_message": "wrong shard order"},
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "task_name": task_name,
                    "status": "success",
                    "stage_reached": "done",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": 1.3, "latency": 2.7},
                },
            )

        def fake_plan_next_round(**kwargs):
            if kwargs["round_id"] == 1:
                return {
                    "next_action": "rewrite",
                    "strategy": "triton_comm_layout_transform",
                    "stop": False,
                    "seed_candidate_ids": [kwargs["selection_summary"]["best_candidate_id"]],
                    "retrieve_experience": False,
                    "retrieve_knowledge": False,
                    "expansion_factor": 2,
                    "candidate_strategies": ["opt_variant_a", "opt_variant_b"],
                    "notes": ["enter-optimize"],
                    "repair_policy": {},
                }
            return {
                "next_action": "promote",
                "strategy": None,
                "stop": True,
                "seed_candidate_ids": [],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "notes": ["done"],
                "repair_policy": {},
            }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="triton_comm_layout_transform", task_name="transpose_last_two_dims", task_family="communication"),
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            side_effect=fake_plan_next_round,
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            side_effect=fake_evaluate,
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ):
            summary = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=2,
                tier="smoke",
                language="triton",
                evolution_mode="auto",
                objective="train_then_optimize",
            )

        self.assertEqual(summary["evolution_mode"], "auto")
        self.assertEqual(summary["round_count"], 2)
        self.assertEqual(len(summary["history"]), 3)
        self.assertEqual(summary["history"][0]["effective_evolution_mode"], "serial_train")
        self.assertEqual(summary["history"][1]["effective_evolution_mode"], "island_optimize")
        self.assertEqual(summary["history"][2]["effective_evolution_mode"], "island_optimize")
        self.assertEqual([call["strategy"] for call in generate_calls], ["triton_comm_layout_transform", "opt_variant_a", "opt_variant_b"])

    def test_run_task_rolls_back_to_last_correct_candidate_after_optimization_failure(self):
        generate_calls = []
        planner_evidence_packets = []
        optimization_records = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": f"print('{strategy}-{len(generate_calls)}')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if "seed_kernel-1" in code:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "success",
                        "stage_reached": "done",
                        "correctness": {"passed": True},
                        "benchmark": {"executed": True, "speedup": 1.0, "latency": 3.2},
                    },
                )
            if "broken_opt-2" in code:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "correctness_failed",
                        "compiled": True,
                        "correctness": {"passed": False},
                        "failure_summary": {"error_type": "correctness_error", "error_message": "bad fusion"},
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={
                    "task_name": task_name,
                    "status": "success",
                    "stage_reached": "done",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": 1.2, "latency": 2.8},
                },
            )

        def fake_plan_next_round(**kwargs):
            planner_evidence_packets.append(kwargs.get("evidence_packet"))
            if kwargs["round_id"] == 1:
                return {
                    "next_action": "rewrite",
                    "strategy": "triton_comm_layout_transform",
                    "stop": False,
                    "seed_candidate_ids": [kwargs["selection_summary"]["best_candidate_id"]],
                    "optimization_plan": {
                        "schema_version": "optimization_plan_v1",
                        "baseline_candidate_id": kwargs["selection_summary"]["best_candidate_id"],
                        "rollback_candidate_id": kwargs["selection_summary"]["best_candidate_id"],
                        "primary_metric": "latency",
                        "direction": "minimize",
                        "optimization_knobs": {"num_warps": 4},
                        "resource_profile": {"estimated_register_pressure": "medium"},
                        "bottleneck_profile": {"bottleneck_type": "memory_bandwidth"},
                        "hardware_scope": {"gpu": "H100"},
                        "baseline_metrics": {"latency": 3.2, "speedup": 1.0},
                        "acceptance_criteria": {"must_pass_correctness": True, "must_improve_primary_metric": True},
                    },
                    "retrieve_experience": False,
                    "retrieve_knowledge": False,
                    "expansion_factor": 1,
                    "candidate_strategies": ["broken_opt"],
                    "notes": ["optimize-from-correct-seed"],
                    "repair_policy": {},
                }
            return {
                "next_action": "rewrite",
                "strategy": "triton_comm_layout_transform",
                "stop": False,
                "seed_candidate_ids": [kwargs["selection_summary"]["best_candidate_id"]],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "expansion_factor": 1,
                "candidate_strategies": ["recovered_opt"],
                "notes": ["rollback-to-checkpoint"],
                "repair_policy": {},
            }

        def fake_record_optimization_result(
            task_name,
            optimization_plan,
            optimization_feedback,
            evaluation_payload=None,
            source="kernel_agent",
            **kwargs,
        ):
            optimization_records.append(
                {
                    "task_name": task_name,
                    "optimization_plan": optimization_plan,
                    "optimization_feedback": optimization_feedback,
                    "evaluation_payload": evaluation_payload,
                    "generation_round": kwargs.get("generation_round"),
                    "parent_candidate_id": kwargs.get("parent_candidate_id"),
                    "optimization_knobs": kwargs.get("optimization_knobs"),
                    "resource_profile": kwargs.get("resource_profile"),
                    "bottleneck_profile": kwargs.get("bottleneck_profile"),
                    "hardware_scope": kwargs.get("hardware_scope"),
                    "fusion_stage": kwargs.get("fusion_stage"),
                    "primitive_ids": kwargs.get("primitive_ids"),
                    "optimization_reflection": kwargs.get("optimization_reflection"),
                }
            )
            return ToolResult(
                ok=True,
                stage="record_optimization_result",
                payload={"record": {"kind": "optimization", "candidate_id": optimization_feedback.get("candidate_id")}},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="seed_kernel", task_name="transpose_last_two_dims", task_family="communication"),
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            side_effect=fake_plan_next_round,
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            side_effect=fake_evaluate,
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ), patch.object(
            kernel_runner,
            "record_optimization_result",
            side_effect=fake_record_optimization_result,
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ):
            summary = kernel_runner.run_task(
                "transpose_last_two_dims",
                "demo-model",
                max_rounds=3,
                tier="smoke",
                language="triton",
                evolution_mode="auto",
                objective="train_then_optimize",
            )

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(summary["population_summary"]["best_correct_candidate_id"], summary["history"][2]["candidate_id"])
        self.assertEqual(summary["history"][2]["parent_candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(summary["history"][1]["status"], "correctness_failed")
        self.assertEqual(summary["history"][1]["rollback_candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(summary["history"][1]["rollback"]["candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(summary["history"][1]["rollback"]["reason"], "optimization_candidate_failed")
        self.assertEqual(summary["optimization_state"]["phase"], "optimizing")
        self.assertEqual(summary["optimization_state"]["safe_baseline_candidate_id"], summary["history"][2]["candidate_id"])
        self.assertEqual(summary["optimization_state"]["last_rollback_candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(summary["candidate_results"][0]["checkpoint"]["kind"], "correct")
        self.assertEqual(summary["history"][1]["agent_decision"]["next_action"], "rewrite")
        self.assertEqual(summary["history"][1]["agent_decision"]["seed_candidate_ids"], [summary["history"][0]["candidate_id"]])
        self.assertEqual(
            generate_calls[1]["feedback"]["evidence_packet"]["agent_trace"]["optimization_plan"]["baseline_candidate_id"],
            summary["history"][0]["candidate_id"],
        )
        self.assertEqual(summary["history"][1]["optimization_feedback"]["rejection_reason"], "correctness_failed")
        self.assertEqual(summary["history"][1]["optimization_record"]["payload"]["record"]["kind"], "optimization")
        self.assertEqual(len(optimization_records), 1)
        self.assertEqual(optimization_records[0]["optimization_plan"]["baseline_candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(optimization_records[0]["optimization_feedback"]["candidate_id"], summary["history"][1]["candidate_id"])
        self.assertEqual(optimization_records[0]["generation_round"], 1)
        self.assertEqual(optimization_records[0]["parent_candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(optimization_records[0]["optimization_knobs"], {"num_warps": 4})
        self.assertEqual(optimization_records[0]["resource_profile"], {"estimated_register_pressure": "medium"})
        self.assertEqual(optimization_records[0]["bottleneck_profile"], {"bottleneck_type": "memory_bandwidth"})
        self.assertEqual(optimization_records[0]["hardware_scope"], {"gpu": "H100"})
        self.assertEqual(optimization_records[0]["fusion_stage"], "primitive_correctness")
        self.assertEqual(optimization_records[0]["primitive_ids"], ["tile_load", "layout_transform", "tile_store"])
        self.assertEqual(summary["history"][1]["optimization_reflection"]["candidate_id"], summary["history"][1]["candidate_id"])
        self.assertEqual(summary["history"][1]["optimization_reflection"]["rejection_reason"], "correctness_failed")
        self.assertEqual(
            optimization_records[0]["optimization_reflection"],
            summary["history"][1]["optimization_reflection"],
        )
        self.assertEqual(
            planner_evidence_packets[1]["agent_trace"]["optimization_feedback"]["rollback_candidate_id"],
            summary["history"][0]["candidate_id"],
        )

    def test_run_task_repairs_after_compile_error_then_succeeds(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )
        repair_plan = PlanDecision(
            task_name="relu",
            round_id=1,
            strategy="repair_compile_native_cuda",
            must_use_native_kernel=True,
            stop=False,
            notes=["error_type=compile_error"],
        )
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None):
            generate_calls.append((task_name, strategy, feedback))
            code = "print('round0')" if len(generate_calls) == 1 else "print('round1')"
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": code},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {"error_type": "compile_error", "error_message": "missing kernel"},
                        "stage_reached": "correctness",
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        def fake_record(task_name, evaluation_payload, source="kernel_agent", **kwargs):
            status = evaluation_payload.get("status") if isinstance(evaluation_payload, dict) else None
            return ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": status},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner, "plan_next_round", return_value={
                "next_action": "repair",
                "strategy": "repair_compile_native_cuda",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "retrieve_experience": True,
                "retrieve_knowledge": False,
                "repair_policy": {
                    "mode": "local_patch",
                    "operator": "repair_compile_native_cuda",
                    "target_candidate_ids": ["relu-c000"],
                    "feedback_mode": "reuse_failure_feedback",
                    "lineage_action": "continue_lineage",
                },
                "notes": ["compile-error"],
            }
        ) as mock_repair, patch.object(kernel_runner, "generate_candidate", side_effect=fake_generate) as mock_generate, patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ) as mock_evaluate, patch.object(kernel_runner, "record_result", side_effect=fake_record) as mock_record:
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(summary["round_count"], 2)
        self.assertEqual(summary["history"][0]["status"], "compile_failed")
        self.assertEqual(summary["history"][1]["status"], "success")
        self.assertEqual(generate_calls[0][1], "inline_cuda_elementwise_kernel")
        self.assertEqual(generate_calls[1][1], "repair_compile_native_cuda")
        self.assertEqual(mock_generate.call_count, 2)
        self.assertEqual(mock_evaluate.call_count, 2)
        self.assertEqual(mock_record.call_count, 2)
        mock_repair.assert_called_once()
        self.assertEqual(summary["selection_summary"]["best_candidate_id"], summary["history"][1]["candidate_id"])
        self.assertEqual(summary["best_candidate_id"], summary["history"][1]["candidate_id"])
        self.assertEqual(summary["population_summary"]["total_candidates"], 2)
        self.assertEqual(summary["history"][1]["parent_candidate_id"], summary["history"][0]["candidate_id"])
        self.assertEqual(summary["population_summary"]["lineage_roots"], [summary["history"][0]["candidate_id"]])
        self.assertEqual(summary["history"][0]["critic"]["next_action"], "repair")
        self.assertEqual(summary["history"][0]["critic"]["error_type"], "compile_error")
        self.assertEqual(summary["history"][0]["agent_decision"]["repair_policy"]["operator"], "repair_compile_native_cuda")
        self.assertEqual(summary["critic_feedback"]["recommended_action"], "optimize_from_candidate")
        self.assertEqual(
            summary["selection_summary"]["seed_candidate_ids"][0],
            summary["history"][1]["candidate_id"],
        )

    def test_run_task_uses_planner_summary_for_compile_failed_repair(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None):
            generate_calls.append(
                {
                    "task_name": task_name,
                    "strategy": strategy,
                    "feedback": feedback,
                }
            )
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('round0')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('round1')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {
                            "error_type": "compile_error",
                            "error_message": "missing kernel",
                        },
                        "stage_reached": "correctness",
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        def fake_record(task_name, evaluation_payload, source="kernel_agent", **kwargs):
            failure_summary = evaluation_payload.get("failure_summary") if isinstance(evaluation_payload, dict) else None
            return ToolResult(
                ok=True,
                stage="record_result",
                payload={
                    "task_name": task_name,
                    "task_family": "activation",
                    "source": source,
                    "record": {
                        "task_name": task_name,
                        "status": evaluation_payload.get("status") if isinstance(evaluation_payload, dict) else None,
                        "failure_summary": failure_summary,
                        "error_type": (failure_summary or {}).get("error_type"),
                        "error_message": (failure_summary or {}).get("error_message"),
                    },
                },
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner, "generate_candidate", side_effect=fake_generate
        ), patch.object(kernel_runner, "evaluate_candidate", side_effect=fake_evaluate), patch.object(
            kernel_runner, "record_result", side_effect=fake_record
        ):
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(summary["round_count"], 2)
        self.assertEqual(summary["history"][0]["status"], "compile_failed")
        self.assertEqual(summary["history"][1]["status"], "success")
        self.assertEqual(len(generate_calls), 2)
        self.assertEqual(generate_calls[1]["feedback"]["stage"], "record_result")
        self.assertEqual(generate_calls[1]["feedback"]["payload"]["record"]["status"], "compile_failed")
        self.assertEqual(
            generate_calls[1]["feedback"]["payload"]["record"]["failure_summary"]["error_type"],
            "compile_error",
        )

    def test_run_task_materializes_repair_policy_resources_into_generation_feedback(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('round0')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('round1')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {"error_type": "compile_error", "error_message": "missing kernel"},
                        "stage_reached": "correctness",
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        repair_context = {
            "stage": "repair_context",
            "task_name": "relu",
            "task_family": "activation",
            "language": "cuda",
            "reference": {"task_source": "ref task", "example_solution_source": "ref sol"},
            "manifest": {"allowed_libs": ["cuda"], "dtype": "float32"},
            "experience": {"lessons": [{"lesson": "reuse launch config"}]},
            "failure_context": {"error_type": "compile_error", "error_message": "missing kernel"},
            "candidate_code": "print('round0')",
        }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "build_repair_context",
            return_value=repair_context,
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "repair",
                "strategy": "repair_compile_native_cuda",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "resource_requests": [
                    {
                        "tool_name": "query_knowledge",
                        "arguments": {
                            "task_family": "activation",
                            "language": "cuda",
                            "error_type": "compile_error",
                            "limit": 3,
                            "tags": ["activation", "compile_error"],
                        },
                    }
                ],
                "repair_policy": {
                    "mode": "local_patch",
                    "operator": "repair_compile_native_cuda",
                    "target_candidate_ids": ["relu-c000"],
                    "feedback_mode": "reuse_failure_feedback",
                    "retrieve_experience": True,
                    "retrieve_knowledge": True,
                    "prompt_requirements": ["reference", "manifest", "failure_summary", "candidate_code"],
                    "lineage_action": "continue_lineage",
                },
                "notes": ["compile-error"],
            },
        ), patch.object(
            kernel_runner,
            "query_knowledge",
            return_value=ToolResult(
                ok=True,
                stage="query_knowledge",
                payload={"entries": [{"title": "Public compile guidance", "source_type": "public_pattern"}]},
            ),
        ), patch.object(
            kernel_runner, "generate_candidate", side_effect=fake_generate
        ), patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={
                    "task_name": task_name,
                    "task_family": "activation",
                    "source": source,
                    "record": {
                        "task_name": task_name,
                        "status": evaluation_payload.get("status"),
                        "failure_summary": evaluation_payload.get("failure_summary"),
                        "error_type": (evaluation_payload.get("failure_summary") or {}).get("error_type"),
                        "error_message": (evaluation_payload.get("failure_summary") or {}).get("error_message"),
                    },
                },
            ),
        ):
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(len(generate_calls), 2)
        second_feedback = generate_calls[1]["feedback"]
        self.assertEqual(second_feedback["stage"], "record_result")
        self.assertIn("retrieved_experience", second_feedback)
        self.assertEqual(second_feedback["retrieved_experience"]["lessons"][0]["lesson"], "reuse launch config")
        self.assertIn("retrieved_knowledge", second_feedback)
        self.assertEqual(second_feedback["retrieved_knowledge"]["entries"][0]["title"], "Public compile guidance")
        self.assertNotIn("prompt_requirements", second_feedback)
        self.assertNotIn("prompt_context", second_feedback)
        evidence_packet = second_feedback["evidence_packet"]
        self.assertEqual(evidence_packet["schema_version"], "generation_evidence_v1")
        self.assertEqual(evidence_packet["task"]["task_name"], "relu")
        self.assertEqual(evidence_packet["contracts"]["manifest"]["dtype"], "float32")
        self.assertEqual(evidence_packet["knowledge"]["retrieved"]["entries"][0]["title"], "Public compile guidance")
        self.assertEqual(evidence_packet["experience"]["retrieved"]["lessons"][0]["lesson"], "reuse launch config")
        self.assertEqual(evidence_packet["state"]["candidate_code"], "print('round0')")
        self.assertEqual(evidence_packet["evaluation"]["failure_summary"]["error_type"], "compile_error")
        self.assertEqual(evidence_packet["agent_trace"]["repair_policy"]["mode"], "local_patch")
        self.assertNotIn("prompt_requirements", evidence_packet["agent_trace"])
        self.assertNotIn("prompt_requirements", evidence_packet["agent_trace"]["repair_policy"])

    def test_run_task_skips_failed_retrieval_payloads_when_materializing_repair_feedback(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('round0')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('round1')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {"error_type": "compile_error", "error_message": "missing kernel"},
                        "stage_reached": "correctness",
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        repair_context = {
            "stage": "repair_context",
            "task_name": "relu",
            "task_family": "activation",
            "language": "cuda",
            "reference": {"error": "reference missing"},
            "manifest": {"error": "manifest unavailable"},
            "experience": {"error": "store unavailable"},
            "failure_context": {"error_type": "compile_error", "error_message": "missing kernel"},
            "candidate_code": "print('round0')",
        }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "build_repair_context",
            return_value=repair_context,
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "repair",
                "strategy": "repair_compile_native_cuda",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "resource_requests": [
                    {
                        "tool_name": "query_knowledge",
                        "arguments": {
                            "task_family": "activation",
                            "language": "cuda",
                            "error_type": "compile_error",
                            "limit": 2,
                            "tags": ["activation", "compile_error"],
                        },
                    }
                ],
                "repair_policy": {
                    "mode": "local_patch",
                    "operator": "repair_compile_native_cuda",
                    "target_candidate_ids": ["relu-c000"],
                    "feedback_mode": "reuse_failure_feedback",
                    "retrieve_experience": True,
                    "retrieve_knowledge": True,
                    "prompt_requirements": ["reference", "manifest", "failure_summary", "candidate_code"],
                    "lineage_action": "continue_lineage",
                },
                "notes": ["compile-error"],
            },
        ), patch.object(
            kernel_runner,
            "query_knowledge",
            return_value=ToolResult(
                ok=False,
                stage="query_knowledge",
                error="knowledge unavailable",
            ),
        ), patch.object(
            kernel_runner, "generate_candidate", side_effect=fake_generate
        ), patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={
                    "task_name": task_name,
                    "task_family": "activation",
                    "source": source,
                    "record": {
                        "task_name": task_name,
                        "status": evaluation_payload.get("status"),
                        "failure_summary": evaluation_payload.get("failure_summary"),
                        "error_type": (evaluation_payload.get("failure_summary") or {}).get("error_type"),
                        "error_message": (evaluation_payload.get("failure_summary") or {}).get("error_message"),
                    },
                },
            ),
        ):
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "success")
        second_feedback = generate_calls[1]["feedback"]
        self.assertNotIn("retrieved_experience", second_feedback)
        self.assertNotIn("retrieved_knowledge", second_feedback)
        self.assertNotIn("prompt_requirements", second_feedback)
        self.assertNotIn("prompt_context", second_feedback)

    def test_run_task_passes_repair_context_into_next_round_planning(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('round0')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('round1')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {"error_type": "compile_error", "error_message": "missing kernel"},
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="triton_comm_layout_transform", task_name="transpose_last_two_dims", task_family="communication"),
        ), patch.object(
            kernel_runner,
            "build_repair_context",
            return_value={"stage": "repair_context", "task_name": "transpose_last_two_dims"},
        ) as mock_build_repair_context, patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "repair",
                "strategy": "repair_compile_triton_comm",
                "stop": False,
                "seed_candidate_ids": ["transpose_last_two_dims-c000"],
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "repair_policy": {
                    "mode": "local_patch",
                    "operator": "repair_compile_triton_comm",
                    "target_candidate_ids": ["transpose_last_two_dims-c000"],
                    "feedback_mode": "reuse_failure_feedback",
                    "lineage_action": "continue_lineage",
                },
                "notes": ["compile-error"],
            },
        ) as mock_plan_next_round, patch.object(
            kernel_runner, "generate_candidate", side_effect=fake_generate
        ), patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "run_generator_plan_agent",
            return_value=ToolResult(ok=False, stage="generator_plan_agent", error="skip generator plan in repair-context test"),
        ):
            summary = kernel_runner.run_task("transpose_last_two_dims", "demo-model", max_rounds=2, tier="smoke", language="triton")

        self.assertEqual(summary["final_status"], "success")
        mock_build_repair_context.assert_called_once_with(
            "transpose_last_two_dims",
            language="triton",
            tier="smoke",
            failure_summary=ANY,
            candidate_summary=ANY,
            candidate_code=ANY,
            error_type="compile_error",
        )
        self.assertEqual(mock_plan_next_round.call_args.kwargs["task_context"]["stage"], "repair_context")

    def test_run_task_uses_agent_planner_decision_for_next_round(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('round0')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('round1')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "compile_failed",
                        "failure_summary": {"error_type": "compile_error", "error_message": "missing kernel"},
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        planner_decision = {
            "next_action": "repair",
            "strategy": "repair_compile_native_cuda",
            "stop": False,
            "seed_candidate_ids": ["relu-c000"],
            "retrieve_experience": True,
            "retrieve_knowledge": False,
            "notes": ["compile-error"],
        }

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner, "plan_next_round", return_value=planner_decision
        ) as mock_plan_next_round, patch.object(kernel_runner, "generate_candidate", side_effect=fake_generate), patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ):
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(generate_calls[1]["strategy"], "repair_compile_native_cuda")
        self.assertEqual(summary["history"][0]["agent_decision"]["strategy"], "repair_compile_native_cuda")
        self.assertEqual(summary["agent_decision"]["next_action"], "repair")
        mock_plan_next_round.assert_called_once()

    def test_run_task_rewrite_decision_clears_feedback_and_reuses_selected_seed_parent(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None, language="cuda"):
            generate_calls.append({"strategy": strategy, "feedback": feedback})
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('round0')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('round1')"},
            )

        def fake_evaluate(task_name, code, tier="smoke", language="cuda"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="evaluate_candidate",
                    payload={
                        "task_name": task_name,
                        "status": "benchmark_failed",
                        "failure_summary": {"error_type": "benchmark_error", "error_message": "too slow"},
                    },
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(
                strategy="triton_comm_layout_transform",
                task_name="transpose_last_two_dims",
                task_family="communication",
            ),
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "rewrite",
                "strategy": "triton_comm_layout_transform",
                "stop": False,
                "seed_candidate_ids": ["transpose_last_two_dims-c000"],
                "retrieve_experience": True,
                "retrieve_knowledge": True,
                "resource_requests": [
                    {
                        "tool_name": "query_experience",
                        "arguments": {"task_family": "communication", "error_type": "benchmark_error", "limit": 5},
                    }
                ],
                "notes": ["rewrite"],
            },
        ), patch.object(
            kernel_runner, "generate_candidate", side_effect=fake_generate
        ), patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ), patch.object(
            kernel_runner,
            "record_result",
            side_effect=lambda task_name, evaluation_payload, source="kernel_agent", **kwargs: ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": task_name, "status": evaluation_payload.get("status")},
            ),
        ):
            summary = kernel_runner.run_task("transpose_last_two_dims", "demo-model", max_rounds=2, tier="smoke", language="triton")

        self.assertEqual(summary["final_status"], "success")
        self.assertNotIn("stage", generate_calls[1]["feedback"])
        self.assertNotIn("payload", generate_calls[1]["feedback"])
        self.assertIn("retrieved_experience", generate_calls[1]["feedback"])
        self.assertEqual(summary["history"][1]["origin"], "rewrite")
        self.assertEqual(summary["history"][1]["parent_candidate_id"], summary["history"][0]["candidate_id"])

    def test_run_task_preserves_generate_failure_error(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        repair_plan = PlanDecision(
            task_name="relu",
            round_id=1,
            strategy="repair_compile_native_cuda",
            must_use_native_kernel=True,
            stop=False,
            notes=["error_type=compile_error"],
        )
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None):
            generate_calls.append((task_name, strategy, feedback))
            return ToolResult(
                ok=False,
                stage="generate_candidate",
                payload={},
                error="model unavailable",
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner, "generate_candidate", side_effect=fake_generate
        ) as mock_generate, patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done"},
            ),
        ) as mock_evaluate, patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": "relu", "status": "success"},
            ),
        ) as mock_record, patch.object(kernel_runner, "plan_next_round") as mock_repair:
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=1, tier="smoke")

        self.assertEqual(summary["final_status"], "generate_failed")
        self.assertEqual(summary["history"][0]["candidate"]["error"], "model unavailable")
        self.assertIsNone(summary["history"][0]["evaluation"])
        self.assertIsNone(summary["history"][0]["record"])
        self.assertEqual(summary["final_result"]["stage"], "generate_candidate")
        self.assertEqual(summary["final_result"]["error"], "model unavailable")
        self.assertEqual(mock_generate.call_count, 1)
        self.assertEqual(mock_evaluate.call_count, 0)
        self.assertEqual(mock_record.call_count, 0)
        mock_repair.assert_called_once()

    def test_run_task_classifies_external_llm_generate_failure_as_service_failure(self):
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None):
            generate_calls.append((task_name, strategy, feedback))
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('bad')"},
                )
            return ToolResult(
                ok=False,
                stage="generate_candidate",
                payload={},
                error="unexpected status 403 Forbidden: SQL logic error: cannot start a transaction within a transaction",
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner, "generate_candidate", side_effect=fake_generate
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "correctness_failed", "stage_reached": "correctness"},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(ok=True, stage="record_result", payload={"task_name": "relu", "status": "correctness_failed"}),
        ), patch.object(
            kernel_runner,
            "analyze_round_outcome",
            return_value={
                "task_name": "relu",
                "status": "correctness_failed",
                "error_type": "correctness_error",
                "next_action": "repair",
                "recommended_strategy": "repair_correctness",
                "should_repair": True,
            },
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "repair",
                "strategy": "repair_correctness",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "resource_requests": [],
                "notes": [],
                "round_id": 1,
                "task_context": {"task_name": "relu", "task_family": "activation"},
            },
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "external_service_failed")
        self.assertEqual(summary["final_result"]["error_category"], "external_service")
        self.assertIn("403 Forbidden", summary["final_result"]["error"])
        self.assertEqual(summary["history"][-1]["status"], "external_service_failed")

    def test_run_task_circuit_breaks_after_generator_external_service_failure(self):
        def fake_generate(task_name, strategy, model, feedback=None):
            return ToolResult(
                ok=False,
                stage="generate_candidate",
                payload={
                    "status": "external_service_failed",
                    "error_category": "external_service",
                    "agent_role": {
                        "role": "generator",
                        "backend": "direct_llm",
                        "status": "failed",
                        "runtime": {
                            "runtime_backend": "direct_llm",
                            "error_category": "external_service",
                            "status_code": 500,
                        },
                    },
                },
                error="Direct LLM runtime HTTP error 500: provider unavailable",
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy="inline_cuda_elementwise_kernel"),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=fake_generate,
        ) as mock_generate, patch.object(
            kernel_runner,
            "evaluate_candidate",
            side_effect=AssertionError("external provider failures must not enter evaluator"),
        ) as mock_evaluate, patch.object(
            kernel_runner,
            "analyze_round_outcome",
            side_effect=AssertionError("external provider failures must skip critic"),
        ) as mock_critic, patch.object(
            kernel_runner,
            "plan_next_round",
            side_effect=AssertionError("external provider failures must skip planner"),
        ) as mock_planner, patch.object(
            kernel_runner,
            "record_attempt_result",
            return_value=ToolResult(ok=True, stage="record_attempt_result", payload={"status": "recorded"}),
        ):
            summary = kernel_runner.run_task("relu", "llm", max_rounds=1, tier="smoke")

        self.assertEqual(summary["final_status"], "external_service_failed")
        self.assertEqual(summary["final_result"]["error_category"], "external_service")
        self.assertEqual(summary["history"][0]["status"], "external_service_failed")
        self.assertEqual(summary["history"][0]["agent_roles"]["critic"]["status"], "skipped")
        self.assertEqual(summary["history"][0]["agent_roles"]["planner"]["status"], "skipped")
        self.assertEqual(summary["history"][0]["next_loop"]["next_action"], "pause_external_service")
        self.assertEqual(mock_generate.call_count, 1)
        mock_evaluate.assert_not_called()
        mock_critic.assert_not_called()
        mock_planner.assert_not_called()

    def test_run_task_rejects_unsupported_task_language_before_agent_generation(self):
        unsupported_context = {
            "ok": False,
            "stage": "initial_context",
            "task_name": "relu",
            "task_family": "activation",
            "language": "triton",
            "tier": "smoke",
            "errors": [{"error_type": "unsupported_task_language", "language": "triton"}],
            "language_preflight": {
                "supported": False,
                "status": "unsupported_task_language",
                "language": "triton",
                "allowed_libs": ["torch"],
            },
        }

        with patch.object(
            kernel_runner,
            "build_initial_context",
            return_value=unsupported_context,
        ), patch.object(
            kernel_runner,
            "plan_initial_round",
            side_effect=AssertionError("unsupported language should stop before planning"),
        ) as mock_plan, patch.object(
            kernel_runner,
            "generate_candidate",
            side_effect=AssertionError("unsupported language should stop before generation"),
        ) as mock_generate:
            summary = kernel_runner.run_task("relu", "llm", max_rounds=1, tier="smoke", language="triton")

        self.assertEqual(summary["final_status"], "unsupported_task_language")
        self.assertEqual(summary["round_count"], 0)
        self.assertEqual(summary["history"], [])
        self.assertEqual(summary["final_result"]["error_type"], "unsupported_task_language")
        self.assertEqual(summary["task_context"]["language_preflight"]["allowed_libs"], ["torch"])
        mock_plan.assert_not_called()
        mock_generate.assert_not_called()

    def test_run_task_passes_generate_failure_feedback_to_repair_generation(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )
        repair_plan = PlanDecision(
            task_name="relu",
            round_id=1,
            strategy="repair_compile_native_cuda",
            must_use_native_kernel=True,
            stop=False,
            notes=["error_type=compile_error"],
        )
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None):
            generate_calls.append((task_name, strategy, feedback))
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=False,
                    stage="generate_candidate",
                    payload={},
                    error="model unavailable",
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('repair')"},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner, "plan_next_round", return_value={
                "next_action": "retry_generation",
                "strategy": "repair_compile_native_cuda",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "notes": ["tool-error"],
            }
        ) as mock_repair, patch.object(kernel_runner, "generate_candidate", side_effect=fake_generate), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done"},
            ),
        ) as mock_evaluate, patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": "relu", "status": "success"},
            ),
        ) as mock_record:
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(mock_evaluate.call_count, 1)
        self.assertEqual(mock_record.call_count, 1)
        self.assertEqual(len(generate_calls), 2)
        self.assertEqual(generate_calls[1][2]["error"], "model unavailable")
        self.assertEqual(generate_calls[1][2]["stage"], "generate_candidate")
        self.assertFalse(generate_calls[1][2]["ok"])
        mock_repair.assert_called_once()

    def test_run_task_preserves_evaluate_failure_error(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        repair_plan = PlanDecision(
            task_name="relu",
            round_id=1,
            strategy="repair_compile_native_cuda",
            must_use_native_kernel=True,
            stop=False,
            notes=["error_type=compile_error"],
        )
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None):
            generate_calls.append((task_name, strategy, feedback))
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('ok')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('repair')"},
            )

        def fake_evaluate(task_name, code, tier="smoke"):
            return ToolResult(
                ok=False,
                stage="evaluate_candidate",
                payload={},
                error="compile error",
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner, "plan_next_round", return_value={
                "next_action": "repair",
                "strategy": "repair_compile_native_cuda",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "notes": ["tool-error"],
            }
        ) as mock_repair, patch.object(kernel_runner, "generate_candidate", side_effect=fake_generate), patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ) as mock_evaluate, patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": "relu", "status": "success"},
            ),
        ) as mock_record:
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=1, tier="smoke")

        self.assertEqual(summary["final_status"], "evaluate_failed")
        self.assertEqual(summary["history"][0]["evaluation"]["error"], "compile error")
        self.assertIsNone(summary["history"][0]["record"])
        self.assertEqual(summary["final_result"]["stage"], "evaluate_candidate")
        self.assertEqual(summary["final_result"]["error"], "compile error")
        self.assertEqual(mock_record.call_count, 0)
        self.assertEqual(mock_evaluate.call_count, 1)
        mock_repair.assert_called_once()

    def test_run_task_passes_evaluate_failure_feedback_to_repair_generation(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )
        repair_plan = PlanDecision(
            task_name="relu",
            round_id=1,
            strategy="repair_compile_native_cuda",
            must_use_native_kernel=True,
            stop=False,
            notes=["error_type=compile_error"],
        )
        generate_calls = []

        def fake_generate(task_name, strategy, model, feedback=None):
            generate_calls.append((task_name, strategy, feedback))
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=True,
                    stage="generate_candidate",
                    payload={"task_name": task_name, "strategy": strategy, "code": "print('ok')"},
                )
            return ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": task_name, "strategy": strategy, "code": "print('repair')"},
            )

        def fake_evaluate(task_name, code, tier="smoke"):
            if len(generate_calls) == 1:
                return ToolResult(
                    ok=False,
                    stage="evaluate_candidate",
                    payload={},
                    error="compile error",
                )
            return ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": task_name, "status": "success", "stage_reached": "done"},
            )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner, "plan_next_round", return_value={
                "next_action": "repair",
                "strategy": "repair_compile_native_cuda",
                "stop": False,
                "seed_candidate_ids": ["relu-c000"],
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "notes": ["tool-error"],
            }
        ) as mock_repair, patch.object(kernel_runner, "generate_candidate", side_effect=fake_generate), patch.object(
            kernel_runner, "evaluate_candidate", side_effect=fake_evaluate
        ) as mock_evaluate, patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=True,
                stage="record_result",
                payload={"task_name": "relu", "status": "success"},
            ),
        ) as mock_record:
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=2, tier="smoke")

        self.assertEqual(summary["final_status"], "success")
        self.assertEqual(mock_record.call_count, 1)
        self.assertEqual(mock_evaluate.call_count, 2)
        self.assertEqual(len(generate_calls), 2)
        self.assertEqual(generate_calls[1][2]["error"], "compile error")
        self.assertEqual(generate_calls[1][2]["stage"], "evaluate_candidate")
        self.assertFalse(generate_calls[1][2]["ok"])
        mock_repair.assert_called_once()

    def test_run_task_preserves_record_failure_error(self):
        initial_plan = PlanDecision(
            task_name="relu",
            round_id=0,
            strategy="inline_cuda_elementwise_kernel",
            must_use_native_kernel=True,
            stop=False,
            notes=[],
        )

        with patch.object(
            kernel_runner,
            "plan_initial_round",
            return_value=_initial_agent_decision(strategy=initial_plan.strategy),
        ), patch.object(
            kernel_runner,
            "generate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="generate_candidate",
                payload={"task_name": "relu", "strategy": "inline_cuda_elementwise_kernel", "code": "print('ok')"},
            ),
        ), patch.object(
            kernel_runner,
            "evaluate_candidate",
            return_value=ToolResult(
                ok=True,
                stage="evaluate_candidate",
                payload={"task_name": "relu", "status": "success", "stage_reached": "done"},
            ),
        ), patch.object(
            kernel_runner,
            "record_result",
            return_value=ToolResult(
                ok=False,
                stage="record_result",
                payload={},
                error="store write failed",
            ),
        ), patch.object(
            kernel_runner,
            "run_memory_reading_session",
            return_value=ToolResult(ok=True, stage="memory_reading_session", payload={"retrieved_experience": {}}),
        ), patch.object(
            kernel_runner,
            "plan_next_round",
            return_value={
                "next_action": "stop",
                "strategy": None,
                "stop": True,
                "seed_candidate_ids": [],
                "resource_requests": [],
                "notes": ["record-failed"],
            },
        ):
            summary = kernel_runner.run_task("relu", "demo-model", max_rounds=1, tier="smoke")

        self.assertEqual(summary["final_status"], "record_failed")
        self.assertEqual(summary["history"][0]["record"]["error"], "store write failed")
        self.assertEqual(summary["history"][0]["evaluation"]["status"], "success")
        self.assertEqual(summary["final_result"]["stage"], "record_result")
        self.assertEqual(summary["final_result"]["error"], "store write failed")


if __name__ == "__main__":
    unittest.main()
