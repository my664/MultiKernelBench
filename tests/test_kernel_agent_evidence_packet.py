import unittest

import json

from kernel_agent.agent_thought import build_agent_thought
from kernel_agent.evidence_packet import build_agent_context_view, build_evidence_packet


class KernelAgentEvidencePacketTests(unittest.TestCase):
    def test_build_evidence_packet_carries_role_neutral_facts(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "relu",
                "task_family": "activation",
                "language": "cuda",
                "contracts": {"manifest": {"dtype": "float32"}},
                "context_resources": {"knowledge": {"task_reference": "read_reference"}},
            },
            candidate_snapshot={"stage": "generate_candidate", "payload": {"code": "print('x')"}},
            evaluation_snapshot={"stage": "evaluate_candidate", "payload": {"status": "compile_failed"}},
            record_snapshot={"stage": "record_result", "payload": {"status": "compile_failed"}},
            candidate_summary={"best_candidate_id": "relu-c000"},
            critic_feedback={"next_action": "repair", "error_type": "compile_error"},
            agent_decision={"next_action": "repair", "strategy": "repair_compile_native_cuda"},
            optimization_plan={
                "baseline_candidate_id": "relu-c000",
                "primary_metric": "latency",
                "variation_operator_id": "repair_compile_native_cuda",
                "operator_params": {"repair_scope": "compile"},
                "variation_operator": {"operator_id": "repair_compile_native_cuda", "operator_type": "repair"},
                "operator_application": {
                    "schema_version": "variation_operator_application_v1",
                    "operator_id": "repair_compile_native_cuda",
                    "operator_type": "repair",
                },
            },
            retrieval_plan={
                "payload": {"tool_calls": [{"tool_name": "unknown_resource_tool"}], "notes": []},
                "resource_execution": {
                    "schema_version": "resource_execution_v1",
                    "requested_count": 1,
                    "success_count": 0,
                    "failure_count": 1,
                    "entries": [
                        {
                            "tool_name": "unknown_resource_tool",
                            "ok": False,
                            "status": "unknown_tool",
                            "failure_reason": "unknown_tool",
                        }
                    ],
                },
            },
            optimization_feedback={
                "accepted": False,
                "rejection_reason": "correctness_failed",
                "performance_profile": {
                    "schema_version": "performance_profile_v1",
                    "candidate_id": "relu-c001",
                    "baseline_candidate_id": "relu-c000",
                    "metrics": {"latency": None, "baseline_latency": 3.0},
                },
            },
            agent_trajectory={"schema_version": "agent_trajectory_v1", "loop_stage": "critic"},
        )

        self.assertEqual(packet["schema_version"], "generation_evidence_v1")
        self.assertEqual(packet["task"]["task_name"], "relu")
        self.assertIn("manifest", packet["contracts"])
        self.assertEqual(packet["evaluation"]["candidate_snapshot"]["stage"], "generate_candidate")
        self.assertEqual(packet["evaluation"]["evaluation_snapshot"]["payload"]["status"], "compile_failed")
        self.assertEqual(packet["state"]["candidate_summary"]["best_candidate_id"], "relu-c000")
        self.assertEqual(packet["agent_trace"]["critic_feedback"]["error_type"], "compile_error")
        self.assertEqual(packet["agent_trace"]["agent_decision"]["strategy"], "repair_compile_native_cuda")
        self.assertEqual(packet["agent_trace"]["variation_operator_id"], "repair_compile_native_cuda")
        self.assertEqual(packet["agent_trace"]["operator_application"]["operator_id"], "repair_compile_native_cuda")
        self.assertEqual(packet["agent_trace"]["resource_execution"]["failure_count"], 1)
        self.assertEqual(packet["agent_trace"]["resource_execution"]["entries"][0]["status"], "unknown_tool")
        self.assertEqual(packet["agent_trace"]["optimization_plan"]["baseline_candidate_id"], "relu-c000")
        self.assertEqual(packet["agent_trace"]["optimization_feedback"]["rejection_reason"], "correctness_failed")
        self.assertEqual(packet["agent_trace"]["performance_profile"]["candidate_id"], "relu-c001")
        self.assertEqual(packet["agent_trace"]["trajectory"]["loop_stage"], "critic")

    def test_build_evidence_packet_carries_agent_thoughts_in_trace(self):
        thought = build_agent_thought(
            role="critic",
            stage="post_evaluation",
            observation="candidate failed correctness",
            hypothesis="output layout does not match target contract",
            decision_reason="planner should repair from safe baseline",
            recommended_next="repair",
            input_refs=["evaluation_snapshot"],
            evidence_refs=["target_contract"],
        )

        packet = build_evidence_packet(
            task_context={"task_name": "local_sum_shard_pack", "task_family": "communication"},
            thoughts=[thought],
            retrieved_experience={
                "optimization_lessons": [
                    {
                        "lesson": "Do not repeat triton_local_reduce_pack_single_program after performance_not_improved.",
                        "operator_id": "triton_local_reduce_pack_single_program",
                        "avoid_repeating": ["performance_not_improved"],
                    }
                ]
            },
        )

        self.assertEqual(packet["agent_trace"]["thoughts"][0]["schema_version"], "agent_thought_v1")
        self.assertEqual(packet["agent_trace"]["thoughts"][0]["role"], "critic")
        view = build_agent_context_view("planner", evidence_packet=packet)
        self.assertEqual(view["role_view"]["planner"]["agent_thoughts"][0]["role"], "critic")
        self.assertEqual(
            view["role_view"]["planner"]["experience_summary"]["optimization_lessons"][0]["operator_id"],
            "triton_local_reduce_pack_single_program",
        )

    def test_agent_thoughts_keep_recent_planner_signals_when_compacted(self):
        thoughts = [
            build_agent_thought(role=f"old_{index}", stage="history", observation=f"old {index}")
            for index in range(6)
        ]
        thoughts.append(
            build_agent_thought(
                role="planner",
                stage="before_plan",
                observation="latest planner signal",
                evidence_refs=["experience.retrieved.optimization_lessons"],
            )
        )

        packet = build_evidence_packet(
            task_context={"task_name": "local_sum_shard_pack"},
            thoughts=thoughts,
        )
        view = build_agent_context_view("planner", evidence_packet=packet)

        packet_roles = [
            thought.get("role")
            for thought in packet["agent_trace"]["thoughts"]
            if isinstance(thought, dict) and thought.get("role")
        ]
        view_roles = [
            thought.get("role")
            for thought in view["role_view"]["planner"]["agent_thoughts"]
            if isinstance(thought, dict) and thought.get("role")
        ]
        self.assertIn("planner", packet_roles)
        self.assertIn("planner", view_roles)

    def test_build_agent_context_view_distills_generator_must_read_facts(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "relu",
                "task_family": "activation",
                "language": "triton",
                "tier": "smoke",
                "contracts": {
                    "manifest": {
                        "task_name": "relu",
                        "dtype": "float32",
                        "input_shapes": [[64, 256]],
                        "allowed_libs": ["torch"],
                    }
                },
                "candidate_code": "class ModelNew:\n    pass\n" + ("# filler\n" * 2000),
            },
            retrieved_experience={
                "failure_analyses": [
                    {"error_type": "compile_error", "error_message": "missing ModelNew", "large_log": "x" * 5000}
                    for _ in range(8)
                ],
                "successes": [{"candidate_id": f"relu-c{i}", "performance": {"latency": i}} for i in range(8)],
            },
            repair_feedback={
                "stage": "evaluate_candidate",
                "payload": {
                    "status": "correctness_failed",
                    "failure_summary": {
                        "error_type": "correctness_error",
                        "error_message": "ModelNew not found",
                    },
                },
            },
            agent_decision={
                "next_action": "repair",
                "strategy": "repair_interface_contract",
                "seed_candidate_ids": ["relu-c000"],
                "variation_operator_id": "repair_interface_contract",
                "operator_application": {
                    "operator_id": "repair_interface_contract",
                    "operator_type": "repair",
                    "target_candidate_ids": ["relu-c000"],
                    "baseline_candidate_id": "relu-c000",
                },
            },
            selection_summary={"best_correct_candidate_id": "relu-c000"},
        )

        view = build_agent_context_view("generator", evidence_packet=packet)

        self.assertEqual(view["schema_version"], "agent_context_view_v1")
        self.assertEqual(view["role"], "generator")
        self.assertEqual(view["must_read"]["task_name"], "relu")
        self.assertEqual(view["must_read"]["action"], "repair")
        self.assertEqual(view["must_read"]["operator_id"], "repair_interface_contract")
        self.assertEqual(view["must_read"]["target_candidate_ids"], ["relu-c000"])
        self.assertEqual(view["must_read"]["safe_baseline_candidate_id"], "relu-c000")
        self.assertEqual(view["must_read"]["current_failure"]["error_message"], "ModelNew not found")
        self.assertIn("parent_candidate_code", view["role_view"]["generator"])
        self.assertLess(len(view["role_view"]["generator"]["experience_summary"]["failure_analyses"]), 8)
        self.assertIn("evidence_packet", view["evidence_refs"])
        self.assertLess(len(json.dumps(view)), len(json.dumps(packet)))

    def test_generator_context_uses_candidate_interface_not_reference_baseline(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "relu",
                "task_family": "activation",
                "language": "triton",
                "contracts": {
                    "manifest": {
                        "task_name": "relu",
                        "baseline": {"eval_target": "Model"},
                    }
                },
            }
        )

        view = build_agent_context_view("generator", evidence_packet=packet)

        self.assertEqual(view["must_read"]["required_interface"], "ModelNew")
        self.assertEqual(view["role_view"]["generator"]["contract_summary"]["required_interface"], "ModelNew")
        self.assertEqual(view["role_view"]["generator"]["contract_summary"]["reference_interface"], "Model")

    def test_generator_context_includes_kernel_target_contract(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "language": "triton",
                "contracts": {
                    "manifest": {
                        "task_name": "local_sum_shard_pack",
                        "target_contract": {
                            "schema_version": "optimization_target_contract_v1",
                            "target": {"id": "local_sum_shard_pack", "granularity": "kernel"},
                            "boundary": {
                                "inputs": [
                                    {
                                        "name": "x",
                                        "shape": ["batch", "shards", "width"],
                                        "concrete_shape": [4, 8, 16],
                                        "dtype": "float32",
                                    }
                                ],
                                "outputs": [
                                    {
                                        "name": "out",
                                        "shape": ["shards", "batch"],
                                        "concrete_shape": [8, 4],
                                        "dtype": "float32",
                                    }
                                ],
                            },
                            "reference": {
                                "interface": "Model",
                                "expression": "x.sum(dim=-1).transpose(0, 1).contiguous()",
                            },
                            "optimization": {
                                "objective": "latency",
                                "forbidden_changes": ["change_output_shape", "change_reduction_axis"],
                            },
                        },
                    }
                },
            }
        )

        view = build_agent_context_view("generator", evidence_packet=packet)

        self.assertEqual(view["must_read"]["target_granularity"], "kernel")
        self.assertEqual(view["must_read"]["reference_expression"], "x.sum(dim=-1).transpose(0, 1).contiguous()")
        contract = view["role_view"]["generator"]["contract_summary"]["target_contract"]
        self.assertEqual(contract["boundary"]["outputs"][0]["concrete_shape"], [8, 4])
        self.assertIn("change_reduction_axis", contract["optimization"]["forbidden_changes"])

    def test_generator_context_separates_record_failure_from_kernel_failure(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "relu",
                "task_family": "activation",
                "language": "triton",
                "contracts": {"manifest": {"task_name": "relu"}},
            },
            repair_feedback={
                "ok": False,
                "stage": "record_result",
                "error": "missing candidate_id in persisted record",
                "payload": {"status": "record_failed"},
            },
            evaluation_snapshot={
                "ok": True,
                "stage": "evaluate_candidate",
                "payload": {"status": "success", "correctness": {"passed": True}},
            },
            record_snapshot={
                "ok": False,
                "stage": "record_result",
                "error": "missing candidate_id in persisted record",
                "payload": {"status": "record_failed"},
            },
            agent_decision={"next_action": "stop", "strategy": None},
        )

        view = build_agent_context_view("generator", evidence_packet=packet)

        self.assertIsNone(view["must_read"]["current_failure"])
        self.assertIsNone(view["role_view"]["generator"]["exact_failure"])
        self.assertEqual(view["must_read"]["harness_diagnostics"][0]["stage"], "record_result")
        self.assertFalse(view["must_read"]["harness_diagnostics"][0]["kernel_mutation_target"])

    def test_build_agent_context_view_is_role_specific(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "transpose_last_two_dims",
                "task_family": "communication",
                "language": "triton",
                "contracts": {"manifest": {"dtype": "float32"}},
            },
            candidate_summary={
                "total_candidates": 5,
                "best_correct_candidate_id": "transpose_last_two_dims-c000",
                "active_candidate_ids": ["a", "b", "c", "d"],
            },
            critic_feedback={"next_action": "optimize", "error_type": None},
            agent_decision={
                "next_action": "optimize",
                "variation_operator_id": "triton_block_shape_mutation",
            },
            population_summary={"has_correct_candidate": True, "best_correct_candidate_id": "transpose_last_two_dims-c000"},
            selection_summary={"seed_candidate_ids": ["transpose_last_two_dims-c000"]},
        )

        critic_view = build_agent_context_view("critic", evidence_packet=packet)
        planner_view = build_agent_context_view("planner", evidence_packet=packet)

        self.assertIn("critic", critic_view["role_view"])
        self.assertIn("planner", planner_view["role_view"])
        self.assertIn("evaluation_summary", critic_view["role_view"]["critic"])
        self.assertIn("population_summary", planner_view["role_view"]["planner"])
        self.assertNotIn("population_summary", critic_view["role_view"]["critic"])
        self.assertNotIn("evaluation_summary", planner_view["role_view"]["planner"])

    def test_planner_context_includes_compact_lineage_state_machine(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "language": "triton",
            },
            critic_feedback={"next_action": "optimize"},
            population_summary={
                "has_correct_candidate": True,
                "best_correct_candidate_id": "local_sum_shard_pack-c002",
                "lineage_state": {
                    "schema_version": "lineage_state_machine_v1",
                    "best_to_continue_candidate_id": "local_sum_shard_pack-c000",
                    "transition_summary": {
                        "excluded_candidate_ids": ["local_sum_shard_pack-c002", "local_sum_shard_pack-c003"],
                        "held_candidate_ids": ["local_sum_shard_pack-c004"],
                    },
                    "candidates": {
                        "local_sum_shard_pack-c000": {"lineage_state": "active_frontier"},
                        "local_sum_shard_pack-c002": {"lineage_state": "excluded_branch_root"},
                        "local_sum_shard_pack-c003": {
                            "lineage_state": "excluded_descendant",
                            "blocked_by_candidate_id": "local_sum_shard_pack-c002",
                        },
                        "local_sum_shard_pack-c004": {"lineage_state": "held_for_rebenchmark"},
                        "local_sum_shard_pack-c005": {
                            "lineage_state": "promoted",
                            "promotion_evidence_state": "single_paired_improved",
                            "promotion_ready": False,
                            "baseline_claim_ready": False,
                            "paired_stable_relative_improved": True,
                            "relative_speedup_mean": 1.21,
                            "paired_improved_count": 2,
                            "paired_rejected_count": 0,
                            "promotion_evidence_event_count": 2,
                            "latest_rebenchmark_iteration": 3,
                            "historical_parent_candidate_id": "local_sum_shard_pack-c028",
                            "historical_parent_latency_mean": 0.031,
                            "candidate_latency_mean": 0.056,
                        },
                    },
                },
                "optimization_state_machine": {
                    "schema_version": "optimization_state_machine_v1",
                    "state_domains": [
                        "candidate_lineage",
                        "promotion_evidence",
                        "population_frontier",
                        "continuation",
                        "benchmark_gate",
                        "agent_loop",
                        "resource_request",
                    ],
                    "population_state": "has_active_frontier",
                    "continuation_state": "continue_from_best_to_continue",
                    "benchmark_gate_state": "single_paired_improved",
                    "agent_loop_state": "ready_for_next_agent_step",
                    "resource_request_state": "not_requested",
                    "best_to_continue_candidate_id": "local_sum_shard_pack-c000",
                    "unsafe_candidate_ids": ["local_sum_shard_pack-c002"],
                    "promotion_state_counts": {"single_paired_improved": 1},
                    "candidate_lineage_state_counts": {"active_frontier": 1},
                },
            },
            selection_summary={"seed_candidate_ids": ["local_sum_shard_pack-c000"]},
        )

        planner_view = build_agent_context_view("planner", evidence_packet=packet)
        population_summary = planner_view["role_view"]["planner"]["population_summary"]
        lineage_state = population_summary["lineage_state"]
        machine = population_summary["optimization_state_machine"]

        self.assertEqual(lineage_state["best_to_continue_candidate_id"], "local_sum_shard_pack-c000")
        self.assertIn("local_sum_shard_pack-c002", lineage_state["transition_summary"]["excluded_candidate_ids"])
        self.assertEqual(
            lineage_state["candidates"]["local_sum_shard_pack-c003"]["lineage_state"],
            "excluded_descendant",
        )
        self.assertEqual(
            lineage_state["candidates"]["local_sum_shard_pack-c005"]["promotion_evidence_state"],
            "single_paired_improved",
        )
        self.assertEqual(lineage_state["candidates"]["local_sum_shard_pack-c005"]["relative_speedup_mean"], 1.21)
        self.assertEqual(lineage_state["candidates"]["local_sum_shard_pack-c005"]["paired_improved_count"], 2)
        self.assertEqual(lineage_state["candidates"]["local_sum_shard_pack-c005"]["latest_rebenchmark_iteration"], 3)
        self.assertEqual(
            lineage_state["candidates"]["local_sum_shard_pack-c005"]["historical_parent_candidate_id"],
            "local_sum_shard_pack-c028",
        )
        self.assertEqual(lineage_state["candidates"]["local_sum_shard_pack-c005"]["candidate_latency_mean"], 0.056)
        self.assertEqual(machine["schema_version"], "optimization_state_machine_v1")
        self.assertEqual(machine["continuation_state"], "continue_from_best_to_continue")
        self.assertEqual(machine["benchmark_gate_state"], "single_paired_improved")
        self.assertIn("promotion_evidence", machine["state_domains"])

    def test_planner_context_includes_agent_facing_performance_profile(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "language": "triton",
            },
            critic_feedback={"next_action": "optimize"},
            optimization_feedback={
                "performance_profile": {
                    "schema_version": "performance_profile_v1",
                    "agent_summary": {
                        "current_candidate_latency": 0.0456,
                        "safe_baseline_latency": 0.060,
                        "recommended_next": "continue_from_safe_baseline_or_switch_operator",
                    },
                    "promotion_readiness": {
                        "ready": False,
                        "blockers": ["paired_measurement_unstable"],
                    },
                }
            },
        )

        view = build_agent_context_view("planner", evidence_packet=packet)

        profile = view["role_view"]["planner"]["performance_profile"]
        self.assertEqual(profile["schema_version"], "performance_profile_v1")
        self.assertEqual(profile["promotion_readiness"]["blockers"], ["paired_measurement_unstable"])
        self.assertEqual(profile["agent_summary"]["current_candidate_latency"], 0.0456)

    def test_context_includes_performance_profile_from_optimization_plan_when_feedback_is_absent(self):
        packet = build_evidence_packet(
            task_context={
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "language": "triton",
            },
            optimization_plan={
                "baseline_candidate_id": "local_sum_shard_pack-c000",
                "performance_profile": {
                    "schema_version": "performance_profile_v1",
                    "workload_signal": {
                        "schema_version": "workload_signal_profile_v1",
                        "workload_scale": "tiny",
                    },
                    "agent_summary": {
                        "benchmark_guidance": "use_scaled_workload_or_hardened_pair_rebenchmark_before_promotion",
                    },
                },
            },
        )

        planner_view = build_agent_context_view("planner", evidence_packet=packet)
        generator_view = build_agent_context_view("generator", evidence_packet=packet)

        planner_profile = planner_view["role_view"]["planner"]["performance_profile"]
        generator_profile = generator_view["role_view"]["generator"]["performance_profile"]
        self.assertEqual(planner_profile["workload_signal"]["workload_scale"], "tiny")
        self.assertEqual(generator_profile["workload_signal"]["workload_scale"], "tiny")
        self.assertEqual(
            generator_profile["agent_summary"]["benchmark_guidance"],
            "use_scaled_workload_or_hardened_pair_rebenchmark_before_promotion",
        )


if __name__ == "__main__":
    unittest.main()
