import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_agent.task_optimizer import optimize_task_session, prepare_next_optimization_state


def _local_reduce_operator_application(operator_id, candidate_id, *, search_step=0, num_warps=1, num_stages=3):
    program_mapping = (
        "one_program_per_shard"
        if operator_id == "triton_local_reduce_pack_one_program_per_shard"
        else "single_program_full_tensor"
    )
    params = {
        "block_b": 4,
        "block_w": 16,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "program_mapping": program_mapping,
        "search_step": search_step,
    }
    if operator_id == "triton_local_reduce_pack_single_program":
        params["block_s"] = 8
    return {
        "schema_version": "variation_operator_application_v1",
        "operator_id": operator_id,
        "operator_type": "optimize",
        "operator_params": params,
        "target_candidate_ids": [candidate_id],
        "parent_candidate_id": candidate_id,
        "baseline_candidate_id": candidate_id,
        "next_action": "optimize",
        "task_name": "local_sum_shard_pack",
        "task_family": "communication",
        "language": "triton",
        "strategy": "local_sum_shard_pack local reduce pack",
        "status": "planned",
    }


def _write_run_state(
    path: Path,
    *,
    task_name="transpose_last_two_dims",
    best_id="candidate-c000",
    next_round_index=1,
    operator_application=None,
):
    agent_decision = None
    if operator_application:
        agent_decision = {
            "next_action": "optimize",
            "strategy": "local_sum_shard_pack local reduce pack",
            "seed_candidate_ids": [best_id],
            "rollback_candidate_id": best_id,
            "variation_operator_id": operator_application["operator_id"],
            "operator_params": operator_application["operator_params"],
            "operator_application": operator_application,
            "optimization_plan": {
                "objective": "optimize_latency",
                "baseline_candidate_id": best_id,
                "rollback_candidate_id": best_id,
                "operator_application": operator_application,
            },
        }
    payload = {
        "task_name": task_name,
        "language": "triton",
        "objective": "optimize_latency",
        "next_round_index": next_round_index,
        "terminal": True,
        "current_plan": {
            "task_name": task_name,
            "round_id": next_round_index,
            "strategy": "old strategy",
            "must_use_native_kernel": True,
            "stop": True,
            "notes": [],
        },
        "active_population_summary": {
            "task_name": task_name,
            "task_family": "communication",
            "best_correct_candidate_id": best_id,
            "correct_candidate_ids": [best_id],
        },
        "active_selection_summary": {
            "best_correct_candidate_id": best_id,
            "seed_candidate_ids": [best_id],
        },
        "candidate_store": {
            "task_name": task_name,
            "language": "triton",
            "task_family": "communication",
            "candidates": [
                {
                    "candidate_id": best_id,
                    "code": "class ModelNew: pass",
                    "status": "success",
                    "checkpoint": {"status": "success"},
                }
            ],
        },
        "history": [
            {
                "round": next_round_index - 1,
                "candidate_id": best_id,
                "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                "status": "success",
            }
        ],
    }
    if agent_decision:
        payload["active_agent_decision"] = agent_decision
        payload["agent_decision"] = agent_decision
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


class KernelAgentTaskOptimizerTests(unittest.TestCase):
    def test_prepare_next_optimization_state_reopens_terminal_state_from_best_correct(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(run_state_path, best_id="transpose_last_two_dims-c000")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )

            payload = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        self.assertFalse(payload["terminal"])
        self.assertEqual(payload["pending_origin"], "optimize")
        self.assertEqual(payload["pending_parent_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(payload["active_agent_decision"]["next_action"], "optimize")
        self.assertEqual(payload["active_agent_decision"]["seed_candidate_ids"], ["transpose_last_two_dims-c000"])
        self.assertEqual(payload["active_agent_decision"]["optimization_plan"]["baseline_candidate_id"], "transpose_last_two_dims-c000")
        self.assertFalse(payload["current_plan"]["stop"])

    def test_prepare_next_optimization_state_uses_rebenchmarked_candidate_operator_over_stale_active_decision(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c003",
                next_round_index=4,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    "local_sum_shard_pack-c000",
                    search_step=0,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 1,
                "candidate_id": "local_sum_shard_pack-c003",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c003",
                    "stable_measurement_ready": True,
                    "performance_claim_ready": False,
                    "performance_claim_reasons": ["speedup_below_threshold"],
                    "speedup_mean": 0.6774,
                    "latency_mean": 0.04596,
                },
            }
            payload["history"].append(
                {
                    "round": 3,
                    "candidate_id": "local_sum_shard_pack-c003",
                    "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                    "status": "success",
                    "candidate_plan": {
                        "operator_application": _local_reduce_operator_application(
                            "triton_local_reduce_pack_one_program_per_shard",
                            "local_sum_shard_pack-c003",
                            search_step=1,
                        )
                    },
                }
            )
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertTrue(decision["use_episode_agent"])
        self.assertNotIn("operator_application", decision)
        self.assertNotIn("variation_operator_id", decision)

    def test_prepare_next_optimization_state_uses_reflection_avoidance_to_advance_operator_search(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c020",
                next_round_index=21,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    "local_sum_shard_pack-c020",
                    search_step=0,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c020",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c020",
                    "stable_measurement_ready": False,
                    "performance_claim_ready": False,
                    "stability_reasons": ["latency_spread_ratio"],
                    "speedup_mean": 0.518,
                },
            }
            payload["history"][0]["optimization_reflection"] = {
                "schema_version": "optimization_reflection_v1",
                "candidate_id": "local_sum_shard_pack-c020",
                "operator_id": "triton_local_reduce_pack_single_program",
                "accepted": False,
                "improved": False,
                "rejection_reason": "performance_not_improved",
                "avoid_repeating": [
                    "performance_not_improved",
                    "triton_local_reduce_pack_single_program",
                    "candidate_slower_than_safe_baseline",
                ],
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertTrue(decision["use_episode_agent"])
        self.assertNotIn("operator_application", decision)
        self.assertIn("Avoid repeating prior failed operator hints", decision["strategy"])
        self.assertIn("triton_local_reduce_pack_single_program", decision["strategy"])

    def test_prepare_next_optimization_state_can_disable_memory_guidance_for_ablation(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c020",
                next_round_index=21,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    "local_sum_shard_pack-c020",
                    search_step=0,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c020",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c020",
                    "stable_measurement_ready": False,
                    "performance_claim_ready": False,
                    "speedup_mean": 0.518,
                },
            }
            payload["history"][0]["optimization_reflection"] = {
                "schema_version": "optimization_reflection_v1",
                "candidate_id": "local_sum_shard_pack-c020",
                "operator_id": "triton_local_reduce_pack_single_program",
                "accepted": False,
                "improved": False,
                "rejection_reason": "performance_not_improved",
                "avoid_repeating": [
                    "performance_not_improved",
                    "triton_local_reduce_pack_single_program",
                ],
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
                memory_guidance=False,
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertTrue(decision["use_episode_agent"])
        self.assertNotIn("operator_application", decision)
        self.assertNotIn("Avoid repeating prior failed operator hints", decision["strategy"])

    def test_prepare_next_optimization_state_uses_parent_when_latest_paired_gate_rejects_best_correct(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c003",
                next_round_index=4,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_one_program_per_shard",
                    "local_sum_shard_pack-c003",
                    search_step=1,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["candidate_store"]["candidates"].append(
                {
                    "candidate_id": "local_sum_shard_pack-c000",
                    "code": "class ModelNew: pass",
                    "status": "success",
                    "checkpoint": {"status": "success"},
                }
            )
            payload["history"].append(
                {
                    "round": 3,
                    "candidate_id": "local_sum_shard_pack-c003",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                    "status": "success",
                    "candidate_plan": {
                        "operator_application": _local_reduce_operator_application(
                            "triton_local_reduce_pack_one_program_per_shard",
                            "local_sum_shard_pack-c003",
                            search_step=1,
                        )
                    },
                }
            )
            payload["active_candidate_ids"] = [
                "local_sum_shard_pack-c003",
                "local_sum_shard_pack-c004",
                "local_sum_shard_pack-c002",
            ]
            payload["active_selection_summary"] = {
                "best_candidate_id": "local_sum_shard_pack-c003",
                "seed_candidate_ids": [
                    "local_sum_shard_pack-c003",
                    "local_sum_shard_pack-c004",
                    "local_sum_shard_pack-c002",
                ],
            }
            payload["population_update"] = {
                "active_candidate_ids": [
                    "local_sum_shard_pack-c003",
                    "local_sum_shard_pack-c004",
                    "local_sum_shard_pack-c002",
                ],
                "seed_candidate_ids": [
                    "local_sum_shard_pack-c003",
                    "local_sum_shard_pack-c004",
                    "local_sum_shard_pack-c002",
                ],
                "excluded_candidate_ids": ["local_sum_shard_pack-c001"],
            }
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c003",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c003",
                    "stable_measurement_ready": True,
                    "performance_claim_ready": False,
                    "speedup_mean": 0.64,
                },
                "paired_comparison": {
                    "schema_version": "paired_benchmark_comparison_v1",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate_id": "local_sum_shard_pack-c003",
                    "stable_relative_measurement_ready": True,
                    "stable_relative_improved": False,
                    "relative_improvement_reasons": ["pairwise_win_rate_below_threshold"],
                },
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertEqual(decision["seed_candidate_ids"], ["local_sum_shard_pack-c000"])
        self.assertEqual(decision["rollback_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["optimization_plan"]["baseline_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(prepared["pending_parent_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["continuation_policy"]["best_correct_candidate_id"], "local_sum_shard_pack-c003")
        self.assertEqual(decision["continuation_policy"]["continuation_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["continuation_policy"]["reason"], "paired_relative_improvement_rejected")
        self.assertEqual(
            decision["excluded_candidate_ids"],
            [
                "local_sum_shard_pack-c001",
                "local_sum_shard_pack-c002",
                "local_sum_shard_pack-c003",
                "local_sum_shard_pack-c004",
            ],
        )
        self.assertEqual(decision["optimization_plan"]["excluded_candidate_ids"], decision["excluded_candidate_ids"])

    def test_prepare_next_optimization_state_keeps_rejected_descendant_memory_after_rollback(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c022",
                next_round_index=23,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    "local_sum_shard_pack-c000",
                    search_step=0,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["candidate_store"]["candidates"].append(
                {
                    "candidate_id": "local_sum_shard_pack-c000",
                    "code": "class ModelNew: pass",
                    "status": "success",
                    "checkpoint": {"status": "success"},
                }
            )
            payload["history"].append(
                {
                    "round": 22,
                    "candidate_id": "local_sum_shard_pack-c022",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                    "status": "success",
                    "candidate_plan": {
                        "operator_application": _local_reduce_operator_application(
                            "triton_local_reduce_pack_single_program",
                            "local_sum_shard_pack-c022",
                            search_step=0,
                        )
                    },
                    "optimization_reflection": {
                        "schema_version": "optimization_reflection_v1",
                        "candidate_id": "local_sum_shard_pack-c022",
                        "operator_id": "triton_local_reduce_pack_single_program",
                        "accepted": False,
                        "improved": False,
                        "rejection_reason": "performance_not_improved",
                        "avoid_repeating": [
                            "performance_not_improved",
                            "triton_local_reduce_pack_single_program",
                        ],
                    },
                }
            )
            payload["active_population_summary"] = {
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "best_correct_candidate_id": "local_sum_shard_pack-c022",
                "correct_candidate_ids": ["local_sum_shard_pack-c000", "local_sum_shard_pack-c022"],
            }
            payload["active_selection_summary"] = {
                "best_candidate_id": "local_sum_shard_pack-c022",
                "best_correct_candidate_id": "local_sum_shard_pack-c022",
                "seed_candidate_ids": ["local_sum_shard_pack-c022", "local_sum_shard_pack-c000"],
            }
            payload["population_update"] = {
                "active_candidate_ids": ["local_sum_shard_pack-c022", "local_sum_shard_pack-c000"],
                "seed_candidate_ids": ["local_sum_shard_pack-c022", "local_sum_shard_pack-c000"],
                "excluded_candidate_ids": [],
            }
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c022",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c022",
                    "stable_measurement_ready": False,
                    "performance_claim_ready": False,
                    "latency_mean": 0.0601,
                    "speedup_mean": 0.51,
                },
                "paired_comparison": {
                    "schema_version": "paired_benchmark_comparison_v1",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate_id": "local_sum_shard_pack-c022",
                    "stable_relative_measurement_ready": True,
                    "stable_relative_improved": False,
                    "relative_speedup_mean": 0.842993,
                    "pairwise_win_rate": 0.0,
                    "relative_improvement_reasons": ["pairwise_win_rate_below_threshold"],
                },
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertEqual(decision["seed_candidate_ids"], ["local_sum_shard_pack-c000"])
        self.assertEqual(decision["rollback_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["continuation_policy"]["continuation_candidate_id"], "local_sum_shard_pack-c000")
        self.assertTrue(decision["use_episode_agent"])
        self.assertNotIn("operator_application", decision)
        self.assertNotIn("agent_thoughts", decision)
        self.assertEqual(
            decision["rollback_surviving_memory"]["memory_candidate_id"],
            "local_sum_shard_pack-c022",
        )
        self.assertEqual(
            decision["rollback_surviving_memory"]["code_continuation_candidate_id"],
            "local_sum_shard_pack-c000",
        )

    def test_prepare_next_optimization_state_uses_paired_rejection_as_rollback_memory_without_reflection(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c022",
                next_round_index=23,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    "local_sum_shard_pack-c000",
                    search_step=0,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["candidate_store"]["candidates"].append(
                {
                    "candidate_id": "local_sum_shard_pack-c000",
                    "code": "class ModelNew: pass",
                    "status": "success",
                    "checkpoint": {"status": "success"},
                }
            )
            payload["history"].append(
                {
                    "round": 22,
                    "candidate_id": "local_sum_shard_pack-c022",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                    "status": "success",
                    "candidate_plan": {
                        "operator_application": _local_reduce_operator_application(
                            "triton_local_reduce_pack_single_program",
                            "local_sum_shard_pack-c022",
                            search_step=0,
                        )
                    },
                }
            )
            payload["active_population_summary"] = {
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "best_correct_candidate_id": "local_sum_shard_pack-c022",
                "correct_candidate_ids": ["local_sum_shard_pack-c000", "local_sum_shard_pack-c022"],
            }
            payload["active_selection_summary"] = {
                "best_candidate_id": "local_sum_shard_pack-c022",
                "best_correct_candidate_id": "local_sum_shard_pack-c022",
                "seed_candidate_ids": ["local_sum_shard_pack-c022", "local_sum_shard_pack-c000"],
            }
            payload["population_update"] = {
                "active_candidate_ids": ["local_sum_shard_pack-c022", "local_sum_shard_pack-c000"],
                "seed_candidate_ids": ["local_sum_shard_pack-c022", "local_sum_shard_pack-c000"],
                "excluded_candidate_ids": [],
            }
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c022",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c022",
                    "stable_measurement_ready": False,
                    "performance_claim_ready": False,
                    "latency_mean": 0.061067,
                    "speedup_mean": 0.542667,
                },
                "paired_comparison": {
                    "schema_version": "paired_benchmark_comparison_v1",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate_id": "local_sum_shard_pack-c022",
                    "stable_relative_measurement_ready": False,
                    "stable_relative_improved": False,
                    "relative_speedup_mean": 0.859711,
                    "pairwise_win_rate": 0.333333,
                    "relative_improvement_reasons": [
                        "parent_measurement_not_stable",
                        "candidate_measurement_not_stable",
                        "relative_speedup_below_threshold",
                        "pairwise_win_rate_below_threshold",
                    ],
                },
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertTrue(decision["use_episode_agent"])
        self.assertNotIn("operator_application", decision)
        self.assertIn("paired_relative_not_improved", decision["strategy"])
        self.assertIn("pairwise_win_rate_below_threshold", decision["strategy"])
        self.assertIn("triton_local_reduce_pack_single_program", decision["strategy"])

    def test_prepare_next_optimization_state_uses_parent_when_latest_paired_gate_is_unconfirmed(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c011",
                next_round_index=19,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_one_program_per_shard",
                    "local_sum_shard_pack-c011",
                    search_step=3,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["candidate_store"]["candidates"].append(
                {
                    "candidate_id": "local_sum_shard_pack-c000",
                    "code": "class ModelNew: pass",
                    "status": "success",
                    "checkpoint": {"status": "success"},
                }
            )
            payload["history"].append(
                {
                    "round": 18,
                    "candidate_id": "local_sum_shard_pack-c011",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                    "status": "success",
                    "candidate_plan": {
                        "operator_application": _local_reduce_operator_application(
                            "triton_local_reduce_pack_one_program_per_shard",
                            "local_sum_shard_pack-c011",
                            search_step=3,
                        )
                    },
                }
            )
            payload["active_candidate_ids"] = [
                "local_sum_shard_pack-c011",
                "local_sum_shard_pack-c000",
                "local_sum_shard_pack-c009",
            ]
            payload["active_selection_summary"] = {
                "best_candidate_id": "local_sum_shard_pack-c011",
                "best_correct_candidate_id": "local_sum_shard_pack-c011",
                "seed_candidate_ids": [
                    "local_sum_shard_pack-c011",
                    "local_sum_shard_pack-c000",
                    "local_sum_shard_pack-c009",
                ],
            }
            payload["population_update"] = {
                "active_candidate_ids": [
                    "local_sum_shard_pack-c011",
                    "local_sum_shard_pack-c000",
                    "local_sum_shard_pack-c009",
                ],
                "seed_candidate_ids": [
                    "local_sum_shard_pack-c011",
                    "local_sum_shard_pack-c000",
                    "local_sum_shard_pack-c009",
                ],
                "excluded_candidate_ids": ["local_sum_shard_pack-c002"],
            }
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c011",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c011",
                    "stable_measurement_ready": False,
                    "performance_claim_ready": False,
                    "latency_mean": 0.055117,
                    "speedup_mean": 0.682667,
                },
                "paired_comparison": {
                    "schema_version": "paired_benchmark_comparison_v1",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate_id": "local_sum_shard_pack-c011",
                    "stable_relative_measurement_ready": False,
                    "stable_relative_improved": False,
                    "relative_speedup_mean": 1.139086,
                    "relative_improvement_reasons": [
                        "parent_measurement_not_stable",
                        "candidate_measurement_not_stable",
                    ],
                },
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertEqual(decision["seed_candidate_ids"], ["local_sum_shard_pack-c000"])
        self.assertEqual(decision["rollback_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["optimization_plan"]["baseline_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["continuation_policy"]["best_correct_candidate_id"], "local_sum_shard_pack-c011")
        self.assertEqual(decision["continuation_policy"]["continuation_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["continuation_policy"]["reason"], "paired_relative_improvement_unconfirmed")
        self.assertEqual(
            decision["excluded_candidate_ids"],
            [
                "local_sum_shard_pack-c002",
                "local_sum_shard_pack-c009",
                "local_sum_shard_pack-c011",
            ],
        )

    def test_prepare_next_optimization_state_populates_baseline_metrics_for_safe_candidate(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c012",
                next_round_index=14,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_one_program_per_shard",
                    "local_sum_shard_pack-c012",
                    search_step=2,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["candidate_store"]["candidates"][0]["checkpoint"] = {
                "kind": "correct",
                "candidate_id": "local_sum_shard_pack-c012",
                "generation_round": 12,
                "status": "success",
                "latency": 0.0543,
                "speedup": 0.571,
                "effective_bandwidth_gbps": 0.042,
            }
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c012",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c012",
                    "stable_measurement_ready": True,
                    "performance_claim_ready": False,
                    "latency_mean": 0.083583,
                    "speedup_mean": 0.3755,
                },
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        plan = prepared["active_agent_decision"]["optimization_plan"]
        self.assertEqual(plan["baseline_candidate_id"], "local_sum_shard_pack-c012")
        self.assertEqual(plan["baseline_metrics"]["latency"], 0.083583)
        self.assertEqual(plan["baseline_metrics"]["speedup"], 0.3755)
        self.assertEqual(plan["baseline_metrics"]["effective_bandwidth_gbps"], 0.042)
        self.assertEqual(plan["workload_profile"]["input_shape"], [4, 8, 16])
        self.assertEqual(plan["workload_profile"]["output_shape"], [8, 4])
        self.assertEqual(plan["workload_profile"]["total_input_elements"], 512)
        self.assertEqual(plan["workload_profile"]["total_output_elements"], 32)
        profile = plan["performance_profile"]
        self.assertEqual(profile["schema_version"], "performance_profile_v1")
        self.assertEqual(profile["workload_signal"]["workload_scale"], "tiny")
        self.assertTrue(profile["workload_signal"]["launch_overhead_sensitive"])

    def test_prepare_next_optimization_state_keeps_latency_metric_for_train_then_optimize_objective(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c000",
                next_round_index=2,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    "local_sum_shard_pack-c000",
                    search_step=0,
                ),
            )

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="train_then_optimize",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        plan = prepared["active_agent_decision"]["optimization_plan"]
        self.assertEqual(plan["objective"], "train_then_optimize")
        self.assertEqual(plan["primary_metric"], "latency")

    def test_prepare_next_optimization_state_uses_workload_signal_to_jump_to_tiny_static_operator(self):
        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c025",
                next_round_index=26,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_one_program_per_shard",
                    "local_sum_shard_pack-c025",
                    search_step=3,
                ),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["candidate_store"]["candidates"].append(
                {
                    "candidate_id": "local_sum_shard_pack-c000",
                    "code": "class ModelNew: pass",
                    "status": "success",
                    "checkpoint": {"status": "success"},
                }
            )
            payload["history"].append(
                {
                    "round": 25,
                    "candidate_id": "local_sum_shard_pack-c025",
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                    "status": "success",
                    "candidate_plan": {
                        "operator_application": _local_reduce_operator_application(
                            "triton_local_reduce_pack_one_program_per_shard",
                            "local_sum_shard_pack-c025",
                            search_step=3,
                            num_warps=1,
                            num_stages=2,
                        )
                    },
                }
            )
            payload["active_population_summary"] = {
                "task_name": "local_sum_shard_pack",
                "task_family": "communication",
                "best_correct_candidate_id": "local_sum_shard_pack-c025",
                "correct_candidate_ids": ["local_sum_shard_pack-c000", "local_sum_shard_pack-c025"],
            }
            payload["latest_rebenchmark"] = {
                "schema_version": "task_optimizer_rebenchmark_v1",
                "iteration": 0,
                "candidate_id": "local_sum_shard_pack-c025",
                "summary": {
                    "candidate_id": "local_sum_shard_pack-c025",
                    "stable_measurement_ready": True,
                    "performance_claim_ready": False,
                    "latency_mean": 0.045067,
                    "speedup_mean": 0.698833,
                },
                "paired_comparison": {
                    "parent_candidate_id": "local_sum_shard_pack-c000",
                    "candidate_id": "local_sum_shard_pack-c025",
                    "stable_relative_measurement_ready": True,
                    "stable_relative_improved": False,
                    "relative_improvement_reasons": [
                        "pairwise_relative_speedup_lower_bound_below_threshold",
                    ],
                },
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")

            updated = prepare_next_optimization_state(
                run_state_path,
                objective="optimize_latency",
                language="triton",
            )
            prepared = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertTrue(updated)
        decision = prepared["active_agent_decision"]
        self.assertTrue(decision["use_episode_agent"])
        self.assertNotIn("operator_application", decision)
        self.assertIn("workload_profile", decision["optimization_plan"])

    def test_optimize_task_session_continues_same_task_until_iteration_budget(self):
        calls = []

        def fake_run_task(task_name, model, **kwargs):
            calls.append({"task_name": task_name, "model": model, **kwargs})
            run_state_path = Path(kwargs["run_state_path"])
            candidate_id = f"{task_name}-c{len(calls) - 1:03d}"
            _write_run_state(
                run_state_path,
                task_name=task_name,
                best_id=candidate_id,
                next_round_index=len(calls),
            )
            return {
                "final_status": "success",
                "round_count": len(calls),
                "active_selection_summary": {"best_correct_candidate_id": candidate_id},
                "optimization_state": {"best_correct_candidate_id": candidate_id},
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][0]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "smoke_only",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.9,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            result = optimize_task_session(
                task_name="transpose_last_two_dims",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=2,
                rounds_per_iteration=1,
                run_state_path=Path(temp_dir) / "run_state.json",
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )

        self.assertEqual(result["schema_version"], "task_optimize_session_v1")
        self.assertEqual(result["session_status"], "budget_exhausted")
        self.assertEqual(result["run_status"], "ran")
        self.assertEqual(result["best_correct_status"], "available")
        self.assertEqual(result["optimization_attempt_status"], "budget_exhausted")
        self.assertEqual(result["performance_improvement_status"], "not_improved")
        self.assertEqual(result["iteration_count"], 2)
        self.assertEqual([call["task_name"] for call in calls], ["transpose_last_two_dims", "transpose_last_two_dims"])
        self.assertFalse(calls[0]["resume"])
        self.assertTrue(calls[1]["resume"])
        self.assertEqual(calls[1]["max_rounds"], 2)

    def test_optimize_task_session_resume_budget_starts_from_existing_round_index(self):
        calls = []

        def fake_run_task(task_name, model, **kwargs):
            calls.append({"task_name": task_name, "model": model, **kwargs})
            run_state_path = Path(kwargs["run_state_path"])
            _write_run_state(
                run_state_path,
                task_name=task_name,
                best_id=f"{task_name}-c005",
                next_round_index=kwargs["max_rounds"],
            )
            return {
                "final_status": "success",
                "round_count": kwargs["max_rounds"],
                "optimization_state": {"best_correct_candidate_id": f"{task_name}-c005"},
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][0]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.9,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            _write_run_state(
                run_state_path,
                task_name="local_sum_shard_pack",
                best_id="local_sum_shard_pack-c004",
                next_round_index=5,
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_one_program_per_shard",
                    "local_sum_shard_pack-c004",
                    search_step=3,
                ),
            )
            optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=2,
                run_state_path=run_state_path,
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )

        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["resume"])
        self.assertEqual(calls[0]["max_rounds"], 7)

    def test_optimize_task_session_uses_rebenchmark_to_advance_local_reduce_pack_search(self):
        calls = []
        prepared_resume_decisions = []

        def fake_run_task(task_name, model, **kwargs):
            calls.append({"task_name": task_name, "model": model, **kwargs})
            run_state_path = Path(kwargs["run_state_path"])
            if kwargs["resume"]:
                prepared_payload = json.loads(run_state_path.read_text(encoding="utf-8"))
                prepared_resume_decisions.append(prepared_payload["active_agent_decision"])
            candidate_id = f"{task_name}-c{len(calls) - 1:03d}"
            _write_run_state(
                run_state_path,
                task_name=task_name,
                best_id=candidate_id,
                next_round_index=len(calls),
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    candidate_id,
                    search_step=0,
                ),
            )
            return {
                "final_status": "success",
                "round_count": len(calls),
                "active_selection_summary": {"best_correct_candidate_id": candidate_id},
                "optimization_state": {"best_correct_candidate_id": candidate_id},
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][0]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "summary_path": str(Path(kwargs["output_dir"]) / "summary.json"),
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.661,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            result = optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=2,
                rounds_per_iteration=1,
                run_state_path=run_state_path,
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )
            persisted_run_state = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertEqual(result["session_status"], "budget_exhausted")
        self.assertEqual(len(prepared_resume_decisions), 1)
        decision = prepared_resume_decisions[0]
        self.assertTrue(decision["use_episode_agent"])
        self.assertNotIn("variation_operator_id", decision)
        self.assertNotIn("operator_params", decision)
        self.assertNotIn("operator_application", decision)
        self.assertNotIn("operator_application", decision["optimization_plan"])
        self.assertEqual(decision["latest_rebenchmark"]["candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(decision["optimization_plan"]["latest_rebenchmark"]["summary"]["speedup_mean"], 0.661)
        self.assertEqual(
            [entry["candidate_id"] for entry in persisted_run_state["rebenchmark_history"]],
            ["local_sum_shard_pack-c000", "local_sum_shard_pack-c001"],
        )

    def test_optimize_task_session_preserves_rebenchmark_history_across_cli_resume_invocations(self):
        calls = []

        def fake_run_task(task_name, model, **kwargs):
            calls.append(kwargs)
            run_state_path = Path(kwargs["run_state_path"])
            candidate_id = f"{task_name}-c{len(calls) - 1:03d}"
            _write_run_state(
                run_state_path,
                task_name=task_name,
                best_id=candidate_id,
                next_round_index=len(calls),
                operator_application=_local_reduce_operator_application(
                    "triton_local_reduce_pack_single_program",
                    candidate_id,
                    search_step=0,
                ),
            )
            return {
                "final_status": "success",
                "round_count": len(calls),
                "optimization_state": {"best_correct_candidate_id": candidate_id},
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][0]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "summary_path": str(Path(kwargs["output_dir"]) / "summary.json"),
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.5 + len(calls) / 100,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=2,
                rounds_per_iteration=1,
                run_state_path=run_state_path,
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )
            optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=3,
                run_state_path=run_state_path,
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )
            persisted_run_state = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertEqual(
            [entry["candidate_id"] for entry in persisted_run_state["rebenchmark_history"]],
            ["local_sum_shard_pack-c000", "local_sum_shard_pack-c001", "local_sum_shard_pack-c002"],
        )

    def test_optimize_task_session_rebenchmarks_parent_and_candidate_as_pair_when_parent_is_available(self):
        benchmark_calls = []

        def fake_run_task(task_name, model, **kwargs):
            run_state_path = Path(kwargs["run_state_path"])
            payload = {
                "task_name": task_name,
                "language": "triton",
                "objective": "optimize_latency",
                "next_round_index": 2,
                "terminal": True,
                "active_population_summary": {
                    "task_name": task_name,
                    "task_family": "communication",
                    "best_correct_candidate_id": f"{task_name}-c001",
                    "correct_candidate_ids": [f"{task_name}-c000", f"{task_name}-c001"],
                },
                "active_selection_summary": {"best_correct_candidate_id": f"{task_name}-c001"},
                "history": [
                    {
                        "round": 0,
                        "candidate_id": f"{task_name}-c000",
                        "candidate": {"ok": True, "payload": {"code": "parent-code"}},
                        "status": "success",
                    },
                    {
                        "round": 1,
                        "candidate_id": f"{task_name}-c001",
                        "parent_candidate_id": f"{task_name}-c000",
                        "candidate": {"ok": True, "payload": {"code": "child-code"}},
                        "status": "success",
                    },
                ],
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")
            return {
                "final_status": "success",
                "round_count": 2,
                "optimization_state": {"best_correct_candidate_id": f"{task_name}-c001"},
            }

        def fake_benchmark(**kwargs):
            benchmark_calls.append(kwargs)
            candidate_ids = [candidate["candidate_id"] for candidate in kwargs["candidates"]]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "summary_path": str(Path(kwargs["output_dir"]) / "summary.json"),
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": candidate_id.endswith("c001"),
                        "performance_claim_reasons": [] if candidate_id.endswith("c001") else ["speedup_below_threshold"],
                        "speedup_mean": 1.25 if candidate_id.endswith("c001") else 1.0,
                    }
                    for candidate_id in candidate_ids
                },
                "paired_comparison": {
                    "schema_version": "paired_benchmark_comparison_v1",
                    "parent_candidate_id": f"{kwargs['task_name']}-c000",
                    "candidate_id": f"{kwargs['task_name']}-c001",
                    "relative_speedup_mean": 1.25,
                    "relative_speedup_median": 1.2,
                    "stable_relative_measurement_ready": True,
                    "stable_relative_improved": True,
                    "relative_improvement_reasons": [],
                },
            }

        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            result = optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=2,
                run_state_path=run_state_path,
                artifacts_root=Path(temp_dir) / "artifacts",
                benchmark_warmup_repeats=2,
                benchmark_trim_fraction=0.2,
                benchmark_min_pairwise_win_rate=0.8,
                benchmark_min_pairwise_relative_speedup=1.0,
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )
            persisted_run_state = json.loads(run_state_path.read_text(encoding="utf-8"))

        self.assertEqual(
            [candidate["candidate_id"] for candidate in benchmark_calls[0]["candidates"]],
            ["local_sum_shard_pack-c000", "local_sum_shard_pack-c001"],
        )
        self.assertEqual(benchmark_calls[0]["paired_parent_candidate_id"], "local_sum_shard_pack-c000")
        self.assertEqual(benchmark_calls[0]["paired_candidate_id"], "local_sum_shard_pack-c001")
        self.assertEqual(benchmark_calls[0]["warmup_repeats"], 2)
        self.assertEqual(benchmark_calls[0]["trim_fraction"], 0.2)
        self.assertEqual(benchmark_calls[0]["min_pairwise_win_rate"], 0.8)
        self.assertEqual(benchmark_calls[0]["min_pairwise_relative_speedup"], 1.0)
        self.assertTrue(result["benchmarks"][0]["paired_comparison"]["stable_relative_improved"])
        self.assertTrue(result["events"][0]["paired_stable_relative_improved"])
        self.assertEqual(result["events"][0]["paired_relative_speedup_mean"], 1.25)
        self.assertTrue(persisted_run_state["latest_rebenchmark"]["paired_comparison"]["stable_relative_improved"])

    def test_optimize_task_session_records_paired_rebenchmark_reflection_when_gate_rejects_optimistic_inner_lesson(self):
        def fake_run_task(task_name, model, **kwargs):
            run_state_path = Path(kwargs["run_state_path"])
            candidate_id = f"{task_name}-c001"
            parent_id = f"{task_name}-c000"
            operator_application = _local_reduce_operator_application(
                "triton_local_reduce_pack_single_program",
                candidate_id,
                search_step=0,
            )
            payload = {
                "task_name": task_name,
                "language": "triton",
                "objective": "optimize_latency",
                "next_round_index": 2,
                "terminal": True,
                "active_population_summary": {
                    "task_name": task_name,
                    "task_family": "communication",
                    "best_correct_candidate_id": candidate_id,
                    "correct_candidate_ids": [parent_id, candidate_id],
                },
                "active_selection_summary": {"best_correct_candidate_id": candidate_id},
                "history": [
                    {
                        "round": 0,
                        "candidate_id": parent_id,
                        "candidate": {"ok": True, "payload": {"code": "parent-code"}},
                        "status": "success",
                    },
                    {
                        "round": 1,
                        "candidate_id": candidate_id,
                        "parent_candidate_id": parent_id,
                        "candidate": {"ok": True, "payload": {"code": "child-code"}},
                        "status": "success",
                        "candidate_plan": {"operator_application": operator_application},
                        "optimization_reflection": {
                            "schema_version": "optimization_reflection_v1",
                            "candidate_id": candidate_id,
                            "baseline_candidate_id": parent_id,
                            "parent_candidate_id": parent_id,
                            "operator_id": "triton_local_reduce_pack_single_program",
                            "operator_family": "triton_local_reduce_pack",
                            "operator_params": operator_application["operator_params"],
                            "accepted": True,
                            "improved": True,
                            "rejection_reason": None,
                            "avoid_repeating": [],
                            "lesson": "Optimistic inner measurement said this operator improved.",
                        },
                        "search_hypothesis_outcome": {
                            "schema_version": "search_hypothesis_outcome_v1",
                            "hypothesis_id": "h_optimistic_inner",
                            "candidate_id": candidate_id,
                            "outcome": "supported",
                            "reason": "candidate_improved_primary_metric",
                            "accepted": True,
                            "improved": True,
                            "expand_next": True,
                            "requires_rebenchmark": False,
                        },
                    },
                ],
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")
            return {
                "final_status": "success",
                "round_count": 2,
                "optimization_state": {"best_correct_candidate_id": candidate_id},
            }

        def fake_benchmark(**kwargs):
            task_name = kwargs["task_name"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "summary_path": str(Path(kwargs["output_dir"]) / "summary.json"),
                "candidates": {
                    f"{task_name}-c000": {
                        "candidate_id": f"{task_name}-c000",
                        "stable_measurement_ready": False,
                        "performance_claim_ready": False,
                        "latency_mean": 0.052,
                        "speedup_mean": 0.59,
                    },
                    f"{task_name}-c001": {
                        "candidate_id": f"{task_name}-c001",
                        "stable_measurement_ready": False,
                        "performance_claim_ready": False,
                        "latency_mean": 0.061,
                        "speedup_mean": 0.52,
                    },
                },
                "paired_comparison": {
                    "schema_version": "paired_benchmark_comparison_v1",
                    "parent_candidate_id": f"{task_name}-c000",
                    "candidate_id": f"{task_name}-c001",
                    "relative_speedup_mean": 0.852,
                    "pairwise_win_rate": 0.0,
                    "stable_relative_measurement_ready": False,
                    "stable_relative_improved": False,
                    "relative_improvement_reasons": [
                        "candidate_measurement_not_stable",
                        "relative_speedup_below_threshold",
                        "pairwise_win_rate_below_threshold",
                    ],
                },
            }

        optimization_records = []

        def fake_record_optimization_result(*args, **kwargs):
            optimization_records.append({"args": args, "kwargs": kwargs})
            return {
                "ok": True,
                "stage": "record_optimization_result",
                "payload": {"recorded": True},
                "error": None,
            }

        with TemporaryDirectory() as temp_dir:
            run_state_path = Path(temp_dir) / "run_state.json"
            result = optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=2,
                run_state_path=run_state_path,
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
                record_optimization_result_fn=fake_record_optimization_result,
            )
            persisted_run_state = json.loads(run_state_path.read_text(encoding="utf-8"))

        reflection = persisted_run_state["history"][-1]["paired_rebenchmark_reflection"]
        self.assertEqual(result["relative_improvement_status"], "measurement_not_stable")
        self.assertFalse(reflection["accepted"])
        self.assertFalse(reflection["improved"])
        self.assertEqual(reflection["rejection_reason"], "paired_relative_measurement_unstable")
        self.assertEqual(reflection["contradicted_by"], ["local_sum_shard_pack-c001"])
        self.assertIn("triton_local_reduce_pack_single_program", reflection["avoid_repeating"])
        self.assertIn("pairwise_win_rate_below_threshold", reflection["avoid_repeating"])
        adjusted_outcome = persisted_run_state["history"][-1]["search_hypothesis_outcome"]
        self.assertEqual(adjusted_outcome["outcome"], "inconclusive")
        self.assertEqual(adjusted_outcome["reason"], "paired_rebenchmark_measurement_unstable")
        self.assertTrue(adjusted_outcome["requires_rebenchmark"])
        self.assertTrue(adjusted_outcome["provisional_support"])
        self.assertFalse(adjusted_outcome["expand_next"])
        self.assertIn("pairwise_win_rate_below_threshold", adjusted_outcome["benchmark_stability"]["relative_improvement_reasons"])
        self.assertEqual(len(optimization_records), 1)
        recorded_kwargs = optimization_records[0]["kwargs"]
        self.assertEqual(recorded_kwargs["source"], "paired_rebenchmark")
        self.assertEqual(
            recorded_kwargs["optimization_reflection"]["search_hypothesis_outcome"]["reason"],
            "paired_rebenchmark_measurement_unstable",
        )
        self.assertEqual(
            optimization_records[0]["args"][2]["search_hypothesis_outcome"]["reason"],
            "paired_rebenchmark_measurement_unstable",
        )
        record_snapshot = persisted_run_state["history"][-1]["paired_rebenchmark_optimization_record"]
        self.assertTrue(record_snapshot["ok"])

    def test_optimize_task_session_reports_stable_relative_improvement_separately_from_baseline_claim(self):
        def fake_run_task(task_name, model, **kwargs):
            run_state_path = Path(kwargs["run_state_path"])
            payload = {
                "task_name": task_name,
                "language": "triton",
                "objective": "optimize_latency",
                "next_round_index": 2,
                "terminal": True,
                "active_population_summary": {
                    "task_name": task_name,
                    "task_family": "communication",
                    "best_correct_candidate_id": f"{task_name}-c001",
                    "correct_candidate_ids": [f"{task_name}-c000", f"{task_name}-c001"],
                },
                "history": [
                    {
                        "round": 0,
                        "candidate_id": f"{task_name}-c000",
                        "candidate": {"ok": True, "payload": {"code": "parent-code"}},
                        "status": "success",
                    },
                    {
                        "round": 1,
                        "candidate_id": f"{task_name}-c001",
                        "parent_candidate_id": f"{task_name}-c000",
                        "candidate": {"ok": True, "payload": {"code": "child-code"}},
                        "status": "success",
                    },
                ],
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")
            return {
                "final_status": "success",
                "round_count": 2,
                "optimization_state": {"best_correct_candidate_id": f"{task_name}-c001"},
            }

        def fake_benchmark(**kwargs):
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "candidates": {
                    f"{kwargs['task_name']}-c000": {
                        "candidate_id": f"{kwargs['task_name']}-c000",
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "speedup_mean": 0.58,
                    },
                    f"{kwargs['task_name']}-c001": {
                        "candidate_id": f"{kwargs['task_name']}-c001",
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.64,
                    },
                },
                "paired_comparison": {
                    "schema_version": "paired_benchmark_comparison_v1",
                    "parent_candidate_id": f"{kwargs['task_name']}-c000",
                    "candidate_id": f"{kwargs['task_name']}-c001",
                    "relative_speedup_mean": 1.1,
                    "relative_speedup_median": 1.09,
                    "stable_relative_measurement_ready": True,
                    "stable_relative_improved": True,
                    "relative_improvement_reasons": [],
                },
            }

        with TemporaryDirectory() as temp_dir:
            result = optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=2,
                run_state_path=Path(temp_dir) / "run_state.json",
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )

        self.assertEqual(result["performance_improvement_status"], "relative_improved")
        self.assertEqual(result["baseline_performance_claim_status"], "not_improved")
        self.assertEqual(result["events"][0]["paired_stable_relative_improved"], True)

    def test_optimize_task_session_records_iteration_wall_time_and_role_runtime_breakdown(self):
        def fake_run_task(task_name, model, **kwargs):
            run_state_path = Path(kwargs["run_state_path"])
            payload = {
                "task_name": task_name,
                "language": "triton",
                "objective": "optimize_latency",
                "next_round_index": 1,
                "terminal": True,
                "active_population_summary": {
                    "task_name": task_name,
                    "task_family": "communication",
                    "best_correct_candidate_id": f"{task_name}-c000",
                    "correct_candidate_ids": [f"{task_name}-c000"],
                },
                "history": [
                    {
                        "round": 0,
                        "candidate_id": f"{task_name}-c000",
                        "candidate": {"ok": True, "payload": {"code": "class ModelNew: pass"}},
                        "status": "success",
                        "agent_roles": {
                            "generator": {"status": "invoked", "runtime": {"elapsed_ms": 1200}},
                            "critic": {"status": "invoked", "runtime": {"elapsed_ms": 800}},
                            "planner": {"status": "invoked", "runtime": {"elapsed_ms": 400}},
                        },
                    }
                ],
            }
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")
            return {
                "final_status": "success",
                "round_count": 1,
                "optimization_state": {"best_correct_candidate_id": f"{task_name}-c000"},
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][-1]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.88,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            result = optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=1,
                run_state_path=Path(temp_dir) / "run_state.json",
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )

        timing = result["events"][0]["timing"]
        self.assertEqual(timing["schema_version"], "task_optimize_iteration_timing_v1")
        self.assertGreaterEqual(timing["iteration_seconds"], 0)
        self.assertGreaterEqual(timing["run_task_seconds"], 0)
        self.assertGreaterEqual(timing["benchmark_seconds"], 0)
        self.assertEqual(result["events"][0]["role_timing"]["generator"]["elapsed_ms_total"], 1200)
        self.assertEqual(result["events"][0]["role_timing"]["critic"]["elapsed_ms_total"], 800)
        self.assertEqual(result["events"][0]["role_timing"]["planner"]["elapsed_ms_total"], 400)
        self.assertGreaterEqual(result["timing"]["total_seconds"], 0)

    def test_optimize_task_session_stops_after_external_service_failure_limit(self):
        calls = []

        def fake_run_task(task_name, model, **kwargs):
            calls.append(kwargs)
            return {
                "final_status": "external_service_failed",
                "round_count": len(calls),
                "error": "Temporary failure in name resolution",
            }

        with TemporaryDirectory() as temp_dir:
            result = optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=5,
                rounds_per_iteration=1,
                external_failure_limit=2,
                run_state_path=Path(temp_dir) / "run_state.json",
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=lambda **kwargs: self.fail("benchmark should not run without a correct candidate"),
            )

        self.assertEqual(result["session_status"], "external_service_blocked")
        self.assertEqual(result["external_failure_count"], 2)
        self.assertEqual(result["provider_failure_count"], 2)
        self.assertEqual(result["run_status"], "provider_blocked")
        self.assertEqual(result["best_correct_status"], "missing")
        self.assertEqual(result["optimization_attempt_status"], "provider_failed")
        self.assertEqual(result["performance_improvement_status"], "not_measured")
        self.assertEqual(len(calls), 2)

    def test_optimize_task_session_pauses_after_provider_failure_even_with_best_correct_checkpoint(self):
        calls = []

        def fake_run_task(task_name, model, **kwargs):
            calls.append(kwargs)
            run_state_path = Path(kwargs["run_state_path"])
            _write_run_state(
                run_state_path,
                task_name=task_name,
                best_id=f"{task_name}-c000",
                next_round_index=len(calls),
            )
            payload = json.loads(run_state_path.read_text(encoding="utf-8"))
            payload["history"].append(
                {
                    "round": len(calls),
                    "candidate_id": f"{task_name}-c001",
                    "candidate": {
                        "ok": False,
                        "status": "external_service_failed",
                        "error_category": "external_service",
                        "payload": {
                            "status": "external_service_failed",
                            "error_category": "external_service",
                            "status_code": 403,
                        },
                    },
                    "status": "external_service_failed",
                }
            )
            run_state_path.write_text(json.dumps(payload), encoding="utf-8")
            return {
                "final_status": "success",
                "round_count": len(calls),
                "optimization_state": {"best_correct_candidate_id": f"{task_name}-c000"},
                "history": payload["history"],
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][0]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.72,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            result = optimize_task_session(
                task_name="local_sum_shard_pack",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=3,
                rounds_per_iteration=1,
                external_failure_limit=1,
                run_state_path=Path(temp_dir) / "run_state.json",
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["session_status"], "external_service_blocked")
        self.assertEqual(result["run_status"], "provider_blocked")
        self.assertEqual(result["best_correct_status"], "available")
        self.assertEqual(result["optimization_attempt_status"], "provider_failed")
        self.assertEqual(result["provider_failure_count"], 1)
        self.assertEqual(result["performance_improvement_status"], "not_improved")
        self.assertEqual(result["events"][0]["classification"], "external_service_failure")
        self.assertEqual(result["events"][0]["benchmark_performance_claim_ready"], False)

    def test_optimize_task_session_persists_summary_path_inside_summary_file(self):
        def fake_run_task(task_name, model, **kwargs):
            run_state_path = Path(kwargs["run_state_path"])
            _write_run_state(
                run_state_path,
                task_name=task_name,
                best_id=f"{task_name}-c000",
                next_round_index=1,
            )
            return {
                "final_status": "success",
                "round_count": 1,
                "optimization_state": {"best_correct_candidate_id": f"{task_name}-c000"},
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][0]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": True,
                        "performance_claim_reasons": [],
                        "speedup_mean": 1.2,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            result = optimize_task_session(
                task_name="transpose_last_two_dims",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=1,
                run_state_path=Path(temp_dir) / "run_state.json",
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )
            persisted = json.loads(Path(result["summary_path"]).read_text(encoding="utf-8"))

        self.assertEqual(persisted["summary_path"], result["summary_path"])

    def test_optimize_task_session_reports_best_correct_without_performance_improvement(self):
        def fake_run_task(task_name, model, **kwargs):
            run_state_path = Path(kwargs["run_state_path"])
            _write_run_state(
                run_state_path,
                task_name=task_name,
                best_id=f"{task_name}-c000",
                next_round_index=1,
            )
            return {
                "final_status": "success",
                "round_count": 1,
                "optimization_state": {"best_correct_candidate_id": f"{task_name}-c000"},
            }

        def fake_benchmark(**kwargs):
            candidate_id = kwargs["candidates"][0]["candidate_id"]
            return {
                "schema_version": "benchmark_protocol_run_v1",
                "candidates": {
                    candidate_id: {
                        "candidate_id": candidate_id,
                        "claim_readiness": "claim_ready",
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "performance_claim_reasons": ["speedup_below_threshold"],
                        "speedup_mean": 0.88,
                    }
                },
            }

        with TemporaryDirectory() as temp_dir:
            result = optimize_task_session(
                task_name="transpose_last_two_dims",
                model="llm",
                language="triton",
                objective="optimize_latency",
                max_iterations=1,
                rounds_per_iteration=1,
                run_state_path=Path(temp_dir) / "run_state.json",
                artifacts_root=Path(temp_dir) / "artifacts",
                run_task_fn=fake_run_task,
                benchmark_fn=fake_benchmark,
            )

        self.assertEqual(result["session_status"], "budget_exhausted")
        self.assertEqual(result["best_correct_candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(result["best_correct_status"], "available")
        self.assertEqual(result["optimization_attempt_status"], "budget_exhausted")
        self.assertEqual(result["performance_improvement_status"], "not_improved")
        self.assertEqual(result["events"][0]["benchmark_stable_measurement_ready"], True)
        self.assertEqual(result["events"][0]["benchmark_performance_claim_ready"], False)


if __name__ == "__main__":
    unittest.main()
