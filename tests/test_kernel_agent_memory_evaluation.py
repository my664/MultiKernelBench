import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_agent.memory_evaluation import (
    analyze_memory_ablation_pair,
    analyze_memory_ablation_set,
    analyze_memory_effect,
)


def _entry(candidate_id, operator_id, *, params=None, accepted=None, improved=None, lessons=0, roles=None):
    params = params or {"search_step": 0}
    entry = {
        "candidate_id": candidate_id,
        "status": "success",
        "candidate_plan": {
            "operator_application": {
                "operator_id": operator_id,
                "operator_params": params,
            }
        },
        "agent_thoughts": [{"role": role, "schema_version": "agent_thought_v1"} for role in (roles or [])],
        "planner_evidence_packet": {
            "experience": {
                "retrieved": {
                    "optimization_lessons": [
                        {"lesson": f"lesson {index}", "operator_id": operator_id}
                        for index in range(lessons)
                    ]
                }
            },
            "agent_trace": {
                "thoughts": [{"role": role, "schema_version": "agent_thought_v1"} for role in (roles or [])]
            },
        },
    }
    if accepted is not None:
        entry["optimization_reflection"] = {
            "schema_version": "optimization_reflection_v1",
            "candidate_id": candidate_id,
            "operator_id": operator_id,
            "operator_params": params,
            "accepted": accepted,
            "improved": improved,
            "rejection_reason": None if accepted else "performance_not_improved",
            "avoid_repeating": [] if accepted else ["performance_not_improved", operator_id],
        }
    return entry


class KernelAgentMemoryEvaluationTests(unittest.TestCase):
    def test_analyze_memory_effect_counts_lessons_thoughts_and_repeated_failed_operator(self):
        payload = {
            "task_name": "local_sum_shard_pack",
            "language": "triton",
            "history": [
                _entry(
                    "local_sum_shard_pack-c020",
                    "triton_local_reduce_pack_single_program",
                    accepted=False,
                    improved=False,
                    roles=["generator", "critic", "planner"],
                ),
                _entry(
                    "local_sum_shard_pack-c021",
                    "triton_local_reduce_pack_single_program",
                    accepted=True,
                    improved=True,
                    lessons=2,
                    roles=["generator", "optimization_analyst", "reflection", "critic", "planner"],
                ),
                _entry(
                    "local_sum_shard_pack-c022",
                    "triton_local_reduce_pack_one_program_per_shard",
                    params={"search_step": 1},
                    accepted=True,
                    improved=True,
                    lessons=3,
                    roles=["generator", "optimization_analyst", "reflection", "critic", "planner"],
                ),
            ],
        }
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "run_state.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            report = analyze_memory_effect(path)

        self.assertEqual(report["schema_version"], "memory_effect_report_v1")
        self.assertEqual(report["task_name"], "local_sum_shard_pack")
        self.assertEqual(report["history_count"], 3)
        self.assertEqual(report["planner_packets_with_lessons"], 2)
        self.assertEqual(report["entries_with_agent_thoughts"], 3)
        self.assertEqual(report["repeated_failed_operator_count"], 1)
        self.assertTrue(report["entries"][1]["repeated_previous_failed_operator"])
        self.assertFalse(report["entries"][2]["repeated_previous_failed_operator"])

    def test_analyze_memory_ablation_pair_compares_last_candidate_behavior(self):
        off_payload = {
            "task_name": "local_sum_shard_pack",
            "language": "triton",
            "history": [
                _entry(
                    "local_sum_shard_pack-c020",
                    "triton_local_reduce_pack_single_program",
                    accepted=False,
                    improved=False,
                ),
                _entry(
                    "local_sum_shard_pack-c021",
                    "triton_local_reduce_pack_single_program",
                    accepted=True,
                    improved=True,
                    lessons=0,
                ),
            ],
        }
        on_payload = {
            "task_name": "local_sum_shard_pack",
            "language": "triton",
            "history": [
                _entry(
                    "local_sum_shard_pack-c020",
                    "triton_local_reduce_pack_single_program",
                    accepted=False,
                    improved=False,
                ),
                _entry(
                    "local_sum_shard_pack-c021",
                    "triton_local_reduce_pack_one_program_per_shard",
                    params={"search_step": 1},
                    accepted=True,
                    improved=True,
                    lessons=3,
                ),
            ],
        }
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            off_dir = root / "off"
            on_dir = root / "on"
            off_dir.mkdir()
            on_dir.mkdir()
            (off_dir / "run_state.json").write_text(json.dumps(off_payload), encoding="utf-8")
            (on_dir / "run_state.json").write_text(json.dumps(on_payload), encoding="utf-8")
            (off_dir / "task_optimize_summary.json").write_text(
                json.dumps(
                    {
                        "memory_guidance": False,
                        "relative_improvement_status": "not_improved",
                        "events": [{"paired_relative_speedup_mean": 1.01, "paired_stable_relative_improved": False}],
                        "benchmarks": [{"summary": {"latency_mean": 0.116}}],
                    }
                ),
                encoding="utf-8",
            )
            (on_dir / "task_optimize_summary.json").write_text(
                json.dumps(
                    {
                        "memory_guidance": True,
                        "relative_improvement_status": "relative_improved",
                        "events": [{"paired_relative_speedup_mean": 1.13, "paired_stable_relative_improved": True}],
                        "benchmarks": [{"summary": {"latency_mean": 0.109}}],
                    }
                ),
                encoding="utf-8",
            )

            report = analyze_memory_ablation_pair(
                off_run_state_path=off_dir / "run_state.json",
                on_run_state_path=on_dir / "run_state.json",
            )

        self.assertEqual(report["schema_version"], "memory_ablation_pair_report_v1")
        self.assertEqual(report["task_name"], "local_sum_shard_pack")
        self.assertTrue(report["memory_changed_operator"])
        self.assertEqual(report["off"]["last_operator_id"], "triton_local_reduce_pack_single_program")
        self.assertEqual(report["on"]["last_operator_id"], "triton_local_reduce_pack_one_program_per_shard")
        self.assertEqual(report["off"]["repeated_failed_operator_count"], 1)
        self.assertEqual(report["on"]["repeated_failed_operator_count"], 0)
        self.assertEqual(report["on"]["paired_relative_speedup_mean"], 1.13)

    def test_analyze_memory_ablation_set_aggregates_multiple_pairs(self):
        pair_one = {
            "schema_version": "memory_ablation_pair_report_v1",
            "task_name": "local_sum_shard_pack",
            "language": "triton",
            "off": {"repeated_failed_operator_count": 1},
            "on": {"repeated_failed_operator_count": 0},
            "memory_changed_operator": True,
            "repeated_failed_delta": 1,
            "paired_relative_speedup_delta": 0.12,
        }
        pair_two = {
            "schema_version": "memory_ablation_pair_report_v1",
            "task_name": "local_sum_shard_pack",
            "language": "triton",
            "off": {"repeated_failed_operator_count": 1},
            "on": {"repeated_failed_operator_count": 0},
            "memory_changed_operator": True,
            "repeated_failed_delta": 1,
            "paired_relative_speedup_delta": 0.10,
        }

        report = analyze_memory_ablation_set([pair_one, pair_two])

        self.assertEqual(report["schema_version"], "memory_ablation_set_report_v1")
        self.assertEqual(report["pair_count"], 2)
        self.assertEqual(report["task_names"], ["local_sum_shard_pack"])
        self.assertEqual(report["memory_changed_operator_count"], 2)
        self.assertEqual(report["repeated_failed_delta_sum"], 2)
        self.assertEqual(report["repeated_failed_delta_mean"], 1.0)
        self.assertAlmostEqual(report["paired_relative_speedup_delta_mean"], 0.11)
        self.assertEqual(len(report["pairs"]), 2)
