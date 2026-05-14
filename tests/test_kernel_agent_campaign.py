import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_agent.campaign.orchestrator import run_campaign
from kernel_agent.campaign.policies import decide_expand, decide_rebenchmark, decide_stop
from kernel_agent.campaign.queue import create_campaign, load_queue, next_pending_item, update_item_status
from kernel_agent.campaign.report import build_campaign_report


class KernelAgentCampaignTests(unittest.TestCase):
    def test_queue_tracks_pending_running_and_completed_items(self):
        with TemporaryDirectory() as temp_dir:
            campaign = create_campaign(
                temp_dir,
                tasks=["local_sum_shard_pack", {"task_name": "transpose_last_two_dims", "language": "triton"}],
                model="llm",
                language="triton",
                objective="optimize_latency",
            )
            queue_path = Path(campaign["queue_path"])

            queue = load_queue(queue_path)
            first = next_pending_item(queue)
            self.assertEqual(first["task_name"], "local_sum_shard_pack")

            update_item_status(
                queue_path,
                first["item_id"],
                "completed",
                summary={"session_status": "claim_ready"},
                run_state_path="/tmp/run_state.json",
            )
            updated = load_queue(queue_path)

        completed = updated["items"][0]
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["run_state_path"], "/tmp/run_state.json")
        self.assertEqual(completed["attempt_count"], 1)
        self.assertEqual(updated["items"][1]["status"], "pending")

    def test_policies_request_rebenchmark_stop_and_expand_from_structured_evidence(self):
        run_state = {
            "active_population_summary": {"best_correct_candidate_id": "candidate-c001"},
            "history": [
                {
                    "candidate_id": "candidate-c001",
                    "search_hypothesis_outcome": {
                        "outcome": "supported",
                        "requires_rebenchmark": True,
                        "provisional_support": True,
                        "expand_next": True,
                    },
                }
            ],
            "latest_rebenchmark": {
                "candidate_id": "candidate-c001",
                "summary": {
                    "stable_measurement_ready": True,
                    "performance_claim_ready": True,
                    "speedup_mean": 1.08,
                    "latency_mean": 0.02,
                },
                "paired_comparison": {
                    "stable_relative_improved": True,
                    "relative_speedup_mean": 1.04,
                },
            },
        }
        item = {"item_id": "i0", "max_iterations": 8, "attempt_count": 2, "stable_claim_required": True}

        rebenchmark = decide_rebenchmark(run_state, item)
        stop = decide_stop(run_state, item)
        expand = decide_expand(run_state, item)

        self.assertTrue(rebenchmark["should_rebenchmark"])
        self.assertIn("hypothesis_requires_rebenchmark", rebenchmark["reasons"])
        self.assertTrue(stop["should_stop"])
        self.assertEqual(stop["status"], "claim_ready")
        self.assertTrue(expand["should_expand"])
        self.assertIn("supported_hypothesis_expand_next", expand["reasons"])

    def test_report_builds_paper_grade_campaign_summary(self):
        queue = {
            "items": [
                {
                    "item_id": "local_sum_shard_pack-triton",
                    "task_name": "local_sum_shard_pack",
                    "language": "triton",
                    "objective": "optimize_latency",
                    "status": "completed",
                    "summary": {
                        "session_status": "claim_ready",
                        "best_correct_candidate_id": "candidate-c001",
                        "performance_improvement_status": "relative_improved",
                        "benchmarks": [{"candidate_id": "candidate-c001"}],
                    },
                }
            ]
        }
        run_states = {
            "local_sum_shard_pack-triton": {
                "history": [
                    {
                        "status": "success",
                        "search_hypothesis_outcome": {"outcome": "supported"},
                        "operator_application": {"operator_id": "agent_proposed_tile_reduce"},
                    },
                    {"status": "failed", "candidate": {"error_category": "compile"}},
                ],
                "latest_rebenchmark": {
                    "candidate_id": "candidate-c001",
                    "summary": {"latency_mean": 0.02, "speedup_mean": 1.08, "performance_claim_ready": True},
                },
            }
        }

        report = build_campaign_report({"campaign_id": "camp0"}, queue, run_states)

        self.assertEqual(report["schema_version"], "campaign_report_v1")
        self.assertEqual(report["totals"]["completed"], 1)
        self.assertEqual(report["task_reports"][0]["best_correct_candidate_id"], "candidate-c001")
        self.assertEqual(report["task_reports"][0]["failure_counts"]["compile"], 1)
        self.assertEqual(report["task_reports"][0]["hypothesis_outcomes"]["supported"], 1)
        self.assertTrue(report["paper_summary"]["claim_ready_task_count"])

    def test_orchestrator_runs_pending_items_and_writes_state_report_and_archive(self):
        with TemporaryDirectory() as temp_dir:
            campaign = create_campaign(
                temp_dir,
                tasks=["local_sum_shard_pack"],
                model="llm",
                language="triton",
                objective="optimize_latency",
            )

            def fake_optimizer(**kwargs):
                run_state_path = Path(kwargs["run_state_path"])
                run_state_path.parent.mkdir(parents=True, exist_ok=True)
                run_state_path.write_text(
                    json.dumps(
                        {
                            "task_name": kwargs["task_name"],
                            "history": [{"candidate_id": "candidate-c000", "status": "success"}],
                            "active_population_summary": {"best_correct_candidate_id": "candidate-c000"},
                            "latest_rebenchmark": {
                                "candidate_id": "candidate-c000",
                                "summary": {"performance_claim_ready": True, "latency_mean": 0.03},
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return {
                    "schema_version": "task_optimize_session_v1",
                    "task_name": kwargs["task_name"],
                    "session_status": "claim_ready",
                    "best_correct_candidate_id": "candidate-c000",
                    "run_state_path": str(run_state_path),
                    "benchmarks": [{"candidate_id": "candidate-c000"}],
                }

            result = run_campaign(
                campaign_dir=campaign["campaign_dir"],
                max_items=1,
                optimize_task_fn=fake_optimizer,
            )

            queue = load_queue(Path(campaign["queue_path"]))
            archive_files = list((Path(campaign["campaign_dir"]) / "archive" / "completed").glob("*.json"))

            self.assertEqual(result["status"], "completed")
            self.assertEqual(queue["items"][0]["status"], "completed")
            self.assertTrue(Path(result["report_path"]).exists())
            self.assertTrue(archive_files)


if __name__ == "__main__":
    unittest.main()
