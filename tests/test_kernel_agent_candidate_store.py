import unittest

from kernel_agent.candidate_store import CandidateStore


def _evaluation_result(
    *,
    status="success",
    speedup=None,
    latency=None,
    benchmark_extra=None,
    compiled=True,
    correctness_passed=True,
):
    benchmark = {
        "speedup": speedup,
        "latency": latency,
    }
    if isinstance(benchmark_extra, dict):
        benchmark.update(benchmark_extra)
    return {
        "status": status,
        "compiled": compiled,
        "correctness": {"passed": correctness_passed},
        "benchmark": benchmark,
    }


class CandidateStoreTests(unittest.TestCase):
    def test_append_candidate_assigns_ids_and_inherits_parent_island(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")

        root = store.append_candidate(
            code="root",
            generation_round=0,
            island_id="layout-main",
            origin="initial",
            strategy="triton_comm_layout_transform",
        )
        child = store.append_candidate(
            code="child",
            generation_round=1,
            parent_candidate_id=root["candidate_id"],
            origin="repair",
            strategy="repair_layout_indexing",
        )

        self.assertEqual(root["candidate_id"], "transpose_last_two_dims-c000")
        self.assertEqual(child["candidate_id"], "transpose_last_two_dims-c001")
        self.assertEqual(child["parent_candidate_id"], root["candidate_id"])
        self.assertEqual(child["island_id"], "layout-main")
        self.assertEqual(
            [candidate["candidate_id"] for candidate in store.get_lineage(child["candidate_id"])],
            [root["candidate_id"], child["candidate_id"]],
        )

    def test_attach_evaluation_and_record_only_update_stored_candidate_state(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        candidate = store.append_candidate(code="root", generation_round=0, island_id="layout-main")

        store.attach_evaluation(candidate["candidate_id"], _evaluation_result(status="success", speedup=1.3, latency=7.5))
        store.attach_record(candidate["candidate_id"], {"status": "success", "source": "kernel_agent"})
        stored = store.get_candidate(candidate["candidate_id"])

        self.assertEqual(stored["status"], "success")
        self.assertEqual(stored["evaluation_summary"]["speedup"], 1.3)
        self.assertEqual(stored["record_summary"]["source"], "kernel_agent")
        self.assertEqual(stored["checkpoint"]["kind"], "correct")
        self.assertEqual(stored["checkpoint"]["candidate_id"], candidate["candidate_id"])
        self.assertEqual(store.list_correct_checkpoints()[0]["candidate_id"], candidate["candidate_id"])

    def test_correct_checkpoint_keeps_agent_facing_performance_metrics(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        candidate = store.append_candidate(code="root", generation_round=0, island_id="layout-main")

        store.attach_evaluation(
            candidate["candidate_id"],
            _evaluation_result(
                status="success",
                speedup=1.3,
                latency=7.5,
                benchmark_extra={
                    "baseline_latency": 9.0,
                    "speedup_delta": 0.3,
                    "effective_bandwidth_gbps": 120.0,
                    "p50_latency": 7.3,
                    "p90_latency": 8.1,
                    "std_latency": 0.2,
                },
            ),
        )

        checkpoint = store.list_correct_checkpoints()[0]
        self.assertEqual(checkpoint["baseline_latency"], 9.0)
        self.assertEqual(checkpoint["speedup_delta"], 0.3)
        self.assertEqual(checkpoint["effective_bandwidth_gbps"], 120.0)
        self.assertEqual(checkpoint["p90_latency"], 8.1)

    def test_failed_candidates_do_not_become_correct_checkpoints(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        candidate = store.append_candidate(code="root", generation_round=0, island_id="layout-main")

        store.attach_evaluation(
            candidate["candidate_id"],
            _evaluation_result(
                status="correctness_failed",
                compiled=True,
                correctness_passed=False,
            ),
        )

        stored = store.get_candidate(candidate["candidate_id"])
        self.assertIsNone(stored["checkpoint"])
        self.assertEqual(store.list_correct_checkpoints(), [])

    def test_list_candidates_supports_island_and_generation_filters(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        store.append_candidate(code="a0", generation_round=0, island_id="layout-main")
        store.append_candidate(code="a1", generation_round=1, island_id="layout-main")
        store.append_candidate(code="b0", generation_round=0, island_id="layout-alt")

        self.assertEqual(len(store.list_candidates()), 3)
        self.assertEqual(len(store.list_candidates(island_id="layout-main")), 2)
        self.assertEqual(len(store.list_candidates(generation_round=0)), 2)
        self.assertEqual(store.list_islands(), ["layout-alt", "layout-main"])
        self.assertEqual(store.latest_generation_round(island_id="layout-main"), 1)
        self.assertEqual(store.lineage_root_ids(), ["transpose_last_two_dims-c000", "transpose_last_two_dims-c001", "transpose_last_two_dims-c002"])


if __name__ == "__main__":
    unittest.main()
