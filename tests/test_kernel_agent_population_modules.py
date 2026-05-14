import unittest

from kernel_agent.candidate_export import build_bench_candidate_results, build_lineage_manifest
from kernel_agent.candidate_store import CandidateStore
from kernel_agent.population_view import PopulationView
from kernel_agent.selection_policy import select_best_candidate, select_seed_candidates


def _evaluation_result(
    *,
    status="success",
    speedup=None,
    latency=None,
    compiled=True,
    correctness_passed=True,
):
    return {
        "status": status,
        "compiled": compiled,
        "correctness": {"passed": correctness_passed},
        "benchmark": {
            "speedup": speedup,
            "latency": latency,
        },
    }


class PopulationModuleTests(unittest.TestCase):
    def test_append_candidate_initializes_tile_fusion_lifecycle_and_wraps_legacy_code(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")

        candidate = store.append_candidate(code="def kernel(): pass", generation_round=0)

        self.assertEqual(candidate["candidate_kind"], "tile_fusion_candidate")
        self.assertEqual(candidate["lifecycle_stage"], "generated_implementation")
        self.assertEqual(candidate["tile_graph"], {})
        self.assertEqual(candidate["tile_community"], {})
        self.assertEqual(candidate["fusion_plan"], {})
        self.assertEqual(candidate["measurement"], {})
        self.assertEqual(candidate["lesson"], {})
        self.assertEqual(candidate["generated_implementation"]["generated_kernel_code"], "def kernel(): pass")
        self.assertEqual(candidate["generated_implementation"]["implementation_backend"], "triton")

    def test_append_candidate_preserves_explicit_tile_fusion_payload(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")

        candidate = store.append_candidate(
            code="def kernel(): pass",
            generation_round=1,
            tile_graph={"nodes": [{"tile_id": "ag_tile_0"}]},
            tile_community={"communities": [{"community_id": "overlap_cluster"}]},
            fusion_plan={"overlap_schedule": {"policy": "ag_preload_then_gemm_pipeline"}},
            generated_implementation={"generated_comm_schedule": {"policy": "ag_preload_then_gemm_pipeline"}},
        )

        self.assertEqual(candidate["tile_graph"]["nodes"][0]["tile_id"], "ag_tile_0")
        self.assertEqual(candidate["tile_community"]["communities"][0]["community_id"], "overlap_cluster")
        self.assertEqual(candidate["fusion_plan"]["overlap_schedule"]["policy"], "ag_preload_then_gemm_pipeline")
        self.assertEqual(
            candidate["generated_implementation"]["generated_comm_schedule"]["policy"],
            "ag_preload_then_gemm_pipeline",
        )

    def test_population_view_summarizes_structure_without_selection_logic(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        root = store.append_candidate(code="a0", generation_round=0, island_id="layout-main")
        child = store.append_candidate(
            code="a1",
            generation_round=1,
            island_id="layout-main",
            parent_candidate_id=root["candidate_id"],
        )
        population = PopulationView.from_store(store, island_id="layout-main", label="layout-main")

        summary = population.to_summary()

        self.assertEqual(summary["candidate_count"], 2)
        self.assertEqual(summary["candidate_ids"], [root["candidate_id"], child["candidate_id"]])
        self.assertEqual(summary["latest_generation_round"], 1)
        self.assertEqual(summary["lineage_roots"], [root["candidate_id"]])
        self.assertEqual(summary["best_candidate_id"], None)
        self.assertEqual(summary["candidate_kinds"], {"tile_fusion_candidate": 2})
        self.assertEqual(summary["lifecycle_stage_counts"], {"generated_implementation": 2})

    def test_attach_evaluation_promotes_lifecycle_to_measurement_and_state_round_trips(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        candidate = store.append_candidate(code="a0", generation_round=0, island_id="layout-main")

        updated = store.attach_evaluation(
            candidate["candidate_id"],
            _evaluation_result(status="success", speedup=1.3, latency=7.5),
        )
        restored = CandidateStore.from_state(store.to_state()).get_candidate(candidate["candidate_id"])

        self.assertEqual(updated["lifecycle_stage"], "measurement")
        self.assertEqual(updated["measurement"]["status"], "success")
        self.assertEqual(updated["measurement"]["correctness_passed"], True)
        self.assertEqual(updated["measurement"]["evaluation_summary"]["latency"], 7.5)
        self.assertEqual(
            restored["generated_implementation"]["generated_kernel_code"],
            "a0",
        )
        self.assertEqual(restored["lifecycle_stage"], "measurement")

    def test_selection_policy_prefers_success_speedup_then_latency_and_returns_seed_set(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        first = store.append_candidate(code="c0", generation_round=0, island_id="layout-main")
        second = store.append_candidate(code="c1", generation_round=0, island_id="layout-main")
        third = store.append_candidate(code="c2", generation_round=0, island_id="layout-main")
        store.attach_evaluation(first["candidate_id"], _evaluation_result(status="success", speedup=1.2, latency=8.5))
        store.attach_evaluation(second["candidate_id"], _evaluation_result(status="success", speedup=1.4, latency=9.0))
        store.attach_evaluation(third["candidate_id"], _evaluation_result(status="success", speedup=1.4, latency=8.0))

        population = PopulationView.from_store(store, island_id="layout-main", label="layout-main")
        best = select_best_candidate(population)
        seed_candidates = select_seed_candidates(population, limit=2)

        self.assertEqual(best["candidate_id"], third["candidate_id"])
        self.assertEqual([candidate["candidate_id"] for candidate in seed_candidates], [third["candidate_id"], second["candidate_id"]])

    def test_candidate_export_produces_bench_results_and_lineage_manifest(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton")
        root = store.append_candidate(code="a0", generation_round=0, island_id="layout-main")
        child = store.append_candidate(
            code="a1",
            generation_round=1,
            parent_candidate_id=root["candidate_id"],
        )
        store.attach_evaluation(root["candidate_id"], _evaluation_result(status="compile_failed", compiled=False))
        store.attach_evaluation(child["candidate_id"], _evaluation_result(status="success", speedup=1.1, latency=9.0))

        population = PopulationView.from_store(store)
        candidate_results = build_bench_candidate_results(population)
        lineage_manifest = build_lineage_manifest(population)

        self.assertEqual(candidate_results[1]["parent_candidate_id"], root["candidate_id"])
        self.assertEqual(candidate_results[1]["island_id"], "layout-main")
        self.assertEqual(
            lineage_manifest["lineage"][root["candidate_id"]]["child_candidate_ids"],
            [child["candidate_id"]],
        )
        self.assertEqual(
            lineage_manifest["lineage"][child["candidate_id"]]["parent_candidate_id"],
            root["candidate_id"],
        )
        self.assertEqual(candidate_results[0]["candidate_kind"], "tile_fusion_candidate")
        self.assertEqual(candidate_results[1]["generated_implementation"]["generated_kernel_code"], "a1")
        self.assertEqual(candidate_results[1]["measurement"]["status"], "success")
        self.assertEqual(lineage_manifest["lineage"][root["candidate_id"]]["candidate_kind"], "tile_fusion_candidate")
        self.assertEqual(
            lineage_manifest["lineage"][child["candidate_id"]]["lifecycle_stage"],
            "measurement",
        )


if __name__ == "__main__":
    unittest.main()
