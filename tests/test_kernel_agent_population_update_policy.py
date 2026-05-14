import unittest

from kernel_agent.candidate_store import CandidateStore
from kernel_agent.population_update_policy import update_population_state


class KernelAgentPopulationUpdatePolicyTests(unittest.TestCase):
    def test_update_population_state_keeps_top_survivors_and_archives_rest(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton", task_family="communication")
        candidate_a = store.append_candidate(code="a", generation_round=0, strategy="variant_a")
        candidate_b = store.append_candidate(code="b", generation_round=0, strategy="variant_b")
        candidate_c = store.append_candidate(code="c", generation_round=0, strategy="variant_c")

        store.attach_evaluation(
            candidate_a["candidate_id"],
            {"status": "compile_failed", "failure_summary": {"error_type": "compile_error"}},
        )
        store.attach_evaluation(
            candidate_b["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 1.4, "latency": 3.0},
            },
        )
        store.attach_evaluation(
            candidate_c["candidate_id"],
            {
                "status": "correctness_failed",
                "compiled": True,
                "correctness": {"passed": False},
                "failure_summary": {"error_type": "correctness_error"},
            },
        )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=2,
            current_active_candidate_ids=[
                candidate_a["candidate_id"],
                candidate_b["candidate_id"],
                candidate_c["candidate_id"],
            ],
            latest_candidate_ids=[
                candidate_a["candidate_id"],
                candidate_b["candidate_id"],
                candidate_c["candidate_id"],
            ],
        )

        self.assertEqual(state["best_candidate_id"], candidate_b["candidate_id"])
        self.assertEqual(state["active_candidate_ids"], [candidate_b["candidate_id"], candidate_c["candidate_id"]])
        self.assertEqual(state["archived_candidate_ids"], [candidate_a["candidate_id"]])
        self.assertEqual(state["survivor_candidate_ids"], [candidate_b["candidate_id"], candidate_c["candidate_id"]])

    def test_update_population_state_discards_rejected_optimization_candidate_and_promotes_accepted_candidate(self):
        store = CandidateStore(task_name="transpose_last_two_dims", language="triton", task_family="communication")
        baseline = store.append_candidate(code="baseline", generation_round=0, strategy="triton_comm_layout_transform")
        slower = store.append_candidate(
            code="slower",
            generation_round=1,
            parent_candidate_id=baseline["candidate_id"],
            origin="optimize",
            strategy="triton_comm_layout_transform",
        )
        faster = store.append_candidate(
            code="faster",
            generation_round=1,
            parent_candidate_id=baseline["candidate_id"],
            origin="optimize",
            strategy="triton_comm_layout_transform",
        )

        store.attach_evaluation(
            baseline["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 1.2, "latency": 3.0},
            },
        )
        store.attach_evaluation(
            slower["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 1.1, "latency": 3.3},
            },
        )
        store.attach_evaluation(
            faster["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 1.4, "latency": 2.5},
            },
        )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=3,
            latest_candidate_ids=[slower["candidate_id"], faster["candidate_id"]],
            optimization_feedback_by_candidate_id={
                slower["candidate_id"]: {
                    "accepted": False,
                    "optimization_policy": {
                        "candidate_action": "discard_candidate",
                        "population_action": "discard_candidate_keep_baseline",
                        "safe_baseline_candidate_id": baseline["candidate_id"],
                    },
                },
                faster["candidate_id"]: {
                    "accepted": True,
                    "optimization_policy": {
                        "candidate_action": "promote_candidate",
                        "population_action": "promote_candidate_archive_baseline_if_ranked_lower",
                        "safe_baseline_candidate_id": baseline["candidate_id"],
                    },
                },
            },
        )

        self.assertEqual(state["best_candidate_id"], faster["candidate_id"])
        self.assertIn(faster["candidate_id"], state["promoted_candidate_ids"])
        self.assertIn(slower["candidate_id"], state["discarded_candidate_ids"])
        self.assertNotIn(slower["candidate_id"], state["active_candidate_ids"])
        self.assertIn(slower["candidate_id"], state["archived_candidate_ids"])

    def test_update_population_state_holds_measurement_missing_candidate_for_rebenchmark(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        baseline = store.append_candidate(code="baseline", generation_round=0, strategy="triton_comm_local_reduce_pack")
        measurement_missing = store.append_candidate(
            code="candidate",
            generation_round=1,
            parent_candidate_id=baseline["candidate_id"],
            origin="optimize",
            strategy="triton_comm_local_reduce_pack",
        )

        store.attach_evaluation(
            baseline["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 0.65, "latency": 0.048},
            },
        )
        store.attach_evaluation(
            measurement_missing["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 0.66, "latency": 0.047},
            },
        )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=3,
            latest_candidate_ids=[measurement_missing["candidate_id"]],
            optimization_feedback_by_candidate_id={
                measurement_missing["candidate_id"]: {
                    "accepted": False,
                    "rejection_reason": "missing_comparison_metric",
                    "optimization_policy": {
                        "candidate_action": "hold_candidate_for_rebenchmark",
                        "population_action": "hold_candidate_keep_baseline",
                        "safe_baseline_candidate_id": baseline["candidate_id"],
                    },
                },
            },
        )

        self.assertIn(measurement_missing["candidate_id"], state["held_candidate_ids"])
        self.assertNotIn(measurement_missing["candidate_id"], state["promoted_candidate_ids"])
        self.assertNotIn(measurement_missing["candidate_id"], state["discarded_candidate_ids"])
        self.assertNotIn(measurement_missing["candidate_id"], state["active_candidate_ids"])
        self.assertIn(measurement_missing["candidate_id"], state["archived_candidate_ids"])

    def test_update_population_state_excludes_hardened_gate_rejected_candidate_from_survivors(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        safe_parent = store.append_candidate(code="parent", generation_round=0, strategy="safe_parent")
        rejected_correct = store.append_candidate(
            code="correct-but-rejected",
            generation_round=1,
            parent_candidate_id=safe_parent["candidate_id"],
            origin="optimize",
            strategy="relative_improved_short_measurement",
        )
        rejected_child = store.append_candidate(
            code="child-of-rejected",
            generation_round=2,
            parent_candidate_id=rejected_correct["candidate_id"],
            origin="repair",
            strategy="repair_child_of_rejected",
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
            rejected_correct["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 0.75, "latency": 0.039},
            },
        )
        store.attach_evaluation(
            rejected_child["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 1.1, "latency": 0.028},
            },
        )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=3,
            excluded_candidate_ids=[rejected_correct["candidate_id"]],
        )

        self.assertIn(rejected_correct["candidate_id"], state["excluded_candidate_ids"])
        self.assertIn(rejected_child["candidate_id"], state["excluded_candidate_ids"])
        self.assertNotIn(rejected_correct["candidate_id"], state["active_candidate_ids"])
        self.assertNotIn(rejected_child["candidate_id"], state["active_candidate_ids"])
        self.assertNotIn(rejected_correct["candidate_id"], state["seed_candidate_ids"])
        self.assertNotIn(rejected_child["candidate_id"], state["seed_candidate_ids"])
        self.assertIn(rejected_correct["candidate_id"], state["archived_candidate_ids"])
        self.assertIn(rejected_child["candidate_id"], state["archived_candidate_ids"])
        self.assertEqual(state["best_candidate_id"], safe_parent["candidate_id"])

    def test_update_population_state_emits_lineage_state_machine_ledger(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        safe_parent = store.append_candidate(code="parent", generation_round=0, strategy="safe_parent")
        rejected_correct = store.append_candidate(
            code="correct-but-rejected",
            generation_round=1,
            parent_candidate_id=safe_parent["candidate_id"],
            origin="optimize",
            strategy="noisy_improvement",
        )
        rejected_child = store.append_candidate(
            code="child-of-rejected",
            generation_round=2,
            parent_candidate_id=rejected_correct["candidate_id"],
            origin="optimize",
            strategy="descendant",
        )
        held_candidate = store.append_candidate(
            code="held",
            generation_round=2,
            parent_candidate_id=safe_parent["candidate_id"],
            origin="optimize",
            strategy="needs_rebenchmark",
        )

        for candidate, speedup in (
            (safe_parent, 0.7),
            (rejected_correct, 0.75),
            (rejected_child, 1.1),
            (held_candidate, 0.8),
        ):
            store.attach_evaluation(
                candidate["candidate_id"],
                {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": speedup, "latency": 0.04},
                },
            )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=3,
            latest_candidate_ids=[rejected_child["candidate_id"], held_candidate["candidate_id"]],
            excluded_candidate_ids=[rejected_correct["candidate_id"]],
            optimization_feedback_by_candidate_id={
                held_candidate["candidate_id"]: {
                    "accepted": False,
                    "optimization_policy": {"candidate_action": "hold_candidate_for_rebenchmark"},
                }
            },
        )

        lineage_state = state["lineage_state"]
        candidates = lineage_state["candidates"]
        self.assertEqual(lineage_state["schema_version"], "lineage_state_machine_v1")
        self.assertEqual(lineage_state["best_to_continue_candidate_id"], safe_parent["candidate_id"])
        self.assertEqual(candidates[safe_parent["candidate_id"]]["lineage_state"], "active_frontier")
        self.assertEqual(candidates[rejected_correct["candidate_id"]]["lineage_state"], "excluded_branch_root")
        self.assertEqual(candidates[rejected_child["candidate_id"]]["lineage_state"], "excluded_descendant")
        self.assertEqual(candidates[held_candidate["candidate_id"]]["lineage_state"], "held_for_rebenchmark")
        self.assertEqual(candidates[rejected_child["candidate_id"]]["blocked_by_candidate_id"], rejected_correct["candidate_id"])
        self.assertIn(rejected_child["candidate_id"], lineage_state["transition_summary"]["excluded_candidate_ids"])

    def test_update_population_state_adds_promotion_evidence_state_to_lineage_candidates(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        baseline = store.append_candidate(code="baseline", generation_round=0, strategy="safe_baseline")
        improved = store.append_candidate(
            code="improved",
            generation_round=1,
            parent_candidate_id=baseline["candidate_id"],
            origin="optimize",
            strategy="single_cta_reduce",
        )
        rejected = store.append_candidate(
            code="rejected",
            generation_round=1,
            parent_candidate_id=baseline["candidate_id"],
            origin="optimize",
            strategy="maskless_reduce",
        )

        for candidate, speedup in ((baseline, 1.0), (improved, 1.2), (rejected, 0.9)):
            store.attach_evaluation(
                candidate["candidate_id"],
                {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": speedup, "latency": 0.04 / speedup},
                },
            )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=3,
            latest_candidate_ids=[improved["candidate_id"], rejected["candidate_id"]],
            optimization_feedback_by_candidate_id={
                baseline["candidate_id"]: {
                    "accepted": True,
                    "performance_profile": {
                        "candidate_metrics": {"performance_claim_ready": True},
                        "promotion_readiness": {"ready": True, "blockers": []},
                    },
                },
                improved["candidate_id"]: {
                    "accepted": True,
                    "performance_profile": {
                        "candidate_metrics": {"performance_claim_ready": False},
                        "promotion_readiness": {"ready": False, "blockers": ["speedup_below_threshold"]},
                        "paired_comparison": {
                            "stable_relative_measurement_ready": True,
                            "stable_relative_improved": True,
                            "relative_speedup_mean": 1.18,
                            "pairwise_win_rate": 0.92,
                            "relative_improvement_reasons": [],
                        },
                    },
                    "optimization_policy": {"candidate_action": "promote_candidate"},
                },
                rejected["candidate_id"]: {
                    "accepted": False,
                    "performance_profile": {
                        "candidate_metrics": {"performance_claim_ready": False},
                        "promotion_readiness": {"ready": False, "blockers": ["paired_relative_not_improved"]},
                        "paired_comparison": {
                            "stable_relative_measurement_ready": True,
                            "stable_relative_improved": False,
                            "relative_speedup_mean": 0.94,
                            "pairwise_win_rate": 0.2,
                            "relative_improvement_reasons": ["relative_speedup_below_one"],
                        },
                    },
                    "optimization_policy": {"candidate_action": "discard_candidate"},
                },
            },
        )

        candidates = state["lineage_state"]["candidates"]
        self.assertEqual(candidates[baseline["candidate_id"]]["promotion_evidence_state"], "baseline_claim_ready")
        self.assertTrue(candidates[baseline["candidate_id"]]["promotion_ready"])
        self.assertEqual(candidates[improved["candidate_id"]]["promotion_evidence_state"], "single_paired_improved")
        self.assertFalse(candidates[improved["candidate_id"]]["baseline_claim_ready"])
        self.assertTrue(candidates[improved["candidate_id"]]["paired_stable_relative_improved"])
        self.assertEqual(candidates[improved["candidate_id"]]["relative_speedup_mean"], 1.18)
        self.assertEqual(candidates[rejected["candidate_id"]]["promotion_evidence_state"], "paired_rejected")
        self.assertFalse(candidates[rejected["candidate_id"]]["promotion_ready"])
        self.assertIn(
            "paired_relative_not_improved",
            candidates[rejected["candidate_id"]]["promotion_blockers"],
        )

    def test_update_population_state_builds_cross_round_promotion_evidence_ledger(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        baseline = store.append_candidate(code="baseline", generation_round=0, strategy="safe_baseline")
        stable = store.append_candidate(
            code="stable",
            generation_round=1,
            parent_candidate_id=baseline["candidate_id"],
            origin="optimize",
            strategy="single_cta_reduce",
        )
        contradicted = store.append_candidate(
            code="contradicted",
            generation_round=2,
            parent_candidate_id=stable["candidate_id"],
            origin="optimize",
            strategy="maskless_reduce",
        )

        for candidate, speedup in ((baseline, 1.0), (stable, 1.4), (contradicted, 1.3)):
            store.attach_evaluation(
                candidate["candidate_id"],
                {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": speedup, "latency": 0.04 / speedup},
                },
            )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=3,
            rebenchmark_history=[
                {
                    "iteration": 0,
                    "candidate_id": stable["candidate_id"],
                    "summary": {"performance_claim_ready": False, "latency_mean": 0.022},
                    "paired_comparison": {
                        "parent_candidate_id": baseline["candidate_id"],
                        "candidate_id": stable["candidate_id"],
                        "stable_relative_measurement_ready": True,
                        "stable_relative_improved": True,
                        "relative_speedup_mean": 2.1,
                        "pairwise_win_rate": 0.9,
                    },
                },
                {
                    "iteration": 1,
                    "candidate_id": stable["candidate_id"],
                    "summary": {"performance_claim_ready": False, "latency_mean": 0.021},
                    "paired_comparison": {
                        "parent_candidate_id": baseline["candidate_id"],
                        "candidate_id": stable["candidate_id"],
                        "stable_relative_measurement_ready": True,
                        "stable_relative_improved": True,
                        "relative_speedup_mean": 2.2,
                        "pairwise_win_rate": 0.92,
                    },
                },
                {
                    "iteration": 2,
                    "candidate_id": contradicted["candidate_id"],
                    "summary": {"performance_claim_ready": False, "latency_mean": 0.020},
                    "paired_comparison": {
                        "parent_candidate_id": stable["candidate_id"],
                        "candidate_id": contradicted["candidate_id"],
                        "stable_relative_measurement_ready": True,
                        "stable_relative_improved": True,
                        "relative_speedup_mean": 1.15,
                        "pairwise_win_rate": 0.85,
                    },
                },
                {
                    "iteration": 3,
                    "candidate_id": contradicted["candidate_id"],
                    "summary": {"performance_claim_ready": False, "latency_mean": 0.030},
                    "paired_comparison": {
                        "parent_candidate_id": stable["candidate_id"],
                        "candidate_id": contradicted["candidate_id"],
                        "stable_relative_measurement_ready": True,
                        "stable_relative_improved": False,
                        "relative_speedup_mean": 0.91,
                        "pairwise_win_rate": 0.25,
                        "relative_improvement_reasons": ["later_pairwise_rebench_rejected"],
                    },
                },
            ],
        )

        candidates = state["lineage_state"]["candidates"]
        self.assertEqual(candidates[stable["candidate_id"]]["promotion_evidence_state"], "multi_paired_improved")
        self.assertEqual(candidates[stable["candidate_id"]]["paired_improved_count"], 2)
        self.assertEqual(candidates[stable["candidate_id"]]["promotion_evidence_event_count"], 2)
        self.assertEqual(candidates[stable["candidate_id"]]["latest_rebenchmark_iteration"], 1)
        self.assertEqual(candidates[contradicted["candidate_id"]]["promotion_evidence_state"], "contradicted_by_later_rebench")
        self.assertEqual(candidates[contradicted["candidate_id"]]["paired_improved_count"], 1)
        self.assertEqual(candidates[contradicted["candidate_id"]]["paired_rejected_count"], 1)
        self.assertIn(
            "later_paired_rejected_after_improvement",
            candidates[contradicted["candidate_id"]]["promotion_contradiction_reasons"],
        )

    def test_update_population_state_marks_candidate_contradicted_when_it_only_beats_slow_parent_rebench(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        baseline = store.append_candidate(code="baseline", generation_round=0, strategy="safe_baseline")
        incumbent = store.append_candidate(
            code="incumbent",
            generation_round=1,
            parent_candidate_id=baseline["candidate_id"],
            origin="optimize",
            strategy="static_reduce",
        )
        candidate = store.append_candidate(
            code="candidate",
            generation_round=2,
            parent_candidate_id=incumbent["candidate_id"],
            origin="optimize",
            strategy="maskless_static_reduce",
        )

        for item, speedup, latency in (
            (baseline, 1.0, 0.05),
            (incumbent, 1.4, 0.031),
            (candidate, 1.1, 0.056),
        ):
            store.attach_evaluation(
                item["candidate_id"],
                {
                    "status": "success",
                    "correctness": {"passed": True},
                    "benchmark": {"executed": True, "speedup": speedup, "latency": latency},
                },
            )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=3,
            rebenchmark_history=[
                {
                    "iteration": 0,
                    "candidate_id": incumbent["candidate_id"],
                    "summary": {
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "latency_mean": 0.031,
                    },
                    "paired_comparison": {
                        "parent_candidate_id": baseline["candidate_id"],
                        "candidate_id": incumbent["candidate_id"],
                        "stable_relative_measurement_ready": True,
                        "stable_relative_improved": True,
                        "relative_speedup_mean": 3.0,
                        "pairwise_win_rate": 1.0,
                    },
                },
                {
                    "iteration": 1,
                    "candidate_id": candidate["candidate_id"],
                    "summary": {
                        "stable_measurement_ready": True,
                        "performance_claim_ready": False,
                        "latency_mean": 0.056,
                    },
                    "paired_comparison": {
                        "parent_candidate_id": incumbent["candidate_id"],
                        "candidate_id": candidate["candidate_id"],
                        "parent_latency_mean": 0.092,
                        "candidate_latency_mean": 0.056,
                        "stable_relative_measurement_ready": True,
                        "stable_relative_improved": True,
                        "relative_speedup_mean": 1.64,
                        "pairwise_win_rate": 1.0,
                    },
                },
            ],
        )

        candidates = state["lineage_state"]["candidates"]
        self.assertIn(candidate["candidate_id"], state["excluded_candidate_ids"])
        self.assertNotIn(candidate["candidate_id"], state["active_candidate_ids"])
        self.assertEqual(state["lineage_state"]["best_to_continue_candidate_id"], incumbent["candidate_id"])
        self.assertEqual(
            candidates[candidate["candidate_id"]]["promotion_evidence_state"],
            "contradicted_by_later_rebench",
        )
        self.assertIn(
            "slower_than_historical_parent_latency",
            candidates[candidate["candidate_id"]]["promotion_contradiction_reasons"],
        )
        self.assertEqual(candidates[candidate["candidate_id"]]["historical_parent_candidate_id"], incumbent["candidate_id"])
        self.assertEqual(candidates[candidate["candidate_id"]]["historical_parent_latency_mean"], 0.031)
        self.assertEqual(candidates[candidate["candidate_id"]]["candidate_latency_mean"], 0.056)

    def test_update_population_state_emits_complete_optimization_state_machine_snapshot(self):
        store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")
        safe_parent = store.append_candidate(code="safe", generation_round=0, strategy="safe_parent")
        bad_candidate = store.append_candidate(
            code="bad",
            generation_round=1,
            parent_candidate_id=safe_parent["candidate_id"],
            origin="optimize",
            strategy="bad_child",
        )

        store.attach_evaluation(
            safe_parent["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 1.4, "latency": 0.03},
            },
        )
        store.attach_evaluation(
            bad_candidate["candidate_id"],
            {
                "status": "success",
                "correctness": {"passed": True},
                "benchmark": {"executed": True, "speedup": 1.1, "latency": 0.05},
            },
        )

        state = update_population_state(
            store,
            island_id="default",
            survivor_limit=2,
            rebenchmark_history=[
                {
                    "iteration": 0,
                    "candidate_id": safe_parent["candidate_id"],
                    "summary": {"stable_measurement_ready": True, "latency_mean": 0.03},
                },
                {
                    "iteration": 1,
                    "candidate_id": bad_candidate["candidate_id"],
                    "summary": {"stable_measurement_ready": True, "latency_mean": 0.05},
                    "paired_comparison": {
                        "parent_candidate_id": safe_parent["candidate_id"],
                        "candidate_id": bad_candidate["candidate_id"],
                        "stable_relative_measurement_ready": True,
                        "stable_relative_improved": True,
                        "relative_speedup_mean": 1.2,
                    },
                },
            ],
        )

        machine = state["optimization_state_machine"]
        self.assertEqual(machine["schema_version"], "optimization_state_machine_v1")
        self.assertEqual(machine["population_state"], "has_active_frontier")
        self.assertEqual(machine["continuation_state"], "continue_from_best_to_continue")
        self.assertEqual(machine["benchmark_gate_state"], "contradicted_by_history")
        self.assertEqual(machine["agent_loop_state"], "ready_for_next_agent_step")
        self.assertEqual(machine["resource_request_state"], "not_requested")
        self.assertIn(bad_candidate["candidate_id"], machine["unsafe_candidate_ids"])
        self.assertEqual(machine["best_to_continue_candidate_id"], safe_parent["candidate_id"])
        self.assertIn("candidate_lineage", machine["state_domains"])
        self.assertIn("promotion_evidence", machine["state_domains"])
        self.assertIn("benchmark_gate", machine["state_domains"])
        self.assertEqual(machine["promotion_state_counts"]["contradicted_by_later_rebench"], 1)


if __name__ == "__main__":
    unittest.main()
