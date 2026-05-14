from __future__ import annotations

import unittest

from kernel_agent.search_hypothesis_outcome import build_search_hypothesis_outcome


class SearchHypothesisOutcomeTests(unittest.TestCase):
    def test_builds_outcome_from_central_optimization_hypothesis_state(self):
        outcome = build_search_hypothesis_outcome(
            optimization_hypothesis={
                "schema_version": "optimization_hypothesis_state_v1",
                "selected_hypothesis_id": "h_central",
                "selected_hypothesis": {
                    "hypothesis_id": "h_central",
                    "claim": "A static mapping should reduce launch overhead.",
                    "proposed_experiments": ["static_mapping"],
                    "prune_when": ["stable slower"],
                    "expand_when": ["stable faster"],
                    "new_operator_candidates": [{"operator_id": "static_mapping"}],
                },
                "search_policy": {
                    "next_hypothesis_id": "h_central",
                    "exploration_mode": "central_state",
                },
            },
            optimization_feedback={
                "candidate_id": "c1",
                "baseline_candidate_id": "c0",
                "correctness_passed": True,
                "accepted": False,
                "improved": False,
                "rejection_reason": "performance_not_improved",
                "candidate_metric": 0.06,
                "baseline_metric": 0.05,
            },
            candidate_id="c1",
            parent_candidate_id="c0",
        )

        self.assertEqual(outcome["hypothesis_id"], "h_central")
        self.assertEqual(outcome["claim"], "A static mapping should reduce launch overhead.")
        self.assertEqual(outcome["optimization_hypothesis"]["selected_hypothesis_id"], "h_central")
        self.assertEqual(outcome["outcome"], "rejected")
        self.assertTrue(outcome["prune_next"])

    def test_metric_improvement_with_unstable_pair_is_inconclusive(self):
        outcome = build_search_hypothesis_outcome(
            search_hypotheses={
                "hypotheses": [
                    {
                        "hypothesis_id": "h1",
                        "claim": "A mapping change should reduce latency.",
                        "proposed_experiments": ["mapping_change"],
                        "prune_when": ["stable slower"],
                        "expand_when": ["stable faster"],
                    }
                ],
                "search_policy": {
                    "next_hypothesis_id": "h1",
                    "exploration_mode": "paired_check",
                },
            },
            optimization_feedback={
                "candidate_id": "c1",
                "baseline_candidate_id": "c0",
                "correctness_passed": True,
                "accepted": True,
                "improved": True,
                "candidate_metric": 0.04,
                "baseline_metric": 0.05,
                "relative_to_parent_speedup": 1.25,
                "performance_profile": {
                    "promotion_readiness": {
                        "ready": False,
                        "blockers": ["paired_measurement_unstable"],
                    },
                    "relative_to_safe_baseline": {
                        "stable_measurement_ready": False,
                        "stable_improved": False,
                    },
                    "paired_comparison": {
                        "stable_relative_measurement_ready": False,
                        "stable_relative_improved": False,
                        "relative_improvement_reasons": ["pairwise_win_rate_below_threshold"],
                    },
                },
            },
            candidate_id="c1",
            parent_candidate_id="c0",
        )

        self.assertEqual(outcome["outcome"], "inconclusive")
        self.assertEqual(outcome["reason"], "metric_improved_but_measurement_unstable")
        self.assertTrue(outcome["provisional_support"])
        self.assertTrue(outcome["requires_rebenchmark"])
        self.assertFalse(outcome["expand_next"])
        self.assertFalse(outcome["prune_next"])
        self.assertIn("paired_measurement_unstable", outcome["benchmark_stability"]["blockers"])


if __name__ == "__main__":
    unittest.main()
