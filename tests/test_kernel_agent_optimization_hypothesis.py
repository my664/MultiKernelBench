from __future__ import annotations

import unittest

from kernel_agent.optimization_hypothesis import build_hypothesis_ledger, build_optimization_hypothesis_state


class OptimizationHypothesisTests(unittest.TestCase):
    def test_build_state_selects_policy_hypothesis_and_operator_candidate(self):
        state = build_optimization_hypothesis_state(
            search_hypotheses={
                "schema_version": "search_hypotheses_v1",
                "prior_outcomes_used": [
                    {
                        "hypothesis_id": "h_old",
                        "outcome": "rejected",
                        "influence": "avoid repeating slow vectorized store",
                    }
                ],
                "hypotheses": [
                    {
                        "hypothesis_id": "h1",
                        "claim": "Try vectorized store.",
                        "new_operator_candidates": [],
                    },
                    {
                        "hypothesis_id": "h2",
                        "claim": "Specialize the static local sum shape.",
                        "expected_signal": "lower latency without changing output layout",
                        "new_operator_candidates": [
                            {
                                "operator_id": "agent_static_shape_pack",
                                "is_new": True,
                                "purpose": "Remove dynamic index overhead.",
                                "implementation_sketch": "Specialize offsets for the fixed smoke shape.",
                            }
                        ],
                    },
                ],
                "search_policy": {
                    "next_hypothesis_id": "h2",
                    "selection_reason": "Prior vectorized store was rejected.",
                    "exploration_mode": "agent_hypothesis_guided",
                    "when_to_expand": "if paired latency improves",
                    "when_to_abandon": "if correct but slower",
                },
            },
            prior_outcomes=[
                {
                    "hypothesis_id": "h_old",
                    "outcome": "rejected",
                    "reason": "correct_but_not_faster_than_safe_baseline",
                }
            ],
        )

        self.assertEqual(state["schema_version"], "optimization_hypothesis_state_v1")
        self.assertEqual(state["selected_hypothesis"]["hypothesis_id"], "h2")
        self.assertEqual(state["selected_operator_candidate"]["operator_id"], "agent_static_shape_pack")
        self.assertEqual(state["lifecycle_state"], "selected_for_generation")
        self.assertEqual(state["prior_outcomes"][0]["hypothesis_id"], "h_old")

    def test_hypothesis_ledger_tracks_lifecycle_and_next_actions(self):
        selected = build_optimization_hypothesis_state(
            search_hypotheses={
                "hypotheses": [
                    {
                        "hypothesis_id": "h_static",
                        "claim": "Static single CTA mapping reduces latency.",
                        "expected_signal": "lower latency",
                        "new_operator_candidates": [{"operator_id": "static_cta"}],
                    }
                ],
                "search_policy": {
                    "next_hypothesis_id": "h_static",
                    "exploration_mode": "agent_hypothesis_guided",
                },
            },
        )

        ledger = build_hypothesis_ledger(
            previous_ledger=None,
            optimization_hypothesis=selected,
            search_hypothesis_outcome={
                "hypothesis_id": "h_static",
                "candidate_id": "c001",
                "parent_candidate_id": "c000",
                "outcome": "rejected",
                "reason": "correct_but_not_faster_than_safe_baseline",
                "prune_next": True,
                "expand_next": False,
                "requires_rebenchmark": False,
                "new_operator_candidates": [{"operator_id": "static_cta"}],
            },
        )

        self.assertEqual(ledger["schema_version"], "hypothesis_ledger_v1")
        self.assertEqual(ledger["active_hypothesis_id"], "h_static")
        self.assertEqual(ledger["summary"]["rejected"], 1)
        entry = ledger["hypotheses"]["h_static"]
        self.assertEqual(entry["status"], "rejected")
        self.assertEqual(entry["candidate_ids"], ["c001"])
        self.assertEqual(entry["latest_reason"], "correct_but_not_faster_than_safe_baseline")
        self.assertIn("prune", entry["next_allowed_actions"])
        self.assertIn("mutate", entry["next_allowed_actions"])
        self.assertEqual(ledger["recommended_next"]["action"], "mutate")


if __name__ == "__main__":
    unittest.main()
