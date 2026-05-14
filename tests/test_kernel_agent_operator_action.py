from __future__ import annotations

import unittest

from kernel_agent.operator_action import coerce_agent_operator_proposal, normalize_operator_proposal
from kernel_agent.operator_ledger import build_operator_ledger


class OperatorActionTests(unittest.TestCase):
    def test_normalizes_freeform_agent_operator_proposal_without_fixed_action_enum(self):
        proposal = coerce_agent_operator_proposal(
            {
                "agent_action_name": "split reduction into staged warp-local microkernel",
                "operator_id": "triton_local_reduce_pack_single_program",
                "base_operator_ids": ["triton_local_reduce_pack_single_program"],
                "operator_params": {"num_warps": 2},
                "operator_hypothesis": "Changing num_warps may reduce scheduling overhead.",
                "expected_hardware_effect": "lower latency",
                "risk": "medium",
                "why_this_action": "Previous explicit unroll was rejected.",
                "avoid_repeating": ["explicit_unrolled_width16"],
            }
        )
        action = normalize_operator_proposal(proposal)

        self.assertEqual(proposal["schema_version"], "agent_operator_proposal_v1")
        self.assertEqual(proposal["agent_action_name"], "split reduction into staged warp-local microkernel")
        self.assertEqual(action["schema_version"], "normalized_operator_action_v1")
        self.assertEqual(action["raw_agent_action_name"], "split reduction into staged warp-local microkernel")
        self.assertNotIn("action", action)
        self.assertIn("mutation", action["canonical_tags"])
        self.assertEqual(action["operator_id"], "triton_local_reduce_pack_single_program")
        self.assertEqual(action["operator_params"]["num_warps"], 2)
        self.assertEqual(action["base_operator_ids"], ["triton_local_reduce_pack_single_program"])
        self.assertIn("explicit_unrolled_width16", action["avoid_repeating"])

    def test_operator_ledger_marks_rejected_operator_as_mutate_or_retire_candidate(self):
        action = normalize_operator_proposal(
            coerce_agent_operator_proposal(
                {
                    "agent_action_name": "try a warp scheduling mutation",
                    "operator_id": "triton_local_reduce_pack_single_program",
                    "base_operator_ids": ["triton_local_reduce_pack_single_program"],
                    "operator_params": {"num_warps": 2},
                    "operator_hypothesis": "Try a warp scheduling mutation.",
                    "expected_hardware_effect": "lower latency",
                    "risk_analysis": "medium",
                    "action_rationale": "Ledger rejected the previous static unroll.",
                    "avoid_repeating": ["static_unroll"],
                }
            )
        )

        ledger = build_operator_ledger(
            previous_ledger=None,
            operator_action=action,
            operator_application={
                "operator_id": "triton_local_reduce_pack_single_program",
                "operator_params": {"num_warps": 2},
                "parent_candidate_id": "c000",
            },
            optimization_feedback={
                "candidate_id": "c001",
                "correctness_passed": True,
                "accepted": False,
                "improved": False,
                "rejection_reason": "performance_not_improved",
                "candidate_metric": 0.08,
                "baseline_metric": 0.05,
            },
        )

        self.assertEqual(ledger["schema_version"], "operator_ledger_v1")
        self.assertEqual(ledger["active_operator_id"], "triton_local_reduce_pack_single_program")
        entry = ledger["operators"]["triton_local_reduce_pack_single_program"]
        self.assertEqual(entry["status"], "rejected")
        self.assertEqual(entry["attempt_count"], 1)
        self.assertEqual(entry["failure_count"], 1)
        self.assertEqual(entry["candidate_ids"], ["c001"])
        self.assertIn("performance_not_improved", entry["failure_reasons"])
        self.assertIn(entry["recommended_next"], {"mutate", "retire"})


if __name__ == "__main__":
    unittest.main()
