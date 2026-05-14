import unittest

from kernel_agent.role_contracts import (
    PLANNER_ALLOWED_ACTIONS,
    get_role_contract,
    role_contract_prompt_payload,
    role_output_schema,
)


class KernelAgentRoleContractsTests(unittest.TestCase):
    def test_role_contracts_define_hard_role_boundaries(self):
        critic = get_role_contract("critic")
        planner = get_role_contract("planner")
        generator = get_role_contract("generator")

        self.assertEqual(critic["purpose"], "explain_past")
        self.assertIn("generate_code", critic["must_not"])
        self.assertEqual(planner["purpose"], "decide_future")
        self.assertEqual(planner["allowed_actions"], list(PLANNER_ALLOWED_ACTIONS))
        self.assertIn("execute_bench", planner["must_not"])
        self.assertNotIn("available_variation_operators", planner)
        self.assertEqual(generator["purpose"], "produce_next_candidate")
        self.assertIn("choose_rollback", generator["must_not"])
        repair_policy = get_role_contract("repair_policy")
        self.assertEqual(repair_policy["purpose"], "constrain_repair_action")
        self.assertIn("choose_next_round", repair_policy["must_not"])
        self.assertIn("allowed_modes", repair_policy)

    def test_role_contract_prompt_payload_is_json_safe_copy(self):
        payload = role_contract_prompt_payload("planner")
        payload["allowed_actions"].append("mutated")

        self.assertNotIn("mutated", get_role_contract("planner")["allowed_actions"])
        self.assertEqual(payload["role"], "planner")

    def test_role_output_schemas_are_centralized_json_safe_copies(self):
        schema = role_output_schema("repair_policy")
        schema["required"].append("mutated")

        self.assertNotIn("mutated", role_output_schema("repair_policy")["required"])
        self.assertEqual(role_output_schema("generator")["required"], ["code", "summary"])

    def test_planner_role_schema_leaves_operator_proposal_to_episode_agent(self):
        schema = role_output_schema("planner")
        self.assertNotIn("variation_operator_id", schema["required"])
        self.assertNotIn("operator_application", schema["required"])
        self.assertIn("use_episode_agent", schema["properties"])


if __name__ == "__main__":
    unittest.main()
