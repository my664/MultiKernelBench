import unittest

from kernel_agent.prompt_sanitization import strip_legacy_prompt_fields


class KernelAgentPromptSanitizationTests(unittest.TestCase):
    def test_strip_legacy_prompt_fields_removes_nested_compat_prompt_payloads(self):
        payload = {
            "next_action": "repair",
            "prompt_requirements": ["legacy"],
            "repair_policy": {
                "mode": "local_patch",
                "prompt_context": {"candidate_code": "old"},
                "nested": [{"prompt_requirements": {"old": True}, "operator": "repair"}],
            },
        }

        sanitized = strip_legacy_prompt_fields(payload)

        self.assertEqual(sanitized["next_action"], "repair")
        self.assertEqual(sanitized["repair_policy"]["mode"], "local_patch")
        self.assertEqual(sanitized["repair_policy"]["nested"][0]["operator"], "repair")
        self.assertNotIn("prompt_requirements", sanitized)
        self.assertNotIn("prompt_context", sanitized["repair_policy"])
        self.assertNotIn("prompt_requirements", sanitized["repair_policy"]["nested"][0])


if __name__ == "__main__":
    unittest.main()
