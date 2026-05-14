from __future__ import annotations

import unittest
from unittest.mock import patch

from kernel_agent.agent_runtime import get_last_runtime_metadata, is_agent_model, run_agent_schema


class AgentSchemaRunnerTests(unittest.TestCase):
    def test_run_agent_schema_uses_project_llm_runtime_without_llm_cli(self):
        class FakeRuntime:
            last_call_metadata = {}

            @classmethod
            def from_env(cls):
                return cls()

            def run_json(self, prompt, schema, *, role=None, timeout_sec=600):
                self.last_call_metadata = {
                    "runtime_backend": "direct_llm",
                    "provider": "openai_compatible",
                    "role": role,
                    "timeout_sec": timeout_sec,
                    "status": "success",
                }
                return {"answer": "ok"}

        with patch(
            "kernel_agent.agent_runtime.schema_runner.OpenAICompatibleRuntime",
            FakeRuntime,
        ):
            payload = run_agent_schema(
                "You are the critic_thought_agent. Return JSON.",
                {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
                timeout_sec=11,
            )

        self.assertEqual(payload, {"answer": "ok"})
        self.assertEqual(get_last_runtime_metadata()["runtime_backend"], "direct_llm")
        self.assertEqual(get_last_runtime_metadata()["role"], "critic_thought_agent")

    def test_llm_names_select_agent_runtime(self):
        self.assertTrue(is_agent_model("llm"))
        self.assertTrue(is_agent_model("direct_llm"))
        self.assertFalse(is_agent_model("demo-model"))


if __name__ == "__main__":
    unittest.main()
