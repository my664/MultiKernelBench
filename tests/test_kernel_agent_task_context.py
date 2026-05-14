import unittest
from unittest.mock import patch

from kernel_agent.schemas import ToolResult


class KernelAgentTaskContextTests(unittest.TestCase):
    def test_build_initial_context_combines_core_resources(self):
        from kernel_agent import task_context

        with patch.object(
            task_context.tools,
            "read_reference",
            side_effect=AssertionError("reference should be retrieved on demand"),
        ) as mock_reference, patch.object(
            task_context.tools,
            "read_manifest",
            return_value=ToolResult(
                ok=True,
                stage="read_manifest",
                payload={"task_name": "transpose_last_two_dims", "tier": "smoke"},
            ),
        ) as mock_manifest, patch.object(
            task_context.tools,
            "query_experience",
            return_value=ToolResult(
                ok=True,
                stage="query_experience",
                payload={"successes": [], "failures": [], "lessons": []},
            ),
        ) as mock_experience:
            payload = task_context.build_initial_context(
                "transpose_last_two_dims",
                language="triton",
                tier="smoke",
                error_type="compile_error",
                experience_limit=3,
            )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["stage"], "initial_context")
        self.assertEqual(payload["task_name"], "transpose_last_two_dims")
        self.assertEqual(payload["task_family"], "communication")
        self.assertEqual(payload["language"], "triton")
        self.assertEqual(payload["tier"], "smoke")
        self.assertNotIn("reference", payload)
        self.assertIn("contracts", payload)
        self.assertIn("contract", payload)
        self.assertIn("manifest", payload)
        self.assertIs(payload["contracts"]["manifest"], payload["manifest"])
        self.assertIs(payload["contract"]["manifest"], payload["manifest"])
        self.assertIs(payload["contract"], payload["contracts"])
        self.assertIn("experience", payload)
        self.assertEqual(payload["fusion_goal"]["final_target"], "distributed_multi_operator_fusion")
        self.assertEqual(payload["fusion_profile"]["fusion_stage"], "primitive_correctness")
        self.assertIn("layout_transform", payload["fusion_profile"]["primitive_ids"])
        self.assertNotIn("primitive_catalog", payload)
        self.assertIn("context_resources", payload)
        self.assertIs(payload["resource_manifest"], payload["context_resources"])
        self.assertEqual(payload["context_resources"]["contracts"]["manifest"]["tool_name"], "read_manifest")
        self.assertNotIn("reference", payload["context_resources"])
        self.assertEqual(payload["context_resources"]["knowledge"]["task_reference"]["tool_name"], "read_reference")
        self.assertIn("primitive_catalog", payload["context_resources"]["knowledge"])
        self.assertEqual(payload["context_resources"]["knowledge"]["primitive_catalog"]["tool_name"], "query_primitive_catalog")
        self.assertIn("errors", payload)
        self.assertEqual(payload["errors"], [{"error_type": "compile_error"}])
        mock_reference.assert_not_called()
        mock_manifest.assert_called_once_with("transpose_last_two_dims", tier="smoke")
        mock_experience.assert_called_once_with("communication", error_type="compile_error", limit=3)

    def test_build_repair_context_adds_failure_context_and_candidate_summary(self):
        from kernel_agent import task_context

        failure_summary = {"error_type": "compile_error", "error_message": "missing kernel"}
        candidate_summary = {"candidate_id": "transpose_last_two_dims-c001", "status": "compile_failed"}

        with patch.object(
            task_context.tools,
            "read_reference",
            side_effect=AssertionError("reference should be retrieved on demand"),
        ), patch.object(
            task_context.tools,
            "read_manifest",
            return_value=ToolResult(
                ok=True,
                stage="read_manifest",
                payload={"task_name": "transpose_last_two_dims", "tier": "smoke"},
            ),
        ), patch.object(
            task_context.tools,
            "query_experience",
            return_value=ToolResult(
                ok=True,
                stage="query_experience",
                payload={"successes": [], "failures": [], "lessons": []},
            ),
        ):
            payload = task_context.build_repair_context(
                "transpose_last_two_dims",
                language="triton",
                tier="smoke",
                failure_summary=failure_summary,
                candidate_summary=candidate_summary,
                error_type="compile_error",
                experience_limit=2,
            )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["stage"], "repair_context")
        self.assertEqual(payload["failure_context"], failure_summary)
        self.assertEqual(payload["candidate_summary"], candidate_summary)
        self.assertEqual(payload["errors"], [{"error_type": "compile_error"}])

    def test_build_initial_context_collects_underlying_tool_errors(self):
        from kernel_agent import task_context

        with patch.object(
            task_context.tools,
            "read_reference",
            side_effect=AssertionError("reference should be retrieved on demand"),
        ), patch.object(
            task_context.tools,
            "read_manifest",
            return_value=ToolResult(
                ok=False,
                stage="read_manifest",
                error="manifest missing",
            ),
        ), patch.object(
            task_context.tools,
            "query_experience",
            return_value=ToolResult(
                ok=False,
                stage="query_experience",
                error="store unavailable",
            ),
        ):
            payload = task_context.build_initial_context("relu")

        self.assertFalse(payload["ok"])
        self.assertIn({"stage": "read_manifest", "error": "manifest missing"}, payload["errors"])
        self.assertIn({"stage": "query_experience", "error": "store unavailable"}, payload["errors"])

    def test_build_initial_context_marks_manifest_language_mismatch_as_preflight_error(self):
        from kernel_agent import task_context

        with patch.object(
            task_context.tools,
            "read_manifest",
            return_value=ToolResult(
                ok=True,
                stage="read_manifest",
                payload={"task_name": "relu", "tier": "smoke", "allowed_libs": ["torch"]},
            ),
        ), patch.object(
            task_context.tools,
            "query_experience",
            return_value=ToolResult(
                ok=True,
                stage="query_experience",
                payload={"successes": [], "failures": [], "lessons": []},
            ),
        ):
            payload = task_context.build_initial_context("relu", language="triton")

        self.assertFalse(payload["ok"])
        self.assertEqual(payload["language_preflight"]["status"], "unsupported_task_language")
        self.assertFalse(payload["language_preflight"]["supported"])
        self.assertEqual(payload["language_preflight"]["language"], "triton")
        self.assertEqual(payload["language_preflight"]["allowed_libs"], ["torch"])
        self.assertIn(
            {
                "error_type": "unsupported_task_language",
                "language": "triton",
                "allowed_libs": ["torch"],
                "required_libs": ["triton"],
            },
            payload["errors"],
        )

    def test_build_repair_context_keeps_positional_error_type_compatibility(self):
        from kernel_agent import task_context

        with patch.object(
            task_context.tools,
            "read_reference",
            side_effect=AssertionError("reference should be retrieved on demand"),
        ), patch.object(
            task_context.tools,
            "read_manifest",
            return_value=ToolResult(
                ok=True,
                stage="read_manifest",
                payload={"task_name": "relu", "tier": "smoke"},
            ),
        ), patch.object(
            task_context.tools,
            "query_experience",
            return_value=ToolResult(
                ok=True,
                stage="query_experience",
                payload={"successes": [], "failures": [], "lessons": []},
            ),
        ) as mock_experience:
            payload = task_context.build_repair_context(
                "relu",
                "cuda",
                "smoke",
                {"error_type": "compile_error"},
                {"candidate_id": "relu-c000"},
                "compile_error",
                7,
            )

        self.assertEqual(payload["errors"], [{"error_type": "compile_error"}])
        self.assertNotIn("candidate_code", payload)
        mock_experience.assert_called_once_with("activation", error_type="compile_error", limit=7)


if __name__ == "__main__":
    unittest.main()
