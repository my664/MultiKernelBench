import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_generators import prompt_utils


class ExperiencePromptTests(unittest.TestCase):
    def test_build_experience_summary_text_supports_selective_injection(self):
        experience_context = {
            "task_family": "softmax_like",
            "failure_cases": [
                {
                    "task_name": "softmax",
                    "error_type": "compile_error",
                    "lesson": "avoid dynamic launch helpers",
                }
            ],
            "success_cases": [
                {
                    "task_name": "relu",
                    "status": "success",
                    "lesson": "keep the interface unchanged",
                }
            ],
            "rules": ["prefer stable last-dim softmax"],
            "notes": ["reuse the same dtype contract"],
        }

        full_text = prompt_utils.build_experience_summary_text(experience_context)
        self.assertIn("Relevant experience memory:", full_text)
        self.assertIn("task_family: softmax_like", full_text)
        self.assertIn("failure experience", full_text)
        self.assertIn("success experience", full_text)
        self.assertIn("rules", full_text)
        self.assertIn("notes", full_text)

        failure_only = prompt_utils.build_experience_summary_text(
            experience_context,
            include_successes=False,
        )
        self.assertIn("failure experience", failure_only)
        self.assertNotIn("success experience", failure_only)

        success_only = prompt_utils.build_experience_summary_text(
            experience_context,
            include_failures=False,
        )
        self.assertNotIn("failure experience", success_only)
        self.assertIn("success experience", success_only)

    def test_generate_repair_template_can_inject_experience_memory(self):
        base_prompt = "Base prompt.\n"
        repair_context = {
            "original_code": "def broken():\n    pass",
            "error_message": "missing colon",
            "expected_behavior": "Return a valid implementation.",
            "failure_status": "compile_failed",
        }
        experience_context = {
            "task_family": "activation",
            "failure_cases": [{"task_name": "softmax", "lesson": "stabilize exponentials"}],
            "success_cases": [{"task_name": "relu", "lesson": "keep the public interface"}],
        }

        prompt = prompt_utils.generate_repair_template(
            base_prompt,
            repair_context,
            op="softmax",
            experience_context=experience_context,
        )

        self.assertIn("Relevant experience memory:", prompt)
        self.assertIn("stabilize exponentials", prompt)
        self.assertIn("keep the public interface", prompt)
        self.assertIn("Additional repair guidance:", prompt)

        failure_only_prompt = prompt_utils.generate_repair_template(
            base_prompt,
            repair_context,
            op="softmax",
            experience_context=experience_context,
            include_successes=False,
        )
        self.assertIn("failure experience", failure_only_prompt)
        self.assertNotIn("success experience", failure_only_prompt)

    def test_build_experience_summary_text_reads_lesson_from_metadata(self):
        text = prompt_utils.build_experience_summary_text(
            {
                "task_family": "gemm_fused",
                "rules": [
                    {
                        "kind": "lesson",
                        "metadata": {
                            "lesson": "Never use runtime extension loaders.",
                            "note": "Current policy blocks os/tempfile based staging.",
                            "triggers": ["compile_error"],
                        },
                    }
                ],
            }
        )

        self.assertIn("Never use runtime extension loaders.", text)
        self.assertIn("compile_error", text)

    def test_augment_cuda_activation_prompt_can_append_experience(self):
        base_prompt = "Base prompt."
        experience_context = {
            "task_family": "elementwise",
            "success_cases": ["relu candidate compiled and passed"],
        }

        prompt = prompt_utils.augment_cuda_activation_prompt(
            base_prompt,
            "relu",
            experience_context=experience_context,
        )

        self.assertIn("Additional CUDA kernel requirements", prompt)
        self.assertIn("Relevant experience memory:", prompt)
        self.assertIn("relu candidate compiled and passed", prompt)


class TaskFamilyClassificationTests(unittest.TestCase):
    def test_classify_task_family_routes_requested_families(self):
        self.assertEqual(prompt_utils.classify_task_family("relu", category="activation"), "elementwise")
        self.assertEqual(prompt_utils.classify_task_family("softmax", category="activation"), "softmax_like")
        self.assertEqual(prompt_utils.classify_task_family("sum_reduction_over_a_dimension", category="reduce"), "reduction")
        self.assertEqual(prompt_utils.classify_task_family("layer_norm", category="normalization"), "normalization")
        self.assertEqual(prompt_utils.classify_task_family("standard_matrix_multiplication", category="matmul"), "gemm_fused")
        self.assertEqual(prompt_utils.classify_task_family("custom_all_reduce_kernel", category="fuse"), "collective_like")


class ManifestPolicyPromptTests(unittest.TestCase):
    def test_build_manifest_policy_text_includes_allowed_and_forbidden_items(self):
        policy_text = prompt_utils.build_manifest_policy_text("standard_matrix_multiplication")

        self.assertIn("Task policy constraints:", policy_text)
        self.assertIn("Allowed imports:", policy_text)
        self.assertIn("Forbidden APIs/patterns:", policy_text)
        self.assertIn("torch.utils.cpp_extension.load", policy_text)


if __name__ == "__main__":
    unittest.main()
