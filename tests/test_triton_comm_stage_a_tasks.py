import importlib.util
from pathlib import Path
import unittest

from dataset import category2exampleop, dataset
from prompt_generators.prompt_utils import classify_task_family
from utils.task_manifest import get_task_definition


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMUNICATION_TASKS = (
    "transpose_last_two_dims",
    "interleaved_shard_pack",
    "scaled_interleaved_shard_pack",
    "relu_interleaved_shard_pack",
    "local_sum_shard_pack",
)

COMMUNICATION_TASK_FAMILIES = {
    "transpose_last_two_dims": "layout_transform",
    "interleaved_shard_pack": "layout_transform",
    "scaled_interleaved_shard_pack": "fused_pack",
    "relu_interleaved_shard_pack": "fused_pack",
    "local_sum_shard_pack": "local_reduce_pack",
}


def _load_reference_module(task_name: str):
    task_path = PROJECT_ROOT / "reference" / "communication" / f"{task_name}.py"
    assert task_path.exists(), f"missing reference file: {task_path}"

    spec = importlib.util.spec_from_file_location(task_name, task_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TritonCommunicationStageATaskTests(unittest.TestCase):
    def test_tasks_are_registered_in_dataset(self):
        for task_name in COMMUNICATION_TASKS:
            with self.subTest(task_name=task_name):
                self.assertIn(task_name, dataset)
                self.assertEqual(dataset[task_name]["category"], "communication")
        self.assertEqual(category2exampleop["communication"], "transpose_last_two_dims")

    def test_communication_tasks_classify_to_layout_transform_family(self):
        for task_name, expected_family in COMMUNICATION_TASK_FAMILIES.items():
            with self.subTest(task_name=task_name):
                self.assertEqual(
                    classify_task_family(task_name, category="communication"),
                    expected_family,
                )

    def test_manifests_and_references_are_loadable(self):
        for task_name in COMMUNICATION_TASKS:
            with self.subTest(task_name=task_name):
                task_definition = get_task_definition(task_name)
                manifest = task_definition["manifest"]

                self.assertEqual(task_definition["category"], "communication")
                self.assertEqual(manifest["task_name"], task_name)
                self.assertEqual(manifest["category"], "communication")
                self.assertIn("torch", manifest["allowed_libs"])
                self.assertIn("triton", manifest["allowed_libs"])

                module = _load_reference_module(task_name)
                self.assertTrue(hasattr(module, "Model"))
                self.assertTrue(callable(getattr(module, "get_inputs", None)))
                self.assertTrue(callable(getattr(module, "get_init_inputs", None)))

                model = module.Model(*module.get_init_inputs())
                inputs = module.get_inputs()
                output = model(*inputs)
                self.assertIsNotNone(output)

if __name__ == "__main__":
    unittest.main()
