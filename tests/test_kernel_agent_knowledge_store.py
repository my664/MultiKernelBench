import tempfile
import unittest
from pathlib import Path

from kernel_agent.knowledge_store import KnowledgeStore, query_knowledge


class KernelAgentKnowledgeStoreTests(unittest.TestCase):
    def test_query_returns_public_knowledge_filtered_by_task_family_language_and_error_type(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "knowledge_store.json"
            store = KnowledgeStore(path=store_path)
            store.add_entry(
                title="Triton compile repair",
                task_family="communication",
                language="triton",
                error_type="compile_error",
                tags=["repair", "compile"],
                summary="Public compile repair guidance for Triton kernels.",
                content="Check constexpr usage, launch signature, and tl.arange bounds.",
                source_type="curated_note",
                source_label="Triton compile checklist",
            )
            store.add_entry(
                title="CUDA compile repair",
                task_family="activation",
                language="cuda",
                error_type="compile_error",
                tags=["repair", "compile"],
                summary="Public compile repair guidance for CUDA kernels.",
                content="Check kernel declarations and launch configuration.",
                source_type="public_pattern",
                source_label="CUDA kernel checklist",
            )
            store.save()

            records = store.query(
                task_family="communication",
                language="triton",
                error_type="compile_error",
                limit=5,
            )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["title"], "Triton compile repair")
        self.assertEqual(records[0]["source_type"], "curated_note")

    def test_rejects_non_public_source_type(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "knowledge_store.json"
            store = KnowledgeStore(path=store_path)

            with self.assertRaises(ValueError):
                store.add_entry(
                    title="Run-derived lesson",
                    task_family="communication",
                    language="triton",
                    error_type="compile_error",
                    tags=["repair"],
                    summary="Should not be accepted into public knowledge.",
                    content="Derived from local run history.",
                    source_type="run_generated",
                    source_label="illegal",
                )

    def test_query_knowledge_returns_tool_result_payload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "knowledge_store.json"
            store = KnowledgeStore(path=store_path)
            store.add_entry(
                title="General correctness rule",
                task_family="general",
                language="any",
                error_type="correctness_error",
                tags=["correctness"],
                summary="Public correctness rule.",
                content="Check reference outputs before optimization.",
                source_type="public_doc",
                source_label="General rule",
            )
            store.save()

            result = query_knowledge(
                "communication",
                language="triton",
                error_type="correctness_error",
                store_path=store_path,
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.stage, "query_knowledge")
        self.assertEqual(len(result.payload["entries"]), 1)
        self.assertEqual(result.payload["entries"][0]["title"], "General correctness rule")


if __name__ == "__main__":
    unittest.main()
