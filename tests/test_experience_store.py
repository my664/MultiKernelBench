import json
import tempfile
import unittest
from pathlib import Path

from utils.experience_store import ExperienceStore, build_environment_fingerprint, load_experience_store


class ExperienceStoreTests(unittest.TestCase):
    def test_record_persist_and_reload_success_failure_and_environment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store_path = Path(temp_dir) / "experience_store.json"
            store = ExperienceStore(path=store_path)

            env = build_environment_fingerprint(extra={"cuda_home": "/usr"})
            env_record = store.add_environment_fingerprint(env)

            failure = store.record_failure_case(
                "relu",
                task_family="activation",
                category="activation",
                candidate_id="relu-c000",
                generation_round=0,
                status="compile_failed",
                stage_reached="correctness",
                error_type="compile_error",
                error_message="missing semicolon",
                failure_summary={
                    "error_type": "compile_error",
                    "error_message": "missing semicolon",
                    "status": "compile_failed",
                },
                metadata={"backend": "cuda"},
                environment=env,
                source="evaluation",
            )
            success = store.record_success_case(
                "relu",
                task_family="activation",
                category="activation",
                candidate_id="relu-c001",
                generation_round=1,
                stage_reached="done",
                metadata={"backend": "cuda"},
                environment=env,
                source="evaluation",
            )

            saved_path = store.save()
            self.assertEqual(saved_path, str(store_path))
            self.assertTrue(store_path.exists())

            loaded = ExperienceStore.load(store_path)
            self.assertEqual(loaded.to_dict()["record_count"], 2)
            self.assertEqual(loaded.to_dict()["environment_fingerprint_count"], 1)

            summary_all = loaded.summarize()
            self.assertEqual(summary_all["record_count"], 2)
            self.assertEqual(summary_all["success_count"], 1)
            self.assertEqual(summary_all["failure_count"], 1)
            self.assertEqual(summary_all["task_family_breakdown"]["activation"]["total"], 2)
            self.assertEqual(summary_all["task_family_breakdown"]["activation"]["success"], 1)
            self.assertEqual(summary_all["task_family_breakdown"]["activation"]["failure"], 1)
            self.assertEqual(summary_all["error_type_breakdown"]["compile_error"], 1)
            self.assertEqual(summary_all["kind_breakdown"]["failure"], 1)
            self.assertEqual(summary_all["kind_breakdown"]["success"], 1)

            summary_failure = loaded.summarize(task_family="activation", error_type="compile_error")
            self.assertEqual(summary_failure["record_count"], 1)
            self.assertEqual(summary_failure["success_count"], 0)
            self.assertEqual(summary_failure["failure_count"], 1)
            self.assertEqual(summary_failure["recent_records"][0]["candidate_id"], "relu-c000")

            self.assertEqual(failure["environment_fingerprint_id"], env_record["fingerprint_id"])
            self.assertEqual(success["environment_fingerprint_id"], env_record["fingerprint_id"])

            payload = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], "experience_store_v1")
            self.assertEqual(len(payload["records"]), 2)
            self.assertEqual(len(payload["environment_fingerprints"]), 1)

    def test_record_evaluation_result_and_select_examples(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ExperienceStore(path=Path(temp_dir) / "experience_store.json")

            store.record_evaluation_result(
                {
                    "task_name": "softmax",
                    "category": "activation",
                    "status": "correctness_failed",
                    "stage_reached": "correctness",
                    "failure_summary": {
                        "error_type": "correctness_error",
                        "error_message": "mismatched output",
                    },
                },
                candidate_id="softmax-c000",
                generation_round=0,
                source="evaluation",
            )
            store.record_evaluation_result(
                {
                    "task_name": "softmax",
                    "category": "activation",
                    "status": "success",
                    "stage_reached": "done",
                },
                candidate_id="softmax-c001",
                generation_round=1,
                source="evaluation",
            )
            store.record_evaluation_result(
                {
                    "task_name": "softmax",
                    "category": "activation",
                    "status": "success",
                    "stage_reached": "done",
                    "benchmark": {
                        "latency": 1.0,
                        "baseline_latency": 2.0,
                        "speedup": 2.0,
                        "latency_stat": "mean",
                        "metrics": {
                            "p50_latency": 0.9,
                            "p90_latency": 1.2,
                            "effective_bandwidth_gbps": 123.4,
                        },
                    },
                    "performance": {
                        "mean_latency": 1.0,
                        "std_latency": 0.1,
                    },
                },
                candidate_id="softmax-c002",
                generation_round=2,
                source="evaluation",
            )

            examples = store.select_examples(task_family="activation", limit=1)
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0]["task_name"], "softmax")

            summary = store.summarize(task_family="activation")
            self.assertEqual(summary["success_count"], 2)
            self.assertEqual(summary["failure_count"], 1)
            self.assertEqual(summary["error_type_breakdown"]["correctness_error"], 1)
            success_examples = store.select_examples(task_family="activation", kind="success", limit=5)
            self.assertEqual(success_examples[0]["metadata"]["performance"]["speedup"], 2.0)
            self.assertEqual(success_examples[0]["metadata"]["performance"]["effective_bandwidth_gbps"], 123.4)

    def test_load_experience_store_helper(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store_path = Path(temp_dir) / "experience_store.json"
            store = ExperienceStore(path=store_path)
            store.record_success_case("relu", task_family="activation")
            store.save()

            helper_loaded = load_experience_store(store_path)
            self.assertEqual(helper_loaded.to_dict()["record_count"], 1)
            self.assertEqual(helper_loaded.summarize()["success_count"], 1)

    def test_load_recovers_from_trailing_garbage_and_save_rewrites_clean_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store_path = Path(temp_dir) / "experience_store.json"
            store = ExperienceStore(path=store_path)
            store.record_success_case("relu", task_family="activation")
            store.save()
            store_path.write_text(store_path.read_text(encoding="utf-8") + 'rprint_count": 1\n}', encoding="utf-8")

            loaded = ExperienceStore.load(store_path)
            self.assertEqual(loaded.to_dict()["record_count"], 1)
            self.assertEqual(loaded.summarize()["success_count"], 1)

            loaded.record_success_case("relu", task_family="activation", candidate_id="relu-c001")
            loaded.save()
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["record_count"], 2)

    def test_record_prompt_lesson_persists_and_counts_separately(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store_path = Path(temp_dir) / "experience_store.json"
            store = ExperienceStore(path=store_path)
            store.record_prompt_lesson(
                task_family="softmax_like",
                lesson="Use pure torch softmax style tensor expressions only.",
                note="Avoid runtime extensions.",
                metadata={"triggers": ["environment_error"]},
                source="manual_prompt_policy",
            )
            store.save()

            loaded = ExperienceStore.load(store_path)
            lessons = loaded.select_examples(task_family="softmax_like", kind="lesson", limit=5)
            summary = loaded.summarize(task_family="softmax_like")

            self.assertEqual(len(lessons), 1)
            self.assertEqual(lessons[0]["kind"], "lesson")
            self.assertEqual(lessons[0]["lesson"], "Use pure torch softmax style tensor expressions only.")
            self.assertEqual(summary["lesson_count"], 1)
            self.assertEqual(summary["failure_count"], 0)

    def test_record_optimization_lesson_persists_scope_confidence_and_contradictions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store_path = Path(temp_dir) / "experience_store.json"
            store = ExperienceStore(path=store_path)
            record = store.record_optimization_lesson(
                task_family="communication",
                lesson="Avoid single-program full tensor reduction for tiny local_sum_shard_pack.",
                applies_to=["triton_local_reduce_pack_single_program"],
                avoid_when=["candidate_slower_than_safe_baseline"],
                confidence="medium",
                scope="task_local",
                evidence_strength="single_task_local_rejection",
                operator_family="triton_local_reduce_pack",
                bottleneck_type="candidate_slower_than_safe_baseline",
                supporting_attempt_ids=["local_sum_shard_pack-c020"],
                contradicted_by=["future-candidate-id"],
                hardware_scope={"gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU"},
                shape_scope={"input_shapes": [[4, 8, 16]]},
                task_scope={"task_name": "local_sum_shard_pack", "task_family": "communication"},
                source="test",
            )
            store.save()

            loaded = ExperienceStore.load(store_path)
            lessons = loaded.select_examples(task_family="communication", kind="optimization_lesson", limit=5)

        self.assertEqual(record["scope"], "task_local")
        self.assertEqual(record["confidence"], "medium")
        self.assertEqual(record["evidence_strength"], "single_task_local_rejection")
        self.assertEqual(record["operator_family"], "triton_local_reduce_pack")
        self.assertEqual(record["bottleneck_type"], "candidate_slower_than_safe_baseline")
        self.assertEqual(record["contradicted_by"], ["future-candidate-id"])
        self.assertEqual(lessons[0]["shape_scope"], {"input_shapes": [[4, 8, 16]]})
        self.assertEqual(lessons[0]["metadata"]["scope"], "task_local")


if __name__ == "__main__":
    unittest.main()
