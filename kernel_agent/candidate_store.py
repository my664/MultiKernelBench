from __future__ import annotations

from copy import deepcopy
from typing import Any


PERFORMANCE_SUMMARY_FIELDS = (
    "latency",
    "baseline_latency",
    "speedup",
    "speedup_delta",
    "throughput",
    "effective_bandwidth_gbps",
    "baseline_effective_bandwidth_gbps",
    "bandwidth_gain_vs_reference",
    "memory_allocated",
    "memory_reserved",
    "variance",
    "std_latency",
    "p50_latency",
    "p90_latency",
)


def _benchmark_value(benchmark: dict[str, Any], key: str) -> Any:
    if key in benchmark:
        return benchmark.get(key)
    details = benchmark.get("details") if isinstance(benchmark.get("details"), dict) else {}
    return details.get(key)


def normalize_evaluation_result(evaluation_result: dict[str, Any] | None) -> dict[str, Any]:
    result = deepcopy(evaluation_result) if evaluation_result else {}
    status = result.get("status")
    correctness = result.get("correctness")
    benchmark = result.get("benchmark")

    if not isinstance(correctness, dict):
        correctness = {}
    if not isinstance(benchmark, dict):
        benchmark = {}

    if status == "success":
        result.setdefault("compiled", True)
        correctness.setdefault("passed", True)
        benchmark.setdefault("executed", True)
    elif status == "benchmark_failed":
        result.setdefault("compiled", True)
        correctness.setdefault("passed", True)
        benchmark.setdefault("executed", False)
    elif status == "correctness_failed":
        result.setdefault("compiled", True)
        correctness.setdefault("passed", False)
    elif status in {"compile_failed", "precheck_failed"}:
        result.setdefault("compiled", False)
        correctness.setdefault("passed", False)

    result["correctness"] = correctness
    result["benchmark"] = benchmark
    return result


def build_evaluation_summary(evaluation_result: dict[str, Any] | None) -> dict[str, Any]:
    normalized = normalize_evaluation_result(evaluation_result)
    correctness = normalized.get("correctness")
    benchmark = normalized.get("benchmark")
    correctness_passed = correctness.get("passed") if isinstance(correctness, dict) else None
    summary = {
        "status": normalized.get("status"),
        "compiled": normalized.get("compiled"),
        "correctness_passed": correctness_passed,
        "stage_reached": normalized.get("stage_reached"),
        "failure_summary": deepcopy(normalized.get("failure_summary")),
    }
    if isinstance(benchmark, dict):
        for key in PERFORMANCE_SUMMARY_FIELDS:
            summary[key] = _benchmark_value(benchmark, key)
    else:
        summary["speedup"] = None
        summary["latency"] = None
    return summary


def _default_generated_implementation(*, code: str, language: str, existing: dict[str, Any] | None = None) -> dict[str, Any]:
    implementation = deepcopy(existing) if isinstance(existing, dict) else {}
    implementation.setdefault("generated_kernel_code", code)
    implementation.setdefault("generated_launcher_code", "")
    implementation.setdefault("generated_comm_schedule", {})
    implementation.setdefault("implementation_backend", language)
    return implementation


def _default_lifecycle_stage(*, code: str, measurement: dict[str, Any] | None = None, lifecycle_stage: Any = None) -> str:
    if isinstance(lifecycle_stage, str) and lifecycle_stage:
        return lifecycle_stage
    if isinstance(measurement, dict) and measurement:
        return "measurement"
    return "generated_implementation" if code else "fusion_plan"


def _ensure_tile_fusion_candidate_fields(candidate: dict[str, Any], *, language: str) -> dict[str, Any]:
    code = str(candidate.get("code") or "")
    candidate.setdefault("candidate_kind", "tile_fusion_candidate")
    candidate.setdefault("tile_graph", {})
    candidate.setdefault("tile_community", {})
    candidate.setdefault("fusion_plan", {})
    candidate["generated_implementation"] = _default_generated_implementation(
        code=code,
        language=language,
        existing=candidate.get("generated_implementation"),
    )
    candidate.setdefault("measurement", {})
    candidate.setdefault("lesson", {})
    candidate["lifecycle_stage"] = _default_lifecycle_stage(
        code=code,
        measurement=candidate.get("measurement"),
        lifecycle_stage=candidate.get("lifecycle_stage"),
    )
    return candidate


class CandidateStore:
    def __init__(self, task_name: str, language: str, task_family: str | None = None) -> None:
        self.task_name = task_name
        self.language = language
        self.task_family = task_family or "unknown"
        self._candidates: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}

    def _next_candidate_id(self) -> tuple[str, int]:
        candidate_index = len(self._candidates)
        return f"{self.task_name}-c{candidate_index:03d}", candidate_index

    def append_candidate(
        self,
        *,
        code: str,
        generation_round: int,
        island_id: str | None = None,
        parent_candidate_id: str | None = None,
        origin: str = "initial",
        strategy: str | None = None,
        prompt_snapshot: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        status: str | None = None,
        tile_graph: dict[str, Any] | None = None,
        tile_community: dict[str, Any] | None = None,
        fusion_plan: dict[str, Any] | None = None,
        generated_implementation: dict[str, Any] | None = None,
        lesson: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        inherited_island_id = island_id
        if inherited_island_id is None and parent_candidate_id:
            parent = self.get_candidate(parent_candidate_id)
            inherited_island_id = parent.get("island_id")
        if inherited_island_id is None:
            inherited_island_id = "default"

        candidate_id, candidate_index = self._next_candidate_id()
        candidate = {
            "candidate_id": candidate_id,
            "candidate_index": candidate_index,
            "task_name": self.task_name,
            "language": self.language,
            "generation_round": generation_round,
            "parent_candidate_id": parent_candidate_id,
            "island_id": inherited_island_id,
            "origin": origin,
            "strategy": strategy,
            "code": code,
            "prompt_snapshot": deepcopy(prompt_snapshot),
            "evaluation": None,
            "evaluation_summary": None,
            "record_summary": None,
            "checkpoint": None,
            "status": status or "generated",
            "tags": list(tags or []),
            "metadata": deepcopy(metadata) if metadata else {},
        }
        if isinstance(tile_graph, dict):
            candidate["tile_graph"] = deepcopy(tile_graph)
        if isinstance(tile_community, dict):
            candidate["tile_community"] = deepcopy(tile_community)
        if isinstance(fusion_plan, dict):
            candidate["fusion_plan"] = deepcopy(fusion_plan)
        if isinstance(generated_implementation, dict):
            candidate["generated_implementation"] = deepcopy(generated_implementation)
        if isinstance(lesson, dict):
            candidate["lesson"] = deepcopy(lesson)
        candidate = _ensure_tile_fusion_candidate_fields(candidate, language=self.language)
        self._candidates.append(candidate)
        self._by_id[candidate_id] = candidate
        return deepcopy(candidate)

    def get_candidate(self, candidate_id: str) -> dict[str, Any]:
        candidate = self._by_id.get(candidate_id)
        if candidate is None:
            raise KeyError(f"unknown candidate_id: {candidate_id}")
        return candidate

    def attach_evaluation(self, candidate_id: str, evaluation_result: dict[str, Any] | None) -> dict[str, Any]:
        candidate = self.get_candidate(candidate_id)
        normalized_evaluation = normalize_evaluation_result(evaluation_result)
        candidate["evaluation"] = normalized_evaluation if normalized_evaluation else None
        candidate["evaluation_summary"] = build_evaluation_summary(normalized_evaluation)
        candidate["status"] = candidate["evaluation_summary"].get("status") or candidate["status"]
        candidate["measurement"] = {
            "status": candidate["evaluation_summary"].get("status"),
            "correctness_passed": candidate["evaluation_summary"].get("correctness_passed"),
            "evaluation_summary": deepcopy(candidate["evaluation_summary"]),
        }
        candidate["lifecycle_stage"] = "measurement"
        if candidate["evaluation_summary"].get("correctness_passed") is True:
            checkpoint = {
                "kind": "correct",
                "candidate_id": candidate_id,
                "generation_round": candidate.get("generation_round"),
                "status": candidate["status"],
            }
            for key in PERFORMANCE_SUMMARY_FIELDS:
                value = candidate["evaluation_summary"].get(key)
                if value is not None:
                    checkpoint[key] = value
            candidate["checkpoint"] = checkpoint
        else:
            candidate["checkpoint"] = None
        return deepcopy(candidate)

    def attach_record(self, candidate_id: str, record_result: dict[str, Any] | None) -> dict[str, Any]:
        candidate = self.get_candidate(candidate_id)
        candidate["record_summary"] = deepcopy(record_result) if record_result else None
        return deepcopy(candidate)

    def list_candidates(
        self,
        *,
        island_id: str | None = None,
        generation_round: int | None = None,
    ) -> list[dict[str, Any]]:
        items = self._candidates
        if island_id is not None:
            items = [candidate for candidate in items if candidate.get("island_id") == island_id]
        if generation_round is not None:
            items = [candidate for candidate in items if candidate.get("generation_round") == generation_round]
        return [deepcopy(candidate) for candidate in items]

    def list_islands(self) -> list[str]:
        return sorted({candidate["island_id"] for candidate in self._candidates})

    def list_correct_checkpoints(self, *, island_id: str | None = None) -> list[dict[str, Any]]:
        checkpoints = []
        for candidate in self.list_candidates(island_id=island_id):
            checkpoint = candidate.get("checkpoint")
            if isinstance(checkpoint, dict) and checkpoint.get("kind") == "correct":
                checkpoints.append(deepcopy(checkpoint))
        return checkpoints

    def lineage_root_ids(self, *, island_id: str | None = None) -> list[str]:
        return [
            candidate["candidate_id"]
            for candidate in self.list_candidates(island_id=island_id)
            if candidate.get("parent_candidate_id") is None
        ]

    def latest_generation_round(self, *, island_id: str | None = None) -> int | None:
        rounds = [candidate.get("generation_round") for candidate in self.list_candidates(island_id=island_id)]
        rounds = [round_id for round_id in rounds if isinstance(round_id, int)]
        if not rounds:
            return None
        return max(rounds)

    def get_lineage(self, candidate_id: str) -> list[dict[str, Any]]:
        lineage = []
        current = self.get_candidate(candidate_id)
        while current is not None:
            lineage.append(deepcopy(current))
            parent_candidate_id = current.get("parent_candidate_id")
            if not parent_candidate_id:
                break
            current = self.get_candidate(parent_candidate_id)
        lineage.reverse()
        return lineage

    def to_state(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "language": self.language,
            "task_family": self.task_family,
            "candidates": deepcopy(self._candidates),
        }

    @classmethod
    def from_state(cls, payload: dict[str, Any]) -> "CandidateStore":
        store = cls(
            task_name=str(payload.get("task_name") or ""),
            language=str(payload.get("language") or "cuda"),
            task_family=str(payload.get("task_family") or "unknown"),
        )
        candidates = deepcopy(payload.get("candidates") or [])
        if isinstance(candidates, list):
            for candidate in candidates:
                if isinstance(candidate, dict):
                    candidate.setdefault("checkpoint", None)
                    _ensure_tile_fusion_candidate_fields(candidate, language=store.language)
            store._candidates = candidates
            store._by_id = {
                candidate["candidate_id"]: candidate
                for candidate in candidates
                if isinstance(candidate, dict) and candidate.get("candidate_id")
            }
        return store
