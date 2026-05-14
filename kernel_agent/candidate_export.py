from __future__ import annotations

from copy import deepcopy
from typing import Any

from kernel_agent.candidate_store import CandidateStore
from kernel_agent.population_view import PopulationView


def build_bench_candidate_results(source: CandidateStore | PopulationView) -> list[dict[str, Any]]:
    if isinstance(source, PopulationView):
        candidates = source.list_candidates()
    else:
        candidates = source.list_candidates()

    candidate_results = []
    for candidate in candidates:
        candidate_results.append(
            {
                "candidate_id": candidate["candidate_id"],
                "candidate_index": candidate["candidate_index"],
                "candidate_kind": candidate.get("candidate_kind"),
                "lifecycle_stage": candidate.get("lifecycle_stage"),
                "generation_round": candidate["generation_round"],
                "parent_candidate_id": candidate["parent_candidate_id"],
                "tile_graph": deepcopy(candidate.get("tile_graph")),
                "tile_community": deepcopy(candidate.get("tile_community")),
                "fusion_plan": deepcopy(candidate.get("fusion_plan")),
                "generated_implementation": deepcopy(candidate.get("generated_implementation")),
                "measurement": deepcopy(candidate.get("measurement")),
                "lesson": deepcopy(candidate.get("lesson")),
                "evaluation": deepcopy(candidate.get("evaluation")),
                "evaluation_summary": deepcopy(candidate.get("evaluation_summary")),
                "checkpoint": deepcopy(candidate.get("checkpoint")),
                "island_id": candidate.get("island_id"),
            }
        )
    return candidate_results


def build_lineage_manifest(source: CandidateStore | PopulationView) -> dict[str, Any]:
    if isinstance(source, PopulationView):
        candidates = source.list_candidates()
    else:
        candidates = source.list_candidates()

    lineage = {}
    child_ids_by_parent: dict[str, list[str]] = {}
    for candidate in candidates:
        parent_candidate_id = candidate.get("parent_candidate_id")
        if parent_candidate_id is not None:
            child_ids_by_parent.setdefault(parent_candidate_id, []).append(candidate["candidate_id"])

    for candidate in candidates:
        lineage[candidate["candidate_id"]] = {
            "parent_candidate_id": candidate.get("parent_candidate_id"),
            "child_candidate_ids": child_ids_by_parent.get(candidate["candidate_id"], []),
            "candidate_kind": candidate.get("candidate_kind"),
            "lifecycle_stage": candidate.get("lifecycle_stage"),
            "generation_round": candidate.get("generation_round"),
            "island_id": candidate.get("island_id"),
        }
    return {"lineage": lineage}
