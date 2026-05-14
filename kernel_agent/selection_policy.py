from __future__ import annotations

from typing import Any

from kernel_agent.population_view import PopulationView


def _numeric_or_default(value: Any, default: float) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _selection_rank_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    evaluation = candidate.get("evaluation_summary") or {}
    status = candidate.get("status")
    compiled = evaluation.get("compiled") is True
    correctness_passed = evaluation.get("correctness_passed") is True
    speedup = evaluation.get("speedup")
    latency = evaluation.get("latency")
    has_speedup = isinstance(speedup, (int, float))
    is_success = status == "success"

    if correctness_passed and has_speedup:
        tier = 0
    elif is_success and correctness_passed:
        tier = 1
    elif correctness_passed:
        tier = 2
    elif compiled:
        tier = 3
    elif status == "generated":
        tier = 4
    else:
        tier = 5

    speedup_key = -float(speedup) if has_speedup else float("inf")
    latency_key = _numeric_or_default(latency, float("inf"))
    generation_round = candidate.get("generation_round")
    if not isinstance(generation_round, int):
        generation_round = 0
    candidate_index = candidate.get("candidate_index")
    if not isinstance(candidate_index, int):
        candidate_index = 0

    return (tier, speedup_key, latency_key, generation_round, candidate_index)


def rank_population_candidates(population: PopulationView) -> list[dict[str, Any]]:
    return sorted(population.list_candidates(), key=_selection_rank_key)


def select_best_candidate(population: PopulationView) -> dict[str, Any] | None:
    ranked = rank_population_candidates(population)
    if not ranked:
        return None
    return ranked[0]


def select_best_correct_candidate(population: PopulationView) -> dict[str, Any] | None:
    ranked = rank_population_candidates(population)
    for candidate in ranked:
        evaluation = candidate.get("evaluation_summary") or {}
        if evaluation.get("correctness_passed") is True:
            return candidate
    return None


def select_seed_candidates(population: PopulationView, *, limit: int = 3) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    return rank_population_candidates(population)[:limit]
