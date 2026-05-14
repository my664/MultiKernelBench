from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

from kernel_agent.candidate_store import CandidateStore


class PopulationView:
    def __init__(
        self,
        store: CandidateStore,
        *,
        candidate_ids: list[str] | None = None,
        island_id: str | None = None,
        label: str | None = None,
    ) -> None:
        self.store = store
        self.island_id = island_id
        self.label = label or island_id or "global"
        if candidate_ids is None:
            candidate_ids = [candidate["candidate_id"] for candidate in store.list_candidates(island_id=island_id)]
        self._candidate_ids = list(candidate_ids)

    @classmethod
    def from_store(cls, store: CandidateStore, *, island_id: str | None = None, label: str | None = None) -> "PopulationView":
        return cls(store, island_id=island_id, label=label)

    @property
    def candidate_ids(self) -> list[str]:
        return list(self._candidate_ids)

    def list_candidates(self) -> list[dict[str, Any]]:
        return [deepcopy(self.store.get_candidate(candidate_id)) for candidate_id in self._candidate_ids]

    def size(self) -> int:
        return len(self._candidate_ids)

    def latest_generation_round(self) -> int | None:
        rounds = []
        for candidate in self.list_candidates():
            round_id = candidate.get("generation_round")
            if isinstance(round_id, int):
                rounds.append(round_id)
        if not rounds:
            return None
        return max(rounds)

    def lineage_root_ids(self) -> list[str]:
        candidate_id_set = set(self._candidate_ids)
        roots = []
        for candidate in self.list_candidates():
            parent_candidate_id = candidate.get("parent_candidate_id")
            if parent_candidate_id is None or parent_candidate_id not in candidate_id_set:
                roots.append(candidate["candidate_id"])
        return roots

    def _count_by_key(self, key: str) -> dict[str, int]:
        counts = Counter()
        for candidate in self.list_candidates():
            value = candidate.get(key)
            counts[str(value or "unknown")] += 1
        return dict(counts)

    def to_summary(
        self,
        *,
        seed_candidate_ids: list[str] | None = None,
        best_candidate_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "label": self.label,
            "island_id": self.island_id,
            "candidate_count": self.size(),
            "candidate_ids": self.candidate_ids,
            "latest_generation_round": self.latest_generation_round(),
            "lineage_roots": self.lineage_root_ids(),
            "seed_candidate_ids": list(seed_candidate_ids or []),
            "best_candidate_id": best_candidate_id,
            "candidate_kinds": self._count_by_key("candidate_kind"),
            "lifecycle_stage_counts": self._count_by_key("lifecycle_stage"),
        }
