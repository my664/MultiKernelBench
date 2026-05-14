from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from kernel_agent.campaign.queue import utc_now


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _distill_experience(run_state: dict[str, Any]) -> list[dict[str, Any]]:
    lessons: list[dict[str, Any]] = []
    for entry in run_state.get("history") or []:
        if not isinstance(entry, dict):
            continue
        for key in ("optimization_reflection", "paired_rebenchmark_reflection"):
            reflection = entry.get(key)
            if not isinstance(reflection, dict):
                continue
            lessons.append(
                {
                    "schema_version": "campaign_distilled_experience_v1",
                    "source": key,
                    "task_name": reflection.get("task_name") or run_state.get("task_name"),
                    "candidate_id": reflection.get("candidate_id") or entry.get("candidate_id"),
                    "operator_id": reflection.get("operator_id"),
                    "accepted": reflection.get("accepted"),
                    "improved": reflection.get("improved"),
                    "lesson": reflection.get("agent_lesson") or reflection.get("lesson"),
                    "avoid_repeating": list(reflection.get("avoid_repeating") or []),
                    "recommended_next_operator": reflection.get("recommended_next_operator"),
                }
            )
        outcome = entry.get("search_hypothesis_outcome")
        if isinstance(outcome, dict) and outcome.get("outcome") in {"supported", "rejected"}:
            lessons.append(
                {
                    "schema_version": "campaign_distilled_experience_v1",
                    "source": "search_hypothesis_outcome",
                    "task_name": run_state.get("task_name"),
                    "candidate_id": entry.get("candidate_id"),
                    "hypothesis_id": outcome.get("hypothesis_id"),
                    "outcome": outcome.get("outcome"),
                    "reason": outcome.get("reason"),
                    "operator_id": outcome.get("operator_id"),
                }
            )
    return [lesson for lesson in lessons if any(value is not None for value in lesson.values())]


def archive_campaign_item(
    campaign_dir: str | Path,
    item: dict[str, Any],
    *,
    summary: dict[str, Any],
    run_state: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    archive_dir = Path(campaign_dir) / "archive" / status
    archive_dir.mkdir(parents=True, exist_ok=True)
    item_id = str(item.get("item_id") or "item")
    archive_path = archive_dir / f"{item_id}.json"
    distilled_experience = _distill_experience(run_state)
    payload = {
        "schema_version": "campaign_archive_item_v1",
        "archived_at": utc_now(),
        "status": status,
        "item": deepcopy(item),
        "summary": deepcopy(summary),
        "run_state_digest": {
            "task_name": run_state.get("task_name"),
            "history_count": len(run_state.get("history") or []),
            "best_correct_candidate_id": summary.get("best_correct_candidate_id")
            or (run_state.get("active_population_summary") or {}).get("best_correct_candidate_id")
            if isinstance(run_state.get("active_population_summary"), dict)
            else summary.get("best_correct_candidate_id"),
            "latest_rebenchmark": deepcopy(run_state.get("latest_rebenchmark"))
            if isinstance(run_state.get("latest_rebenchmark"), dict)
            else None,
        },
        "distilled_experience": distilled_experience,
    }
    archive_path.write_text(_json_dump(payload), encoding="utf-8")
    if distilled_experience:
        experience_path = archive_dir / f"{item_id}_experience.json"
        experience_path.write_text(_json_dump({"items": distilled_experience}), encoding="utf-8")
    return {
        "schema_version": "campaign_archive_result_v1",
        "archive_path": str(archive_path),
        "distilled_experience_count": len(distilled_experience),
    }
