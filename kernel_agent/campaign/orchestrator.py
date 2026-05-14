from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from kernel_agent.campaign.archive import archive_campaign_item
from kernel_agent.campaign.policies import decide_expand, decide_rebenchmark, decide_stop
from kernel_agent.campaign.queue import load_queue, next_pending_item, save_queue, update_item_status, utc_now
from kernel_agent.campaign.report import build_campaign_report
from kernel_agent.task_optimizer import optimize_task_session


def _read_json(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {}
    payload = json.loads(target.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def _campaign_paths(campaign_dir: str | Path) -> dict[str, Path]:
    root = Path(campaign_dir)
    return {
        "root": root,
        "manifest": root / "campaign_manifest.json",
        "queue": root / "campaign_queue.json",
        "state": root / "campaign_state.json",
        "report": root / "campaign_report.json",
    }


def _item_run_state_path(campaign_dir: str | Path, item: dict[str, Any]) -> Path:
    if item.get("run_state_path"):
        return Path(str(item["run_state_path"]))
    return Path(campaign_dir) / "runs" / str(item.get("item_id") or "item") / "run_state.json"


def _load_run_states(queue: dict[str, Any]) -> dict[str, dict[str, Any]]:
    run_states: dict[str, dict[str, Any]] = {}
    for item in queue.get("items") or []:
        if not isinstance(item, dict):
            continue
        run_state_path = item.get("run_state_path")
        if not run_state_path:
            continue
        run_states[str(item.get("item_id"))] = _read_json(run_state_path)
    return run_states


def _terminal_status_from_summary(summary: dict[str, Any], stop_decision: dict[str, Any]) -> str:
    if summary.get("session_status") in {"external_service_blocked", "no_correct_candidate"}:
        return "failed"
    if stop_decision.get("status") in {"failed", "blocked"}:
        return "failed"
    return "completed"


def _append_state_event(state: dict[str, Any], event: dict[str, Any]) -> None:
    state.setdefault("events", []).append({"at": utc_now(), **event})
    state["updated_at"] = utc_now()


def run_campaign(
    *,
    campaign_dir: str | Path,
    max_items: int | None = None,
    optimize_task_fn: Callable[..., dict[str, Any]] = optimize_task_session,
) -> dict[str, Any]:
    paths = _campaign_paths(campaign_dir)
    queue = load_queue(paths["queue"])
    state = _read_json(paths["state"])
    if not state:
        state = {
            "schema_version": "campaign_state_v1",
            "campaign_id": queue.get("campaign_id"),
            "status": "created",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "events": [],
        }
    state["status"] = "running"
    state.setdefault("started_at", utc_now())
    _write_json(paths["state"], state)

    processed = 0
    max_items = max_items if max_items is not None else len(queue.get("items") or [])
    while processed < max(0, int(max_items)):
        queue = load_queue(paths["queue"])
        item = next_pending_item(queue)
        if item is None:
            break
        run_state_path = _item_run_state_path(paths["root"], item)
        update_item_status(
            paths["queue"],
            str(item["item_id"]),
            "running",
            run_state_path=str(run_state_path),
            reason="campaign_dispatch",
        )
        _append_state_event(
            state,
            {
                "event": "item_started",
                "item_id": item.get("item_id"),
                "task_name": item.get("task_name"),
                "run_state_path": str(run_state_path),
            },
        )
        _write_json(paths["state"], state)

        try:
            summary = optimize_task_fn(
                task_name=item["task_name"],
                model=item.get("model") or "llm",
                language=item.get("language") or "cuda",
                objective=item.get("objective") or "optimize_latency",
                tier=item.get("tier") or "smoke",
                max_iterations=int(item.get("max_iterations") or 5),
                rounds_per_iteration=int(item.get("rounds_per_iteration") or 3),
                artifacts_root=paths["root"] / "task_optimizer",
                run_state_path=run_state_path,
            )
            summary = summary if isinstance(summary, dict) else {"session_status": "unknown", "raw_result": summary}
            run_state = _read_json(summary.get("run_state_path") or run_state_path)
            rebenchmark_decision = decide_rebenchmark(run_state, item)
            stop_decision = decide_stop(run_state, item, summary)
            expand_decision = decide_expand(run_state, item)
            summary = {
                **summary,
                "campaign_rebenchmark_decision": rebenchmark_decision,
                "campaign_stop_decision": stop_decision,
                "campaign_expand_decision": expand_decision,
            }
            terminal_status = _terminal_status_from_summary(summary, stop_decision)
            updated_item = update_item_status(
                paths["queue"],
                str(item["item_id"]),
                terminal_status,
                summary=summary,
                run_state_path=str(summary.get("run_state_path") or run_state_path),
                reason="campaign_item_finished",
            )
            archive_result = archive_campaign_item(
                paths["root"],
                updated_item,
                summary=summary,
                run_state=run_state,
                status=terminal_status,
            )
            _append_state_event(
                state,
                {
                    "event": "item_finished",
                    "item_id": item.get("item_id"),
                    "status": terminal_status,
                    "session_status": summary.get("session_status"),
                    "archive": archive_result,
                },
            )
        except Exception as exc:
            summary = {
                "schema_version": "campaign_item_failure_v1",
                "session_status": "campaign_exception",
                "error": str(exc),
                "run_state_path": str(run_state_path),
            }
            updated_item = update_item_status(
                paths["queue"],
                str(item["item_id"]),
                "failed",
                summary=summary,
                run_state_path=str(run_state_path),
                reason="campaign_exception",
            )
            archive_campaign_item(paths["root"], updated_item, summary=summary, run_state=_read_json(run_state_path), status="failed")
            _append_state_event(
                state,
                {
                    "event": "item_failed",
                    "item_id": item.get("item_id"),
                    "error": str(exc),
                },
            )
        processed += 1
        _write_json(paths["state"], state)

    queue = load_queue(paths["queue"])
    items = [item for item in queue.get("items") or [] if isinstance(item, dict)]
    state["completed_items"] = sum(1 for item in items if item.get("status") == "completed")
    state["failed_items"] = sum(1 for item in items if item.get("status") == "failed")
    state["pending_items"] = sum(1 for item in items if item.get("status") == "pending")
    state["status"] = "completed" if state["pending_items"] == 0 and not any(item.get("status") == "running" for item in items) else "paused"
    state["finished_at"] = utc_now() if state["status"] == "completed" else None
    _write_json(paths["state"], state)
    report = build_campaign_report(state, queue, _load_run_states(queue))
    report_path = _write_json(paths["report"], report)
    save_queue(paths["queue"], queue)
    return {
        "schema_version": "campaign_run_result_v1",
        "campaign_dir": str(paths["root"]),
        "status": state["status"],
        "processed_items": processed,
        "state_path": str(paths["state"]),
        "queue_path": str(paths["queue"]),
        "report_path": str(report_path),
        "totals": deepcopy(report.get("totals") or {}),
    }
