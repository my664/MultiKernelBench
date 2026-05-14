from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CAMPAIGN_MANIFEST_SCHEMA_VERSION = "campaign_manifest_v1"
CAMPAIGN_QUEUE_SCHEMA_VERSION = "campaign_queue_v1"
CAMPAIGN_STATE_SCHEMA_VERSION = "campaign_state_v1"
QUEUE_ITEM_SCHEMA_VERSION = "campaign_queue_item_v1"

TERMINAL_STATUSES = {"completed", "failed", "archived"}
VALID_STATUSES = {"pending", "running", "completed", "failed", "paused", "archived"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def campaign_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _read_json(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {}
    payload = json.loads(target.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_json_dump(payload), encoding="utf-8")
    return target


def _slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value).strip())
    return text.strip("-") or "item"


def _task_spec(raw: str | dict[str, Any], *, defaults: dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, str):
        payload: dict[str, Any] = {"task_name": raw}
    elif isinstance(raw, dict):
        payload = deepcopy(raw)
    else:
        raise TypeError("campaign task must be a task name or dict")
    task_name = str(payload.get("task_name") or payload.get("task") or "").strip()
    if not task_name:
        raise ValueError("campaign task is missing task_name")
    return {
        "task_name": task_name,
        "model": str(payload.get("model") or defaults.get("model") or "llm"),
        "language": str(payload.get("language") or defaults.get("language") or "cuda"),
        "objective": str(payload.get("objective") or defaults.get("objective") or "optimize_latency"),
        "tier": str(payload.get("tier") or defaults.get("tier") or "smoke"),
        "priority": int(payload.get("priority") or 0),
        "max_iterations": int(payload.get("max_iterations") or defaults.get("max_iterations") or 5),
        "rounds_per_iteration": int(payload.get("rounds_per_iteration") or defaults.get("rounds_per_iteration") or 3),
        "stable_claim_required": bool(payload.get("stable_claim_required", defaults.get("stable_claim_required", True))),
        "metadata": deepcopy(payload.get("metadata") or {}),
    }


def new_queue_item(raw: str | dict[str, Any], *, defaults: dict[str, Any], index: int) -> dict[str, Any]:
    spec = _task_spec(raw, defaults=defaults)
    base_id = _slug(f"{index:03d}-{spec['task_name']}-{spec['language']}-{spec['objective']}")
    now = utc_now()
    return {
        "schema_version": QUEUE_ITEM_SCHEMA_VERSION,
        "item_id": base_id,
        "status": "pending",
        "created_at": now,
        "updated_at": now,
        "attempt_count": 0,
        "history": [],
        **spec,
    }


def create_campaign(
    campaign_dir: str | Path,
    *,
    tasks: list[str | dict[str, Any]],
    model: str = "llm",
    language: str = "cuda",
    objective: str = "optimize_latency",
    tier: str = "smoke",
    max_iterations: int = 5,
    rounds_per_iteration: int = 3,
    name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target_dir = Path(campaign_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now()
    campaign_id = _slug(name or f"campaign-{campaign_stamp()}")
    defaults = {
        "model": model,
        "language": language,
        "objective": objective,
        "tier": tier,
        "max_iterations": max_iterations,
        "rounds_per_iteration": rounds_per_iteration,
        "stable_claim_required": True,
    }
    items = [new_queue_item(task, defaults=defaults, index=index) for index, task in enumerate(tasks)]
    manifest = {
        "schema_version": CAMPAIGN_MANIFEST_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "name": name or campaign_id,
        "created_at": now,
        "updated_at": now,
        "defaults": defaults,
        "metadata": deepcopy(metadata or {}),
    }
    queue = {
        "schema_version": CAMPAIGN_QUEUE_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "created_at": now,
        "updated_at": now,
        "items": items,
    }
    state = {
        "schema_version": CAMPAIGN_STATE_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "status": "created",
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "finished_at": None,
        "completed_items": 0,
        "failed_items": 0,
        "events": [],
    }
    manifest_path = _write_json(target_dir / "campaign_manifest.json", manifest)
    queue_path = _write_json(target_dir / "campaign_queue.json", queue)
    state_path = _write_json(target_dir / "campaign_state.json", state)
    return {
        "schema_version": "campaign_create_result_v1",
        "campaign_id": campaign_id,
        "campaign_dir": str(target_dir),
        "manifest_path": str(manifest_path),
        "queue_path": str(queue_path),
        "state_path": str(state_path),
        "item_count": len(items),
    }


def load_queue(path: str | Path) -> dict[str, Any]:
    queue = _read_json(path)
    queue.setdefault("schema_version", CAMPAIGN_QUEUE_SCHEMA_VERSION)
    queue.setdefault("items", [])
    return queue


def save_queue(path: str | Path, queue: dict[str, Any]) -> Path:
    payload = deepcopy(queue)
    payload["updated_at"] = utc_now()
    return _write_json(path, payload)


def next_pending_item(queue: dict[str, Any]) -> dict[str, Any] | None:
    candidates = [
        (index, item)
        for index, item in enumerate(queue.get("items") or [])
        if isinstance(item, dict) and item.get("status") == "pending"
    ]
    if not candidates:
        return None
    _, item = sorted(candidates, key=lambda pair: (-int(pair[1].get("priority") or 0), pair[0]))[0]
    return deepcopy(item)


def update_item_status(
    queue_path: str | Path,
    item_id: str,
    status: str,
    *,
    summary: dict[str, Any] | None = None,
    run_state_path: str | None = None,
    reason: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid campaign queue status: {status}")
    queue = load_queue(queue_path)
    now = utc_now()
    for item in queue.get("items") or []:
        if not isinstance(item, dict) or item.get("item_id") != item_id:
            continue
        old_status = str(item.get("status") or "pending")
        increments_attempt = status == "running" and old_status != "running"
        if status in TERMINAL_STATUSES and old_status not in {"running", *TERMINAL_STATUSES}:
            increments_attempt = True
        item["status"] = status
        item["updated_at"] = now
        if increments_attempt:
            item["attempt_count"] = int(item.get("attempt_count") or 0) + 1
        if run_state_path:
            item["run_state_path"] = run_state_path
        if summary is not None:
            item["summary"] = deepcopy(summary)
        event = {
            "at": now,
            "from": old_status,
            "to": status,
        }
        if reason:
            event["reason"] = reason
        if extra:
            event["extra"] = deepcopy(extra)
        item.setdefault("history", []).append(event)
        save_queue(queue_path, queue)
        return deepcopy(item)
    raise KeyError(f"campaign queue item not found: {item_id}")
