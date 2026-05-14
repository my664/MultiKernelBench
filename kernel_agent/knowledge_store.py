from __future__ import annotations

import json
from pathlib import Path

from kernel_agent.schemas import ToolResult

SCHEMA_VERSION = "knowledge_store_v1"
ALLOWED_SOURCE_TYPES = {"public_doc", "public_pattern", "curated_note"}
DEFAULT_KNOWLEDGE_STORE_PATH = Path(__file__).resolve().with_name("public_knowledge_store.json")


def _normalize_optional_str(value):
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _normalize_tags(tags):
    if tags is None:
        return []
    if not isinstance(tags, (list, tuple, set)):
        raise ValueError("tags must be a list-like collection")
    normalized = []
    for tag in tags:
        normalized_tag = _normalize_optional_str(tag)
        if normalized_tag:
            normalized.append(normalized_tag)
    return normalized


def _tool_result(ok, stage, payload=None, error=None):
    return ToolResult(ok=ok, stage=stage, payload=payload or {}, error=error)


class KnowledgeStore:
    def __init__(self, path):
        self.path = Path(path)
        self.data = self._load()

    def _load(self):
        if not self.path.exists():
            return {"schema_version": SCHEMA_VERSION, "entries": []}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("knowledge store payload must be a dict")
        payload.setdefault("schema_version", SCHEMA_VERSION)
        payload.setdefault("entries", [])
        return payload

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    def add_entry(
        self,
        *,
        title,
        task_family,
        language,
        error_type=None,
        tags=None,
        summary,
        content,
        source_type,
        source_label,
        source_uri=None,
    ):
        source_type = _normalize_optional_str(source_type)
        if source_type not in ALLOWED_SOURCE_TYPES:
            raise ValueError(f"Unsupported source_type '{source_type}'")

        entry = {
            "entry_id": f"kb-{len(self.data['entries']):04d}",
            "title": _normalize_optional_str(title),
            "task_family": _normalize_optional_str(task_family) or "general",
            "language": _normalize_optional_str(language) or "any",
            "error_type": _normalize_optional_str(error_type),
            "tags": _normalize_tags(tags),
            "summary": _normalize_optional_str(summary),
            "content": _normalize_optional_str(content),
            "source_type": source_type,
            "source_label": _normalize_optional_str(source_label),
            "source_uri": _normalize_optional_str(source_uri),
        }
        self.data["entries"].append(entry)
        return dict(entry)

    def query(self, *, task_family, language, error_type=None, tags=None, limit=5):
        requested_task_family = _normalize_optional_str(task_family) or "unknown"
        requested_language = _normalize_optional_str(language) or "any"
        requested_error_type = _normalize_optional_str(error_type)
        requested_tags = set(_normalize_tags(tags))

        matched = []
        for entry in self.data.get("entries", []):
            entry_task_family = entry.get("task_family") or "general"
            entry_language = entry.get("language") or "any"
            entry_error_type = entry.get("error_type")
            entry_tags = set(entry.get("tags") or [])

            if entry_task_family not in {requested_task_family, "general"}:
                continue
            if entry_language not in {requested_language, "any"}:
                continue
            if requested_error_type is not None and entry_error_type not in {requested_error_type, None}:
                continue
            if requested_tags and not requested_tags.issubset(entry_tags):
                continue

            score = 0
            if entry_task_family == requested_task_family:
                score += 4
            if entry_language == requested_language:
                score += 3
            if requested_error_type is not None and entry_error_type == requested_error_type:
                score += 2
            score += len(requested_tags.intersection(entry_tags))
            matched.append((score, dict(entry)))

        matched.sort(key=lambda item: (-item[0], item[1].get("entry_id") or ""))
        return [entry for _, entry in matched[: max(int(limit), 0)]]


def query_knowledge(task_family, language="cuda", error_type=None, limit=5, tags=None, store_path=None):
    try:
        store = KnowledgeStore(path=store_path or DEFAULT_KNOWLEDGE_STORE_PATH)
        payload = {
            "task_family": task_family,
            "language": language,
            "error_type": error_type,
            "limit": limit,
            "tags": list(tags) if isinstance(tags, (list, tuple, set)) else None,
            "entries": store.query(
                task_family=task_family,
                language=language,
                error_type=error_type,
                tags=tags,
                limit=limit,
            ),
        }
        return _tool_result(True, "query_knowledge", payload)
    except Exception as exc:
        return _tool_result(False, "query_knowledge", error=str(exc))
