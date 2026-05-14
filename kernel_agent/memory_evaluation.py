from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


MEMORY_EFFECT_REPORT_SCHEMA_VERSION = "memory_effect_report_v1"
MEMORY_ABLATION_PAIR_REPORT_SCHEMA_VERSION = "memory_ablation_pair_report_v1"
MEMORY_ABLATION_SET_REPORT_SCHEMA_VERSION = "memory_ablation_set_report_v1"


def _load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _operator_application(entry: dict[str, Any]) -> dict[str, Any]:
    for key in ("candidate_plan", "agent_decision", "optimization_feedback"):
        source = entry.get(key)
        if isinstance(source, dict) and isinstance(source.get("operator_application"), dict):
            return source["operator_application"]
    return {}


def _operator_signature(application: dict[str, Any]) -> tuple[str | None, str]:
    operator_id = application.get("operator_id")
    params = application.get("operator_params") if isinstance(application.get("operator_params"), dict) else {}
    return (
        str(operator_id) if operator_id else None,
        json.dumps(params, ensure_ascii=False, sort_keys=True),
    )


def _optimization_lessons(entry: dict[str, Any]) -> list[dict[str, Any]]:
    packet = entry.get("planner_evidence_packet") if isinstance(entry.get("planner_evidence_packet"), dict) else {}
    experience = packet.get("experience") if isinstance(packet.get("experience"), dict) else {}
    retrieved = experience.get("retrieved") if isinstance(experience.get("retrieved"), dict) else {}
    lessons = retrieved.get("optimization_lessons")
    return [deepcopy(lesson) for lesson in lessons if isinstance(lesson, dict)] if isinstance(lessons, list) else []


def _thought_roles(entry: dict[str, Any]) -> list[str]:
    roles = []
    for thought in entry.get("agent_thoughts") or []:
        if isinstance(thought, dict) and thought.get("role"):
            roles.append(str(thought["role"]))
    packet = entry.get("planner_evidence_packet") if isinstance(entry.get("planner_evidence_packet"), dict) else {}
    agent_trace = packet.get("agent_trace") if isinstance(packet.get("agent_trace"), dict) else {}
    for thought in agent_trace.get("thoughts") or []:
        if isinstance(thought, dict) and thought.get("role"):
            roles.append(str(thought["role"]))
    return sorted(set(roles))


def _reflection(entry: dict[str, Any]) -> dict[str, Any]:
    reflection = entry.get("optimization_reflection")
    return reflection if isinstance(reflection, dict) else {}


def analyze_memory_effect(run_state_path: str | Path) -> dict[str, Any]:
    payload = _load_json(run_state_path)
    history = payload.get("history") if isinstance(payload.get("history"), list) else []
    entries = []
    last_failed_signature = None
    repeated_failed_count = 0
    planner_packets_with_lessons = 0
    entries_with_agent_thoughts = 0

    for index, entry in enumerate(history):
        if not isinstance(entry, dict):
            continue
        application = _operator_application(entry)
        operator_id, params_json = _operator_signature(application)
        lessons = _optimization_lessons(entry)
        thought_roles = _thought_roles(entry)
        reflection = _reflection(entry)
        repeated_previous_failed_operator = bool(last_failed_signature and (operator_id, params_json) == last_failed_signature)
        if repeated_previous_failed_operator:
            repeated_failed_count += 1
        if lessons:
            planner_packets_with_lessons += 1
        if thought_roles:
            entries_with_agent_thoughts += 1

        entry_report = {
            "index": index,
            "round": entry.get("round"),
            "candidate_id": entry.get("candidate_id"),
            "status": entry.get("status"),
            "operator_id": operator_id,
            "operator_params": deepcopy(application.get("operator_params") or {}),
            "planner_optimization_lesson_count": len(lessons),
            "thought_roles": thought_roles,
            "repeated_previous_failed_operator": repeated_previous_failed_operator,
            "reflection_accepted": reflection.get("accepted"),
            "reflection_improved": reflection.get("improved"),
            "reflection_rejection_reason": reflection.get("rejection_reason"),
            "reflection_avoid_repeating": list(reflection.get("avoid_repeating") or [])
            if isinstance(reflection.get("avoid_repeating"), list)
            else [],
        }
        entries.append(entry_report)

        if reflection and reflection.get("accepted") is False:
            reflection_operator_id = reflection.get("operator_id") or operator_id
            reflection_params = reflection.get("operator_params") if isinstance(reflection.get("operator_params"), dict) else application.get("operator_params")
            last_failed_signature = (
                str(reflection_operator_id) if reflection_operator_id else None,
                json.dumps(reflection_params or {}, ensure_ascii=False, sort_keys=True),
            )

    return {
        "schema_version": MEMORY_EFFECT_REPORT_SCHEMA_VERSION,
        "run_state_path": str(run_state_path),
        "task_name": payload.get("task_name"),
        "language": payload.get("language"),
        "history_count": len(history),
        "entry_count": len(entries),
        "planner_packets_with_lessons": planner_packets_with_lessons,
        "entries_with_agent_thoughts": entries_with_agent_thoughts,
        "repeated_failed_operator_count": repeated_failed_count,
        "entries": entries,
    }


def _summary_path_for_run_state(run_state_path: str | Path) -> Path:
    return Path(run_state_path).parent / "task_optimize_summary.json"


def _load_summary(run_state_path: str | Path) -> dict[str, Any]:
    path = _summary_path_for_run_state(run_state_path)
    if not path.exists():
        return {}
    return _load_json(path)


def _last_entry(report: dict[str, Any]) -> dict[str, Any]:
    entries = report.get("entries") if isinstance(report.get("entries"), list) else []
    return entries[-1] if entries and isinstance(entries[-1], dict) else {}


def _first_event(summary: dict[str, Any]) -> dict[str, Any]:
    events = summary.get("events") if isinstance(summary.get("events"), list) else []
    return events[0] if events and isinstance(events[0], dict) else {}


def _first_benchmark_summary(summary: dict[str, Any]) -> dict[str, Any]:
    benchmarks = summary.get("benchmarks") if isinstance(summary.get("benchmarks"), list) else []
    first = benchmarks[0] if benchmarks and isinstance(benchmarks[0], dict) else {}
    payload = first.get("summary")
    return payload if isinstance(payload, dict) else {}


def _variant_summary(run_state_path: str | Path) -> dict[str, Any]:
    memory_report = analyze_memory_effect(run_state_path)
    summary = _load_summary(run_state_path)
    event = _first_event(summary)
    benchmark = _first_benchmark_summary(summary)
    last = _last_entry(memory_report)
    return {
        "run_state_path": str(run_state_path),
        "memory_guidance": summary.get("memory_guidance"),
        "last_candidate_id": last.get("candidate_id"),
        "last_operator_id": last.get("operator_id"),
        "last_operator_params": deepcopy(last.get("operator_params") or {}),
        "last_planner_optimization_lesson_count": last.get("planner_optimization_lesson_count"),
        "repeated_failed_operator_count": memory_report.get("repeated_failed_operator_count"),
        "planner_packets_with_lessons": memory_report.get("planner_packets_with_lessons"),
        "relative_improvement_status": summary.get("relative_improvement_status"),
        "paired_relative_speedup_mean": event.get("paired_relative_speedup_mean"),
        "paired_stable_relative_improved": event.get("paired_stable_relative_improved"),
        "latency_mean": benchmark.get("latency_mean"),
    }


def analyze_memory_ablation_pair(
    *,
    off_run_state_path: str | Path,
    on_run_state_path: str | Path,
) -> dict[str, Any]:
    off = _variant_summary(off_run_state_path)
    on = _variant_summary(on_run_state_path)
    off_signature = (
        off.get("last_operator_id"),
        json.dumps(off.get("last_operator_params") or {}, ensure_ascii=False, sort_keys=True),
    )
    on_signature = (
        on.get("last_operator_id"),
        json.dumps(on.get("last_operator_params") or {}, ensure_ascii=False, sort_keys=True),
    )
    return {
        "schema_version": MEMORY_ABLATION_PAIR_REPORT_SCHEMA_VERSION,
        "task_name": _load_json(on_run_state_path).get("task_name") or _load_json(off_run_state_path).get("task_name"),
        "language": _load_json(on_run_state_path).get("language") or _load_json(off_run_state_path).get("language"),
        "off": off,
        "on": on,
        "memory_changed_operator": off_signature != on_signature,
        "repeated_failed_delta": (off.get("repeated_failed_operator_count") or 0)
        - (on.get("repeated_failed_operator_count") or 0),
        "paired_relative_speedup_delta": (
            on.get("paired_relative_speedup_mean") - off.get("paired_relative_speedup_mean")
            if isinstance(on.get("paired_relative_speedup_mean"), (int, float))
            and isinstance(off.get("paired_relative_speedup_mean"), (int, float))
            else None
        ),
    }


def _numeric_values(pairs: list[dict[str, Any]], key: str) -> list[float]:
    return [float(pair[key]) for pair in pairs if isinstance(pair.get(key), (int, float))]


def analyze_memory_ablation_set(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    repeated_failed_deltas = _numeric_values(pairs, "repeated_failed_delta")
    speedup_deltas = _numeric_values(pairs, "paired_relative_speedup_delta")
    return {
        "schema_version": MEMORY_ABLATION_SET_REPORT_SCHEMA_VERSION,
        "pair_count": len(pairs),
        "task_names": sorted({str(pair.get("task_name")) for pair in pairs if pair.get("task_name")}),
        "languages": sorted({str(pair.get("language")) for pair in pairs if pair.get("language")}),
        "memory_changed_operator_count": sum(1 for pair in pairs if pair.get("memory_changed_operator") is True),
        "repeated_failed_delta_sum": sum(repeated_failed_deltas),
        "repeated_failed_delta_mean": sum(repeated_failed_deltas) / len(repeated_failed_deltas)
        if repeated_failed_deltas
        else None,
        "paired_relative_speedup_delta_mean": sum(speedup_deltas) / len(speedup_deltas) if speedup_deltas else None,
        "pairs": pairs,
    }


def analyze_memory_ablation_set_from_paths(pair_paths: list[tuple[str | Path, str | Path]]) -> dict[str, Any]:
    return analyze_memory_ablation_set(
        [
            analyze_memory_ablation_pair(
                off_run_state_path=off_run_state_path,
                on_run_state_path=on_run_state_path,
            )
            for off_run_state_path, on_run_state_path in pair_paths
        ]
    )
