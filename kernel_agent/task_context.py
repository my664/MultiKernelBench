from __future__ import annotations

from typing import Any

from dataset import dataset

from kernel_agent import tools
from kernel_agent.primitive_catalog import FUSION_GOAL, build_context_resources, get_fusion_task_profile


_LANGUAGE_REQUIRED_LIBS = {
    "triton": ["triton"],
    "torch": ["torch"],
    "cuda": [],
}


def _task_family_for_task(task_name: str) -> str:
    category = dataset.get(task_name, {}).get("category")
    if category:
        return category
    if not task_name:
        return "unknown"
    return str(task_name).split("_", 1)[0] or "unknown"


def _tool_payload(result) -> dict[str, Any]:
    if result.ok:
        return dict(result.payload)
    return {"error": result.error}


def _error_entries(error_type: str | None, *results) -> list[dict[str, str]]:
    errors = []
    if error_type:
        errors.append({"error_type": error_type})
    for result in results:
        if not result.ok and result.error:
            errors.append({"stage": result.stage, "error": result.error})
    return errors


def _language_preflight(language: str, manifest_payload: dict[str, Any], *, manifest_ok: bool) -> dict[str, Any]:
    normalized_language = str(language or "").strip().lower()
    allowed_libs = manifest_payload.get("allowed_libs") if isinstance(manifest_payload.get("allowed_libs"), list) else []
    allowed = [str(item).strip().lower() for item in allowed_libs if str(item).strip()]
    required = _LANGUAGE_REQUIRED_LIBS.get(normalized_language)
    if required is None:
        required = [normalized_language] if normalized_language else []

    payload = {
        "language": language,
        "allowed_libs": list(allowed_libs),
        "required_libs": list(required),
        "supported": True,
        "status": "supported",
    }
    if not manifest_ok:
        payload["status"] = "manifest_unavailable"
        return payload
    if required and allowed and not any(item in allowed for item in required):
        payload["supported"] = False
        payload["status"] = "unsupported_task_language"
    elif required and not allowed:
        payload["status"] = "manifest_language_unspecified"
    return payload


def _build_context(
    stage: str,
    task_name: str,
    language: str = "cuda",
    tier: str = "smoke",
    error_type: str | None = None,
    experience_limit: int = 5,
    failure_context: dict[str, Any] | None = None,
    candidate_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest_result = tools.read_manifest(task_name, tier=tier)
    task_family = _task_family_for_task(task_name)
    experience_result = tools.query_experience(task_family, error_type=error_type, limit=experience_limit)

    ok = manifest_result.ok and experience_result.ok
    context_resources = build_context_resources(task_name, language=language)
    manifest_payload = _tool_payload(manifest_result)
    language_preflight = _language_preflight(language, manifest_payload, manifest_ok=manifest_result.ok)
    ok = ok and bool(language_preflight.get("supported", True))
    errors = _error_entries(error_type, manifest_result, experience_result)
    if language_preflight.get("status") == "unsupported_task_language":
        errors.append(
            {
                "error_type": "unsupported_task_language",
                "language": language,
                "allowed_libs": list(language_preflight.get("allowed_libs") or []),
                "required_libs": list(language_preflight.get("required_libs") or []),
            }
        )
    contracts = {"manifest": manifest_payload}
    payload = {
        "ok": ok,
        "stage": stage,
        "task_name": task_name,
        "task_family": task_family,
        "language": language,
        "tier": tier,
        "fusion_goal": FUSION_GOAL,
        "fusion_profile": get_fusion_task_profile(task_name, language=language),
        "context_resources": context_resources,
        "resource_manifest": context_resources,
        "contracts": contracts,
        "contract": contracts,
        "manifest": manifest_payload,
        "language_preflight": language_preflight,
        "experience": _tool_payload(experience_result),
        "errors": errors,
    }
    if failure_context is not None:
        payload["failure_context"] = failure_context
    if candidate_summary is not None:
        payload["candidate_summary"] = candidate_summary
    return payload


def build_initial_context(
    task_name: str,
    language: str = "cuda",
    tier: str = "smoke",
    error_type: str | None = None,
    experience_limit: int = 5,
) -> dict[str, Any]:
    return _build_context(
        "initial_context",
        task_name,
        language=language,
        tier=tier,
        error_type=error_type,
        experience_limit=experience_limit,
    )


def build_repair_context(
    task_name: str,
    language: str = "cuda",
    tier: str = "smoke",
    failure_summary: dict[str, Any] | None = None,
    candidate_summary: dict[str, Any] | None = None,
    error_type: str | None = None,
    experience_limit: int = 5,
    candidate_code: str | None = None,
) -> dict[str, Any]:
    payload = _build_context(
        "repair_context",
        task_name,
        language=language,
        tier=tier,
        error_type=error_type,
        experience_limit=experience_limit,
        failure_context=failure_summary,
        candidate_summary=candidate_summary,
    )
    if candidate_code is not None:
        payload["candidate_code"] = candidate_code
    return payload
