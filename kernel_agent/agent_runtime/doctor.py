from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from kernel_agent.agent_runtime.env_config import get_agent_env, runtime_env_file_candidates
from kernel_agent.agent_runtime.errors import AgentRuntimeConfigError, AgentRuntimeError
from kernel_agent.agent_runtime.openai_compatible import OpenAICompatibleRuntime, UrlOpen


def _key_summary(api_key: str | None) -> dict[str, Any]:
    key = str(api_key or "")
    return {
        "present": bool(key),
        "length": len(key),
        "prefix": key[:8] if key else "",
        "suffix": key[-6:] if key else "",
    }


def _env_file_report() -> list[dict[str, Any]]:
    reports = []
    for path in runtime_env_file_candidates():
        expanded = Path(path).expanduser()
        entry = {
            "path": str(expanded),
            "exists": expanded.exists(),
            "has_utf8_bom": False,
            "has_crlf": False,
        }
        if expanded.exists():
            data = expanded.read_bytes()
            entry["has_utf8_bom"] = data.startswith(b"\xef\xbb\xbf")
            entry["has_crlf"] = b"\r\n" in data
            try:
                entry["mode"] = oct(expanded.stat().st_mode & 0o777)
            except OSError:
                entry["mode"] = None
        reports.append(entry)
    return reports


def _status_from_error(exc: AgentRuntimeError) -> str:
    if exc.category == "configuration":
        return "configuration_failed"
    if exc.status_code in {401, 403}:
        return "auth_failed"
    if exc.retryable:
        return "provider_retryable_failed"
    return "provider_failed"


def diagnose_runtime(
    *,
    urlopen: UrlOpen | None = None,
    timeout_sec: int = 30,
    prompt: str = "Return JSON {\"ok\": true}.",
) -> dict[str, Any]:
    """Check direct LLM runtime config and one minimal structured call.

    This is a preflight diagnostic, not an optimization step. It intentionally
    returns redacted config metadata so experiment artifacts can include it.
    """

    base_url = get_agent_env("KERNEL_AGENT_LLM_BASE_URL")
    model = get_agent_env("KERNEL_AGENT_LLM_MODEL")
    api_key = get_agent_env("KERNEL_AGENT_LLM_API_KEY")
    endpoint = get_agent_env("KERNEL_AGENT_LLM_ENDPOINT", "responses")
    config = {
        "base_url": base_url,
        "model": model,
        "endpoint": endpoint,
        "api_key": _key_summary(api_key),
        "env_files": _env_file_report(),
    }
    missing = [
        name
        for name, value in (
            ("KERNEL_AGENT_LLM_BASE_URL", base_url),
            ("KERNEL_AGENT_LLM_MODEL", model),
            ("KERNEL_AGENT_LLM_API_KEY", api_key),
        )
        if not value
    ]
    if missing:
        return {
            "schema_version": "agent_runtime_doctor_v1",
            "ok": False,
            "status": "configuration_failed",
            "missing": missing,
            "config": config,
        }

    try:
        runtime = OpenAICompatibleRuntime(
            base_url=str(base_url),
            model=str(model),
            api_key=str(api_key),
            endpoint=str(endpoint or "responses"),
            urlopen=urlopen,
            max_attempts=1,
        )
        payload = runtime.run_json(
            prompt,
            {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
            role="runtime_doctor",
            timeout_sec=timeout_sec,
        )
        return {
            "schema_version": "agent_runtime_doctor_v1",
            "ok": True,
            "status": "ok",
            "config": config,
            "payload": payload,
            "runtime": runtime.last_call_metadata,
        }
    except AgentRuntimeConfigError as exc:
        return {
            "schema_version": "agent_runtime_doctor_v1",
            "ok": False,
            "status": "configuration_failed",
            "error": str(exc),
            "config": config,
            "runtime": getattr(exc, "metadata", {}),
        }
    except AgentRuntimeError as exc:
        metadata = dict(getattr(exc, "metadata", {}) or {})
        return {
            "schema_version": "agent_runtime_doctor_v1",
            "ok": False,
            "status": _status_from_error(exc),
            "error_category": exc.category,
            "http_status_code": exc.status_code,
            "retryable": exc.retryable,
            "error": str(exc),
            "config": config,
            "runtime": metadata,
        }
