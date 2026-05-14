from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

from kernel_agent.agent_runtime.env_config import get_agent_env
from kernel_agent.agent_runtime.errors import AgentRuntimeError
from kernel_agent.agent_runtime.openai_compatible import OpenAICompatibleRuntime


AGENT_MODEL_NAME = "llm"
_AGENT_MODEL_ALIASES = {"", "llm", "direct_llm", "openai_compatible", "mini_llm"}
_LAST_RUNTIME_METADATA: dict[str, Any] = {}


def is_agent_model(model: str | None) -> bool:
    """Return true when the harness should invoke the project LLM agent runtime."""

    return str(model or "").strip().lower() in _AGENT_MODEL_ALIASES


def set_last_runtime_metadata(metadata: dict[str, Any] | None) -> None:
    global _LAST_RUNTIME_METADATA
    _LAST_RUNTIME_METADATA = dict(metadata or {})


def get_last_runtime_metadata() -> dict[str, Any]:
    return dict(_LAST_RUNTIME_METADATA)


def configured_runtime_timeout_sec(default: int = 600) -> int:
    raw_value = get_agent_env("KERNEL_AGENT_RUNTIME_TIMEOUT_SEC")
    if raw_value in (None, ""):
        return default
    with contextlib.suppress(TypeError, ValueError):
        timeout = int(raw_value)
        if timeout > 0:
            return timeout
    return default


def infer_runtime_role(prompt: str) -> str | None:
    lowered = prompt[:2000].lower()
    for role in (
        "generator_thought_agent",
        "critic_thought_agent",
        "generator_plan_agent",
        "optimization_episode_agent",
        "optimization_explorer_agent",
        "reflection_lesson_agent",
        "resource_search_session",
        "generator",
        "critic",
        "planner",
        "repair_policy",
    ):
        if role in lowered:
            return role
    for role in ("generator", "critic", "planner", "repair_policy"):
        if f"the {role} role" in lowered or f'"role": "{role}"' in lowered:
            return role
    return None


def run_agent_schema(
    prompt: str,
    schema: dict[str, Any],
    *,
    cwd: Path | None = None,
    timeout_sec: int | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Run one structured agent action through the project LLM runtime.

    `cwd` is accepted for API compatibility with older LLM-backed callers. The
    project runtime is HTTP-based and does not use it.
    """

    del cwd
    runtime = OpenAICompatibleRuntime.from_env()
    effective_timeout_sec = int(timeout_sec) if timeout_sec is not None else configured_runtime_timeout_sec()
    try:
        payload = runtime.run_json(
            prompt,
            schema,
            role=role or infer_runtime_role(prompt),
            timeout_sec=effective_timeout_sec,
        )
    except AgentRuntimeError as exc:
        set_last_runtime_metadata(getattr(exc, "metadata", None) or runtime.last_call_metadata)
        raise
    set_last_runtime_metadata(runtime.last_call_metadata)
    return payload
