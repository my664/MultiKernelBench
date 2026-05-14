from __future__ import annotations

import json
import hashlib
import os
import socket
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen as default_urlopen

from kernel_agent.agent_runtime.base import AgentRuntimeConfig
from kernel_agent.agent_runtime.env_config import get_agent_env
from kernel_agent.agent_runtime.errors import AgentRuntimeConfigError, AgentRuntimeError, AgentRuntimeParseError, AgentRuntimeTimeoutError


UrlOpen = Callable[..., Any]
_TRANSIENT_FAILURE_METADATA_KEYS = {
    "error_category",
    "status_code",
    "retryable",
    "response_body_excerpt",
    "response_body_bytes",
    "response_body_sha256",
}


class OpenAICompatibleRuntime:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        endpoint: str = "responses",
        urlopen: UrlOpen | None = None,
        max_attempts: int | None = None,
        retry_backoff_seconds: float | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = AgentRuntimeConfig(
            base_url=str(base_url).rstrip("/"),
            model=str(model),
            api_key=str(api_key),
            endpoint=str(endpoint or "responses"),
        )
        self._urlopen = urlopen or default_urlopen
        self.max_attempts = _coerce_attempts(
            max_attempts if max_attempts is not None else get_agent_env("KERNEL_AGENT_LLM_MAX_ATTEMPTS"),
        )
        self.retry_backoff_seconds = _coerce_float(
            retry_backoff_seconds
            if retry_backoff_seconds is not None
            else get_agent_env("KERNEL_AGENT_LLM_RETRY_BACKOFF_SECONDS"),
            default=0.1,
        )
        self._sleep = sleep_fn or time.sleep
        self.last_call_metadata: dict[str, Any] = {}

    @classmethod
    def from_env(cls) -> "OpenAICompatibleRuntime":
        base_url = get_agent_env("KERNEL_AGENT_LLM_BASE_URL")
        model = get_agent_env("KERNEL_AGENT_LLM_MODEL")
        api_key = get_agent_env("KERNEL_AGENT_LLM_API_KEY")
        endpoint = get_agent_env("KERNEL_AGENT_LLM_ENDPOINT", "responses")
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
            raise AgentRuntimeConfigError(f"Missing direct LLM runtime environment variables: {', '.join(missing)}")
        return cls(base_url=base_url or "", model=model or "", api_key=api_key or "", endpoint=endpoint)

    def run_json(self, prompt: str, schema: dict, *, role: str | None = None, timeout_sec: int = 600) -> dict:
        started = time.monotonic()
        self.last_call_metadata = self._base_metadata(role=role, timeout_sec=timeout_sec)
        current_prompt = prompt
        recovered_error: AgentRuntimeError | None = None
        for attempt_index in range(1, self.max_attempts + 1):
            self.last_call_metadata["attempt_count"] = attempt_index
            try:
                result, response_summary = self._run_json_once(current_prompt, schema, role=role, timeout_sec=timeout_sec)
                for key in _TRANSIENT_FAILURE_METADATA_KEYS:
                    self.last_call_metadata.pop(key, None)
                self.last_call_metadata.update(
                    {
                        "status": "success",
                        "elapsed_ms": _elapsed_ms(started),
                        "response_summary": response_summary,
                    }
                )
                if recovered_error is not None:
                    self.last_call_metadata["recovered_error_category"] = recovered_error.category
                    self.last_call_metadata["recovered_status_code"] = recovered_error.status_code
                return result
            except AgentRuntimeError as exc:
                self.last_call_metadata.update(
                    {
                        "status": "failed",
                        "elapsed_ms": _elapsed_ms(started),
                        "error_category": exc.category,
                        "status_code": exc.status_code,
                        "retryable": exc.retryable,
                    }
                )
                self.last_call_metadata.update(exc.metadata)
                exc.metadata = dict(self.last_call_metadata)
                if not _should_retry(exc, attempt_index, self.max_attempts):
                    raise
                recovered_error = exc
                self._sleep(self.retry_backoff_seconds * attempt_index)
                current_prompt = _retry_prompt(prompt, exc, attempt_index=attempt_index)

        raise AgentRuntimeError("Direct LLM runtime exhausted attempts", metadata=dict(self.last_call_metadata))

    def _run_json_once(self, prompt: str, schema: dict, *, role: str | None = None, timeout_sec: int = 600) -> tuple[dict, dict]:
        schema_name = f"{_safe_schema_name(role)}_output"
        response_schema = _strict_response_schema(schema)
        body = {
            "model": self.config.model,
            "input": prompt,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "schema": response_schema,
                    "strict": True,
                }
            },
        }
        body_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.last_call_metadata.update(
            {
                "schema_name": schema_name,
                "strict_schema": True,
                "request_body_bytes": len(body_bytes),
                "request_body_sha256": hashlib.sha256(body_bytes).hexdigest(),
            }
        )
        request = Request(
            self.config.responses_url,
            data=body_bytes,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "KernelPilot/agent-runtime",
            },
            method="POST",
        )
        try:
            with self._urlopen(request, timeout=timeout_sec) as response:
                response_body = response.read()
        except HTTPError as exc:
            raise self._http_error(exc) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise AgentRuntimeTimeoutError(
                f"Direct LLM runtime timed out after {timeout_sec}s",
                metadata={
                    "failure_reason": "runtime_timeout",
                    "timeout_sec": timeout_sec,
                },
            ) from exc
        except URLError as exc:
            raise AgentRuntimeError(
                f"Direct LLM runtime request failed: {_redact(str(exc.reason), self.config.api_key)}",
                category="external_service",
                retryable=True,
            ) from exc

        response_payload = _loads_response_json(response_body, api_key=self.config.api_key)
        text = _extract_text(response_payload)
        result = _loads_model_json(text, api_key=self.config.api_key)
        _validate_minimal_schema(result, schema)
        return result, _response_summary(text, result)

    def _http_error(self, exc: HTTPError) -> AgentRuntimeError:
        try:
            response_body = exc.read()
        except Exception:
            response_body = b""
        body_excerpt = _decode_bytes(response_body)[:800]
        redacted_excerpt = _redact(body_excerpt, self.config.api_key)
        status_code = int(getattr(exc, "code", 0) or 0)
        retryable = status_code == 429 or status_code >= 500
        return AgentRuntimeError(
            "Direct LLM runtime HTTP error "
            f"{status_code}: {_redact(str(getattr(exc, 'msg', '')), self.config.api_key)} "
            f"{redacted_excerpt}".strip(),
            category="external_service",
            status_code=status_code,
            retryable=retryable,
            metadata={
                "response_body_excerpt": redacted_excerpt,
                "response_body_bytes": len(response_body),
                "response_body_sha256": hashlib.sha256(response_body).hexdigest(),
            },
        )

    def _base_metadata(self, *, role: str | None, timeout_sec: int) -> dict[str, Any]:
        return {
            "runtime_backend": "direct_llm",
            "provider": "openai_compatible",
            "model": self.config.model,
            "endpoint": self.config.responses_url,
            "role": role or "agent",
            "timeout_sec": timeout_sec,
            "attempt_count": 0,
            "max_attempts": self.max_attempts,
            "status": "started",
        }


def _coerce_attempts(value: Any) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 2


def _coerce_float(value: Any, *, default: float) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return default


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _should_retry(exc: AgentRuntimeError, attempt_index: int, max_attempts: int) -> bool:
    if attempt_index >= max_attempts:
        return False
    return exc.retryable or exc.category in {"runtime_parse"}


def _retry_prompt(prompt: str, exc: AgentRuntimeError, *, attempt_index: int) -> str:
    return (
        f"{prompt}\n\n"
        f"Previous attempt failed before producing valid structured JSON. "
        f"Attempt {attempt_index} error category: {exc.category}. "
        "Return JSON only and satisfy every required field in the schema."
    )


def _response_summary(text: str, payload: dict) -> dict[str, Any]:
    keys = sorted(str(key) for key in payload.keys())
    return {
        "text_length": len(str(text or "")),
        "json_keys": keys[:20],
        "json_key_count": len(keys),
    }


def _safe_schema_name(role: str | None) -> str:
    text = str(role or "agent").strip().lower()
    safe = []
    for char in text:
        if char.isalnum() or char == "_":
            safe.append(char)
        elif char in {"-", " "}:
            safe.append("_")
    return "".join(safe).strip("_") or "agent"


def _strict_response_schema(schema: Any) -> Any:
    if isinstance(schema, list):
        return [_strict_response_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    payload = {key: _strict_response_schema(value) for key, value in schema.items()}
    is_object_schema = payload.get("type") == "object" or "properties" in payload
    if is_object_schema:
        properties = payload.get("properties")
        if not isinstance(properties, dict):
            properties = {}
            payload["properties"] = properties
        payload["required"] = list(properties.keys())
        payload["additionalProperties"] = False
    return payload


def _decode_bytes(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return value.decode("utf-8", errors="replace")


def _redact(text: str, api_key: str) -> str:
    if api_key:
        text = text.replace(api_key, "<redacted>")
    return text


def _loads_response_json(response_body: bytes | str, *, api_key: str) -> Any:
    text = _decode_bytes(response_body)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise AgentRuntimeParseError(f"Direct LLM runtime returned non-JSON response: {_redact(text[:800], api_key)}") from exc


def _extract_text(response_payload: Any) -> str:
    if isinstance(response_payload, dict):
        output_text = response_payload.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text

        output = response_payload.get("output")
        if isinstance(output, list):
            collected = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                content = item.get("content")
                if not isinstance(content, list):
                    continue
                for content_item in content:
                    if isinstance(content_item, dict) and isinstance(content_item.get("text"), str):
                        collected.append(content_item["text"])
            if collected:
                return "\n".join(collected)

        choices = response_payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        parts = [
                            item.get("text", "")
                            for item in content
                            if isinstance(item, dict) and isinstance(item.get("text"), str)
                        ]
                        if parts:
                            return "\n".join(parts)

        if "model" not in response_payload and "id" not in response_payload:
            return json.dumps(response_payload, ensure_ascii=False)

    raise AgentRuntimeParseError("Direct LLM runtime response did not contain model output text")


def _loads_model_json(text: str, *, api_key: str) -> dict:
    normalized = _strip_markdown_fence(str(text or "").strip())
    try:
        payload = json.loads(normalized)
    except json.JSONDecodeError:
        payload = json.loads(_extract_json_object(normalized))
    if not isinstance(payload, dict):
        raise AgentRuntimeParseError("Direct LLM runtime output JSON must be an object")
    return payload


def _strip_markdown_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def _extract_json_object(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    raise AgentRuntimeParseError(f"Direct LLM runtime output was not valid JSON: {text[:800]}")


def _validate_minimal_schema(payload: dict, schema: dict) -> None:
    if not isinstance(schema, dict):
        return
    if schema.get("type") == "object" and not isinstance(payload, dict):
        raise AgentRuntimeParseError("Direct LLM runtime output does not satisfy object schema")
    required = schema.get("required")
    if isinstance(required, list):
        missing = [str(key) for key in required if key not in payload]
        if missing:
            raise AgentRuntimeParseError(f"Direct LLM runtime output missing required field(s): {', '.join(missing)}")
