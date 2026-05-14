from __future__ import annotations


class AgentRuntimeError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        category: str = "agent_runtime",
        status_code: int | None = None,
        retryable: bool = False,
        metadata: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.retryable = retryable
        self.metadata = dict(metadata or {})


class AgentRuntimeConfigError(AgentRuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(message, category="configuration", retryable=False)


class AgentRuntimeTimeoutError(AgentRuntimeError):
    def __init__(self, message: str, *, metadata: dict | None = None) -> None:
        super().__init__(message, category="external_service", retryable=True, metadata=metadata)


class AgentRuntimeParseError(AgentRuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(message, category="runtime_parse", retryable=False)
