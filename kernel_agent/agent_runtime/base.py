from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentRuntimeConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    endpoint: str = "responses"

    @property
    def responses_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.endpoint.lstrip('/')}"
