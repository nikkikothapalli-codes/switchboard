"""OpenAI (and any OpenAI-compatible endpoint: vLLM, Together, Groq, LM Studio).

Because the gateway's own wire format is the OpenAI one, this adapter is mostly
a pass-through — it swaps in the configured model and merges provider params.
"""

from __future__ import annotations

import httpx

from ..config import get_settings
from ..errors import ConfigError
from ..router.rules import ProviderConfig
from ..schemas import ChatRequest, ChatResponse
from .base import Provider


class OpenAIProvider(Provider):
    type = "openai"

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        super().__init__(config, client)
        settings = get_settings()
        self.base_url = (config.base_url or settings.openai_base_url).rstrip("/")
        self.api_key = _resolve_key(config, settings.openai_api_key)

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ConfigError(f"provider {self.name!r} has no API key configured")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.config.headers,
        }

    async def complete(self, request: ChatRequest, *, timeout: float) -> ChatResponse:
        payload = request.model_dump(exclude_none=True, exclude={"stream"})
        payload["model"] = self.config.model
        payload["stream"] = False
        payload.update(self.config.params)

        response = await self._post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self._headers(),
            timeout=timeout,
        )
        return ChatResponse.model_validate(response.json())

    async def health(self) -> bool:
        try:
            r = await self.client.get(
                f"{self.base_url}/models", headers=self._headers(), timeout=5.0
            )
            return r.status_code < 500
        except Exception:
            return False


def _resolve_key(config: ProviderConfig, fallback: str | None) -> str | None:
    import os

    if config.api_key_env:
        return os.getenv(config.api_key_env) or fallback
    return fallback
