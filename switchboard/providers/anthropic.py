"""Anthropic Messages API adapter.

Two shape differences matter here:
  1. Anthropic takes the system prompt as a top-level `system` string rather
     than a message with role "system".
  2. `max_tokens` is required, so we supply a default when the caller omits it.
Content blocks come back as a list; we flatten the text blocks.
"""

from __future__ import annotations

import os

import httpx

from ..config import get_settings
from ..errors import ConfigError
from ..router.rules import ProviderConfig
from ..schemas import ChatRequest, ChatResponse, Choice, Message, Usage
from .base import Provider, new_response_id, now

DEFAULT_MAX_TOKENS = 1024

_STOP_REASON_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


class AnthropicProvider(Provider):
    type = "anthropic"

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        super().__init__(config, client)
        settings = get_settings()
        self.base_url = (config.base_url or settings.anthropic_base_url).rstrip("/")
        self.api_key = (
            os.getenv(config.api_key_env) if config.api_key_env else None
        ) or settings.anthropic_api_key
        self.version = settings.anthropic_version

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ConfigError(f"provider {self.name!r} has no API key configured")
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.version,
            "Content-Type": "application/json",
            **self.config.headers,
        }

    def _payload(self, request: ChatRequest) -> dict:
        system_chunks = [m.content for m in request.messages if m.role == "system" and m.content]
        messages = [
            {"role": "assistant" if m.role == "assistant" else "user", "content": m.content or ""}
            for m in request.messages
            if m.role in ("user", "assistant")
        ]
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
        }
        if system_chunks:
            payload["system"] = "\n\n".join(system_chunks)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop_sequences"] = (
                [request.stop] if isinstance(request.stop, str) else request.stop
            )
        payload.update(self.config.params)
        return payload

    async def complete(self, request: ChatRequest, *, timeout: float) -> ChatResponse:
        response = await self._post(
            f"{self.base_url}/messages",
            json=self._payload(request),
            headers=self._headers(),
            timeout=timeout,
        )
        data = response.json()
        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage", {})
        return ChatResponse(
            id=data.get("id") or new_response_id(),
            created=now(),
            model=data.get("model", self.config.model),
            choices=[
                Choice(
                    index=0,
                    message=Message(role="assistant", content=text),
                    finish_reason=_STOP_REASON_MAP.get(data.get("stop_reason", ""), "stop"),
                )
            ],
            usage=Usage(
                prompt_tokens=usage.get("input_tokens", 0),
                completion_tokens=usage.get("output_tokens", 0),
                total_tokens=usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            ),
        )
