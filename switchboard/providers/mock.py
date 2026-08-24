"""Deterministic in-process provider.

This exists so the gateway is demonstrable and testable with zero credentials:
`docker compose up` gives you a working endpoint, and the test suite drives
failover by asking a mock to fail on command. It also doubles as a load-shedding
target — point a route at a mock with `params.text` to serve a canned response
during an incident.

Config knobs (under `params`):
    text          canned reply; defaults to an echo of the last user message
    latency_ms    artificial delay
    fail_times    fail the first N calls, then succeed (exercises retries)
    always_fail   never succeed (exercises failover to the next target)
    fail_status   HTTP status to report on failure (default 503, retryable)
"""

from __future__ import annotations

import asyncio

import httpx

from ..errors import ProviderError
from ..router.rules import ProviderConfig
from ..schemas import ChatRequest, ChatResponse, Choice, Message, Usage
from .base import RETRYABLE_STATUS, Provider, approx_tokens, new_response_id, now


class MockProvider(Provider):
    type = "mock"

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        super().__init__(config, client)
        params = config.params or {}
        self.text: str | None = params.get("text")
        self.latency_ms: int = int(params.get("latency_ms", 0))
        self.always_fail: bool = bool(params.get("always_fail", False))
        self.fail_times: int = int(params.get("fail_times", 0))
        self.fail_status: int = int(params.get("fail_status", 503))
        self.calls = 0

    async def complete(self, request: ChatRequest, *, timeout: float) -> ChatResponse:
        self.calls += 1
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        if self.always_fail or self.calls <= self.fail_times:
            raise ProviderError(
                f"{self.name} simulated failure (call {self.calls})",
                provider=self.name,
                status=self.fail_status,
                retryable=self.fail_status in RETRYABLE_STATUS,
            )

        text = self.text if self.text is not None else _echo(request)
        prompt_tokens = approx_tokens(request.prompt_text())
        completion_tokens = approx_tokens(text)
        return ChatResponse(
            id=new_response_id(),
            created=now(),
            model=self.config.model,
            choices=[
                Choice(index=0, message=Message(role="assistant", content=text)),
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


def _echo(request: ChatRequest) -> str:
    last_user = next(
        (m.content for m in reversed(request.messages) if m.role == "user" and m.content),
        "",
    )
    return f"[mock:{request.model}] {last_user.strip()[:400]}"
