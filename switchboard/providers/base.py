"""Provider adapter contract.

Every adapter takes a `ChatRequest` in the OpenAI shape and returns a
`ChatResponse` in the OpenAI shape. All provider-specific weirdness — Anthropic
hoisting the system prompt out of `messages`, Ollama's `/api/chat` envelope —
is confined to the adapter, which is what makes the rest of the gateway
provider-agnostic.
"""

from __future__ import annotations

import abc
import time
import uuid

import httpx

from ..errors import ProviderError, ProviderTimeout
from ..router.rules import ProviderConfig
from ..schemas import ChatRequest, ChatResponse

# Statuses worth another attempt: rate limits and transient upstream faults.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class Provider(abc.ABC):
    type: str = "base"

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    @property
    def name(self) -> str:
        return self.config.name

    @abc.abstractmethod
    async def complete(self, request: ChatRequest, *, timeout: float) -> ChatResponse:
        ...

    async def health(self) -> bool:
        """Cheap liveness probe. Adapters override where a real one exists."""
        return True

    # -- helpers shared by HTTP adapters -----------------------------------

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        body = response.text[:500]
        raise ProviderError(
            f"{self.name} returned {response.status_code}: {body}",
            provider=self.name,
            status=response.status_code,
            retryable=response.status_code in RETRYABLE_STATUS,
        )

    async def _post(self, url: str, *, json: dict, headers: dict, timeout: float):
        try:
            response = await self.client.post(
                url, json=json, headers=headers, timeout=timeout
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(
                f"{self.name} timed out after {timeout}s", provider=self.name
            ) from exc
        except httpx.HTTPError as exc:
            # Connection refused, DNS failure, reset mid-stream: all worth a retry
            # on the next target, which is the whole point of the failover chain.
            raise ProviderError(
                f"{self.name} transport error: {exc}", provider=self.name, retryable=True
            ) from exc
        self._raise_for_status(response)
        return response

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens / 1000 * self.config.cost_per_1k_input
            + completion_tokens / 1000 * self.config.cost_per_1k_output
        )


def new_response_id() -> str:
    return f"chatcmpl-sb-{uuid.uuid4().hex[:24]}"


def now() -> int:
    return int(time.time())


def approx_tokens(text: str) -> int:
    """Fallback token count for providers that do not report usage."""
    return max(1, len(text) // 4)
