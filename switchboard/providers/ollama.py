"""Self-hosted Ollama adapter.

Ollama is the cheap arm of most routes: it costs nothing per token, so a policy
typically sends bulk or low-stakes traffic here and fails over to a hosted API
when the box is down or the model is not pulled.
"""

from __future__ import annotations

import httpx

from ..config import get_settings
from ..router.rules import ProviderConfig
from ..schemas import ChatRequest, ChatResponse, Choice, Message, Usage
from .base import Provider, approx_tokens, new_response_id, now


class OllamaProvider(Provider):
    type = "ollama"

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        super().__init__(config, client)
        self.base_url = (config.base_url or get_settings().ollama_base_url).rstrip("/")

    def _payload(self, request: ChatRequest) -> dict:
        options: dict = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.stop:
            options["stop"] = [request.stop] if isinstance(request.stop, str) else request.stop
        options.update(self.config.params.get("options", {}))
        return {
            "model": self.config.model,
            "messages": [
                {"role": m.role, "content": m.content or ""} for m in request.messages
            ],
            "stream": False,
            "options": options,
        }

    async def complete(self, request: ChatRequest, *, timeout: float) -> ChatResponse:
        response = await self._post(
            f"{self.base_url}/api/chat",
            json=self._payload(request),
            headers={"Content-Type": "application/json", **self.config.headers},
            timeout=timeout,
        )
        data = response.json()
        text = (data.get("message") or {}).get("content", "")
        prompt_tokens = data.get("prompt_eval_count") or approx_tokens(request.prompt_text())
        completion_tokens = data.get("eval_count") or approx_tokens(text)
        return ChatResponse(
            id=new_response_id(),
            created=now(),
            model=data.get("model", self.config.model),
            choices=[
                Choice(
                    index=0,
                    message=Message(role="assistant", content=text),
                    finish_reason="stop" if data.get("done", True) else "length",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def health(self) -> bool:
        try:
            r = await self.client.get(f"{self.base_url}/api/tags", timeout=5.0)
            return r.status_code < 500
        except Exception:
            return False
