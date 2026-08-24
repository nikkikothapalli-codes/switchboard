"""Adapter tests against mocked upstreams (no network, no credentials)."""

from __future__ import annotations

import httpx
import pytest
import respx

from switchboard.errors import ProviderError, ProviderTimeout
from switchboard.providers.anthropic import AnthropicProvider
from switchboard.providers.ollama import OllamaProvider
from switchboard.providers.openai import OpenAIProvider
from switchboard.router.rules import ProviderConfig
from switchboard.schemas import ChatRequest

REQUEST = ChatRequest(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Say hi."},
    ],
    max_tokens=64,
    temperature=0.2,
)


@pytest.fixture
async def client():
    async with httpx.AsyncClient() as c:
        yield c


@respx.mock
async def test_openai_adapter_passes_through(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unit")
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hi"},
                     "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )
    provider = OpenAIProvider(
        ProviderConfig(name="oa", type="openai", model="gpt-4o-mini",
                       api_key_env="OPENAI_API_KEY"),
        client,
    )
    response = await provider.complete(REQUEST, timeout=5)

    assert response.text() == "hi"
    assert response.usage.total_tokens == 10
    sent = route.calls[0].request
    payload = sent.read().decode()
    assert '"model":"gpt-4o-mini"' in payload   # the configured model, not the caller's
    assert sent.headers["authorization"] == "Bearer sk-unit"


@respx.mock
async def test_anthropic_adapter_hoists_system_and_flattens_blocks(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-unit")
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "model": "claude-3-5-haiku-20241022",
                "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "there"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 3},
            },
        )
    )
    provider = AnthropicProvider(
        ProviderConfig(name="an", type="anthropic", model="claude-3-5-haiku-20241022",
                       api_key_env="ANTHROPIC_API_KEY"),
        client,
    )
    response = await provider.complete(REQUEST, timeout=5)

    assert response.text() == "hello there"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.total_tokens == 15

    payload = __import__("json").loads(route.calls[0].request.read())
    assert payload["system"] == "You are terse."
    assert [m["role"] for m in payload["messages"]] == ["user"]
    assert payload["max_tokens"] == 64


@respx.mock
async def test_ollama_adapter_maps_envelope_and_options(client):
    route = respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "llama3.1:8b",
                "message": {"role": "assistant", "content": "yo"},
                "done": True,
                "prompt_eval_count": 20,
                "eval_count": 2,
            },
        )
    )
    provider = OllamaProvider(
        ProviderConfig(name="ol", type="ollama", model="llama3.1:8b"), client
    )
    response = await provider.complete(REQUEST, timeout=5)

    assert response.text() == "yo"
    assert response.usage.prompt_tokens == 20
    payload = __import__("json").loads(route.calls[0].request.read())
    assert payload["options"]["num_predict"] == 64
    assert payload["stream"] is False


@respx.mock
@pytest.mark.parametrize(
    ("status", "retryable"),
    [(429, True), (500, True), (503, True), (400, False), (401, False), (404, False)],
)
async def test_status_codes_are_classified_for_retry(client, monkeypatch, status, retryable):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unit")
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(status, json={"error": "nope"})
    )
    provider = OpenAIProvider(
        ProviderConfig(name="oa", type="openai", model="m", api_key_env="OPENAI_API_KEY"), client
    )
    with pytest.raises(ProviderError) as exc:
        await provider.complete(REQUEST, timeout=5)
    assert exc.value.retryable is retryable
    assert exc.value.provider == "oa"


@respx.mock
async def test_timeout_becomes_a_retryable_provider_timeout(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unit")
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("too slow")
    )
    provider = OpenAIProvider(
        ProviderConfig(name="oa", type="openai", model="m", api_key_env="OPENAI_API_KEY"), client
    )
    with pytest.raises(ProviderTimeout) as exc:
        await provider.complete(REQUEST, timeout=1)
    assert exc.value.retryable is True


@respx.mock
async def test_connection_error_is_retryable(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unit")
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=httpx.ConnectError("refused")
    )
    provider = OpenAIProvider(
        ProviderConfig(name="oa", type="openai", model="m", api_key_env="OPENAI_API_KEY"), client
    )
    with pytest.raises(ProviderError) as exc:
        await provider.complete(REQUEST, timeout=1)
    assert exc.value.retryable is True


def test_cost_estimation_uses_configured_pricing(client):
    provider = OpenAIProvider(
        ProviderConfig(
            name="oa", type="openai", model="m",
            cost_per_1k_input=0.001, cost_per_1k_output=0.002,
        ),
        client,
    )
    assert provider.estimate_cost(1000, 500) == pytest.approx(0.002)
