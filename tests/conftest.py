from __future__ import annotations

import httpx
import pytest
import pytest_asyncio

from switchboard.bootstrap import Runtime
from switchboard.cache.embeddings import HashingEmbedder
from switchboard.cache.semantic import SemanticCache
from switchboard.cache.store import InMemoryVectorStore
from switchboard.config import Settings
from switchboard.metrics import StatsBuffer
from switchboard.providers.registry import ProviderRegistry
from switchboard.ratelimit import InMemoryRateLimiter
from switchboard.router.breaker import CircuitBreaker
from switchboard.router.engine import Gateway
from switchboard.router.rules import Policy
from switchboard.schemas import ChatRequest

BASE_POLICY = {
    "version": 1,
    "providers": [
        {
            "name": "primary",
            "type": "mock",
            "model": "primary-7b",
            "cost_per_1k_input": 0.001,
            "cost_per_1k_output": 0.002,
        },
        {"name": "secondary", "type": "mock", "model": "secondary-7b",
         "params": {"text": "from secondary"}},
        {"name": "fallback", "type": "mock", "model": "fallback",
         "params": {"text": "from fallback"}},
    ],
    "routes": [
        {
            "name": "premium",
            "match": {"model": ["gpt-4*"]},
            "targets": ["primary", "secondary", "fallback"],
            "cache": {"enabled": True, "threshold": 0.9, "ttl_s": 60},
        },
        {
            "name": "default",
            "targets": ["secondary", "fallback"],
            "cache": {"enabled": False},
        },
    ],
    "api_keys": [
        {"key": "sk-test", "name": "tester", "tags": ["production"], "rpm": 600},
        {"key": "sk-batch", "name": "batcher", "tags": ["batch"], "rpm": 2, "burst": 2},
    ],
}


def make_policy(**overrides) -> Policy:
    import copy

    data = copy.deepcopy(BASE_POLICY)
    data.update(overrides)
    return Policy.model_validate(data)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        redis_url=None,
        embedding_backend="hashing",
        embedding_dim=256,
        cache_enabled=True,
        breaker_failure_threshold=2,
        breaker_reset_after_s=0.2,
        json_logs=False,
    )


@pytest.fixture
def policy() -> Policy:
    return make_policy()


@pytest_asyncio.fixture
async def client() -> httpx.AsyncClient:
    async with httpx.AsyncClient() as c:
        yield c


@pytest.fixture
def gateway(settings, policy, client) -> Gateway:
    cache = SemanticCache(
        InMemoryVectorStore(), HashingEmbedder(dim=settings.embedding_dim), max_candidates=64
    )
    return Gateway(
        settings=settings,
        policy=policy,
        registry=ProviderRegistry(policy, client),
        cache=cache,
        limiter=InMemoryRateLimiter(),
        breaker=CircuitBreaker(failure_threshold=2, reset_after_s=0.2),
        stats=StatsBuffer(maxlen=100),
    )


@pytest.fixture
def runtime(gateway, settings, client) -> Runtime:
    return Runtime(
        gateway=gateway,
        settings=settings,
        client=client,
        store=gateway.cache.store,
        limiter=gateway.limiter,
        backend="memory",
    )


@pytest.fixture
def app(runtime, settings):
    from switchboard.main import create_app

    return create_app(settings=settings, runtime=runtime)


def ask(text: str, model: str = "gpt-4o", **kwargs) -> ChatRequest:
    return ChatRequest(
        model=model, messages=[{"role": "user", "content": text}], temperature=0, **kwargs
    )
