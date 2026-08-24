"""Dependency wiring.

Everything the gateway needs is constructed here so tests can assemble the same
object graph with in-memory doubles and no network.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
import structlog

from .cache.embeddings import build_embedder
from .cache.semantic import SemanticCache
from .cache.store import InMemoryVectorStore, RedisVectorStore, VectorStore
from .config import Settings, get_settings
from .metrics import StatsBuffer
from .providers.registry import ProviderRegistry
from .ratelimit import InMemoryRateLimiter, RateLimiter, RedisRateLimiter
from .router.breaker import CircuitBreaker
from .router.engine import Gateway
from .router.rules import Policy, load_policy

log = structlog.get_logger(__name__)


@dataclass
class Runtime:
    gateway: Gateway
    settings: Settings
    client: httpx.AsyncClient
    store: VectorStore
    limiter: RateLimiter
    redis: object | None = None
    backend: str = "memory"

    async def aclose(self) -> None:
        await self.client.aclose()
        await self.store.close()
        await self.limiter.close()


async def _connect_redis(url: str):
    import redis.asyncio as aioredis

    client = aioredis.from_url(url, decode_responses=False)
    await client.ping()
    return client


async def build_runtime(
    settings: Settings | None = None, policy: Policy | None = None
) -> Runtime:
    settings = settings or get_settings()
    policy = policy or load_policy(settings.config_path)

    client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        timeout=settings.request_timeout_s,
    )

    redis = None
    store: VectorStore
    limiter: RateLimiter
    backend = "memory"
    if settings.redis_url:
        try:
            redis = await _connect_redis(settings.redis_url)
            store = RedisVectorStore(redis, max_per_namespace=settings.cache_max_candidates)
            limiter = RedisRateLimiter(redis)
            backend = "redis"
        except Exception as exc:
            # Redis is a performance and multi-replica concern, not a hard
            # dependency: degrade to per-process state and say so loudly.
            log.warning("redis.unavailable", url=settings.redis_url, error=str(exc))
            redis = None
            store = InMemoryVectorStore(max_per_namespace=settings.cache_max_candidates)
            limiter = InMemoryRateLimiter()
    else:
        store = InMemoryVectorStore(max_per_namespace=settings.cache_max_candidates)
        limiter = InMemoryRateLimiter()

    cache = SemanticCache(
        store,
        build_embedder(settings, client),
        max_candidates=settings.cache_max_candidates,
        enabled=settings.cache_enabled,
    )
    gateway = Gateway(
        settings=settings,
        policy=policy,
        registry=ProviderRegistry(policy, client),
        cache=cache,
        limiter=limiter,
        breaker=CircuitBreaker(
            failure_threshold=settings.breaker_failure_threshold,
            reset_after_s=settings.breaker_reset_after_s,
        ),
        stats=StatsBuffer(maxlen=settings.stats_window),
    )
    log.info(
        "runtime.ready",
        backend=backend,
        providers=[p.name for p in policy.providers],
        routes=[r.name for r in policy.routes],
        embedder=cache.embedder.name,
    )
    return Runtime(
        gateway=gateway,
        settings=settings,
        client=client,
        store=store,
        limiter=limiter,
        redis=redis,
        backend=backend,
    )
