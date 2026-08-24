"""The gateway core: auth, cache, route selection, retries, failover, accounting.

Request lifecycle
-----------------
    authenticate -> rate limit -> select route -> cache lookup
        -> for each target in the failover chain:
               skip if its circuit breaker is open
               attempt, with exponential backoff + jitter on retryable errors
        -> store in cache -> record metrics -> return

The ordering is load-bearing. Cache lookup happens *before* provider selection
so a hit costs one embedding and no upstream call; rate limiting happens before
the cache so a runaway client cannot spin the gateway for free.
"""

from __future__ import annotations

import asyncio
import random
import time

import structlog

from ..cache.semantic import SemanticCache
from ..config import Settings
from ..errors import (
    AllTargetsFailedError,
    AuthError,
    NoRouteError,
    ProviderError,
    RateLimitedError,
)
from ..metrics import (
    COST,
    COST_SAVED,
    LATENCY,
    PROVIDER_CALLS,
    REQUESTS,
    TOKENS,
    RequestRecord,
    StatsBuffer,
)
from ..providers.registry import ProviderRegistry
from ..ratelimit import BudgetTracker, RateLimiter
from ..schemas import ChatRequest, ChatResponse, CompletionResult, RouteDecision
from .breaker import CircuitBreaker
from .rules import ApiKeyConfig, Policy, RouteConfig

log = structlog.get_logger(__name__)

ANONYMOUS = ApiKeyConfig(key="", name="anonymous", tags=["anonymous"])


class Gateway:
    def __init__(
        self,
        *,
        settings: Settings,
        policy: Policy,
        registry: ProviderRegistry,
        cache: SemanticCache,
        limiter: RateLimiter,
        breaker: CircuitBreaker | None = None,
        stats: StatsBuffer | None = None,
    ) -> None:
        self.settings = settings
        self.policy = policy
        self.registry = registry
        self.cache = cache
        self.limiter = limiter
        self.breaker = breaker or CircuitBreaker(
            failure_threshold=settings.breaker_failure_threshold,
            reset_after_s=settings.breaker_reset_after_s,
        )
        self.stats = stats or StatsBuffer(maxlen=settings.stats_window)
        self.budgets = BudgetTracker()
        self._keys = _index_keys(policy)

    # -- policy ------------------------------------------------------------

    def reload(self, policy: Policy) -> None:
        """Swap routing policy in place. In-flight requests finish on the old one."""
        self.policy = policy
        self.registry.reload(policy)
        self._keys = _index_keys(policy)
        log.info("policy.reloaded", routes=len(policy.routes), providers=len(policy.providers))

    # -- auth --------------------------------------------------------------

    def authenticate(self, api_key: str | None) -> ApiKeyConfig:
        if not self.policy.require_auth and not api_key:
            return ANONYMOUS
        if not api_key:
            raise AuthError("missing API key: send 'Authorization: Bearer <key>'")
        principal = self._keys.get(api_key)
        if principal is None:
            raise AuthError("unrecognised API key")
        return principal

    # -- main entry point --------------------------------------------------

    async def complete(
        self,
        request: ChatRequest,
        *,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> CompletionResult:
        headers = headers or {}
        started = time.perf_counter()
        principal = self.authenticate(api_key)

        await self._enforce_limits(principal)

        route = self.policy.select(request, key_tags=principal.tags, headers=headers)
        if route is None:
            REQUESTS.labels(route="none", outcome="no_route").inc()
            raise NoRouteError(f"no route matches model {request.model!r}")

        cache_policy = route.cache or self.policy.default_cache()
        namespace = SemanticCache.namespace(request, cache_policy, route.name, principal.name)

        lookup = await self.cache.lookup(request, cache_policy, namespace)
        if lookup.hit and lookup.response is not None:
            return self._finish_cache_hit(request, route, lookup, principal, started)

        response, provider_name, attempts = await self._dispatch(request, route)

        latency_ms = (time.perf_counter() - started) * 1000
        provider = self.registry.get(provider_name)
        cost = provider.estimate_cost(
            response.usage.prompt_tokens, response.usage.completion_tokens
        )

        await self.cache.store_response(request, response, cache_policy, namespace)

        self._record(
            route=route.name,
            provider=provider_name,
            model=response.model,
            status="ok",
            cache="miss" if cache_policy.enabled else "bypass",
            latency_ms=latency_ms,
            cost=cost,
            response=response,
            principal=principal,
            attempts=attempts,
        )
        self.budgets.add(principal.name, cost)

        return CompletionResult(
            response=response,
            decision=RouteDecision(
                route=route.name,
                provider=provider_name,
                model=response.model,
                attempts=attempts,
                cache="miss" if cache_policy.enabled else "bypass",
                similarity=lookup.similarity,
                latency_ms=round(latency_ms, 2),
                cost_usd=round(cost, 6),
            ),
        )

    # -- internals ---------------------------------------------------------

    async def _enforce_limits(self, principal: ApiKeyConfig) -> None:
        if principal.rpm:
            decision = await self.limiter.check(
                principal.name, rpm=principal.rpm, burst=principal.burst
            )
            if not decision.allowed:
                raise RateLimitedError(
                    f"rate limit exceeded for key {principal.name!r} "
                    f"({principal.rpm} rpm)",
                    retry_after=round(decision.retry_after, 2),
                )
        if self.budgets.over_budget(principal.name, principal.daily_budget_usd):
            raise RateLimitedError(
                f"daily budget of ${principal.daily_budget_usd:.2f} exhausted for "
                f"key {principal.name!r}",
                retry_after=3600.0,
            )

    def _chain(self, route: RouteConfig) -> list[str]:
        targets = list(route.targets)
        if route.strategy != "weighted" or len(targets) < 2:
            return targets
        # Weighted: pick the first hop probabilistically, keep the declared
        # order for the rest so failover semantics are unchanged.
        weights = [max(0, self.policy.provider(t).weight) for t in targets]
        if sum(weights) <= 0:
            return targets
        first = random.choices(targets, weights=weights, k=1)[0]
        return [first, *[t for t in targets if t != first]]

    async def _dispatch(
        self, request: ChatRequest, route: RouteConfig
    ) -> tuple[ChatResponse, str, list[dict]]:
        retries = route.retries or self.policy.default_retries()
        timeout = (
            route.timeout_s
            or self.policy.default_timeout()
            or self.settings.request_timeout_s
        )
        attempts: list[dict] = []

        for target in self._chain(route):
            provider = self.registry.get(target)
            provider_timeout = provider.config.timeout_s or timeout

            if not self.breaker.allow(target):
                attempts.append(
                    {"provider": target, "attempt": 0, "status": "skipped", "error": "circuit open"}
                )
                PROVIDER_CALLS.labels(provider=target, outcome="skipped").inc()
                continue

            for attempt in range(1, retries.max_attempts + 1):
                call_started = time.perf_counter()
                try:
                    response = await provider.complete(request, timeout=provider_timeout)
                except ProviderError as exc:
                    elapsed = (time.perf_counter() - call_started) * 1000
                    attempts.append(
                        {
                            "provider": target,
                            "attempt": attempt,
                            "status": exc.status or "error",
                            "error": exc.message[:200],
                            "latency_ms": round(elapsed, 2),
                        }
                    )
                    PROVIDER_CALLS.labels(provider=target, outcome="error").inc()
                    self.breaker.record_failure(target, exc.message)
                    log.warning(
                        "provider.failed",
                        provider=target,
                        attempt=attempt,
                        retryable=exc.retryable,
                        error=exc.message[:200],
                    )
                    if not exc.retryable or attempt == retries.max_attempts:
                        break  # give up on this target; fail over to the next
                    await asyncio.sleep(_backoff(attempt, retries))
                except Exception as exc:  # adapter bug or bad config
                    attempts.append(
                        {
                            "provider": target,
                            "attempt": attempt,
                            "status": "error",
                            "error": str(exc)[:200],
                        }
                    )
                    PROVIDER_CALLS.labels(provider=target, outcome="error").inc()
                    self.breaker.record_failure(target, str(exc))
                    break
                else:
                    elapsed = (time.perf_counter() - call_started) * 1000
                    attempts.append(
                        {
                            "provider": target,
                            "attempt": attempt,
                            "status": "ok",
                            "latency_ms": round(elapsed, 2),
                        }
                    )
                    PROVIDER_CALLS.labels(provider=target, outcome="ok").inc()
                    self.breaker.record_success(target)
                    return response, target, attempts

        REQUESTS.labels(route=route.name, outcome="all_targets_failed").inc()
        raise AllTargetsFailedError(
            f"all targets failed for route {route.name!r}: {route.targets}", attempts
        )

    def _finish_cache_hit(self, request, route, lookup, principal, started) -> CompletionResult:
        latency_ms = (time.perf_counter() - started) * 1000
        response = lookup.response
        assert response is not None
        # What the call *would* have cost had it gone upstream — this is the
        # number the cost-reduction claim on the dashboard is built from.
        primary = self.registry.get(route.targets[0])
        avoided = primary.estimate_cost(
            response.usage.prompt_tokens, response.usage.completion_tokens
        )
        COST_SAVED.labels(route=route.name).inc(avoided)
        self._record(
            route=route.name,
            provider=f"cache:{route.targets[0]}",
            model=response.model,
            status="ok",
            cache="hit",
            latency_ms=latency_ms,
            cost=0.0,
            saved=avoided,
            response=response,
            principal=principal,
            attempts=[],
            billed=False,
        )
        return CompletionResult(
            response=response,
            decision=RouteDecision(
                route=route.name,
                provider=f"cache:{route.targets[0]}",
                model=response.model,
                cache="hit",
                similarity=lookup.similarity,
                latency_ms=round(latency_ms, 2),
                cost_usd=0.0,
            ),
        )

    def _record(
        self,
        *,
        route: str,
        provider: str,
        model: str,
        status: str,
        cache: str,
        latency_ms: float,
        cost: float,
        response: ChatResponse,
        saved: float = 0.0,
        principal: ApiKeyConfig,
        attempts: list[dict],
        billed: bool = True,
    ) -> None:
        REQUESTS.labels(route=route, outcome=status).inc()
        LATENCY.labels(route=route, provider=provider, cache=cache).observe(latency_ms / 1000)
        if billed:
            TOKENS.labels(provider=provider, direction="input").inc(response.usage.prompt_tokens)
            TOKENS.labels(provider=provider, direction="output").inc(
                response.usage.completion_tokens
            )
            COST.labels(provider=provider).inc(cost)
        self.stats.add(
            RequestRecord(
                ts=time.time(),
                route=route,
                provider=provider,
                model=model,
                status=status,
                cache=cache,
                latency_ms=round(latency_ms, 2),
                cost_usd=round(cost, 6),
                saved_usd=round(saved, 6),
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                key=principal.name,
                attempts=attempts,
            )
        )

    def record_failure(self, route: str, principal_name: str = "anonymous") -> None:
        """Log a request that never produced a response (for the dashboard)."""
        self.stats.add(
            RequestRecord(
                ts=time.time(),
                route=route,
                provider="-",
                model="-",
                status="error",
                cache="bypass",
                latency_ms=0.0,
                cost_usd=0.0,
                saved_usd=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                key=principal_name,
            )
        )


def _backoff(attempt: int, retries) -> float:
    """Exponential backoff with full jitter.

    Full jitter (uniform over [0, delay]) rather than fixed delay: when a
    provider rate-limits a burst of concurrent requests, retrying them all at
    the same instant just reproduces the burst.
    """
    delay_ms = min(retries.max_delay_ms, retries.base_delay_ms * (2 ** (attempt - 1)))
    if retries.jitter:
        delay_ms = random.uniform(0, delay_ms)
    return delay_ms / 1000


def _index_keys(policy: Policy) -> dict[str, ApiKeyConfig]:
    import os

    index: dict[str, ApiKeyConfig] = {}
    for entry in policy.api_keys:
        raw = entry.key
        if raw.startswith("env:"):
            resolved = os.getenv(raw[4:])
            if not resolved:
                log.warning("api_key.unresolved", name=entry.name, var=raw[4:])
                continue
            raw = resolved
        index[raw] = entry
    return index
