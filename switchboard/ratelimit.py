"""Per-key rate limiting.

A token bucket, not a fixed window: fixed windows let a caller send 2x their
quota across a boundary, which is exactly when an upstream provider starts
429-ing everyone else on the same account.

The Redis implementation is a single Lua script so refill-and-consume is atomic
across gateway replicas. Without Redis it degrades to a per-process bucket,
which is correct for single-node deployments and tests.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass

from .metrics import RATE_LIMITED

# KEYS[1]=bucket  ARGV: rate/sec, burst, now, cost
_LUA = """
local bucket = KEYS[1]
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])

local state = redis.call('HMGET', bucket, 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil then
  tokens = burst
  ts = now
end

tokens = math.min(burst, tokens + (now - ts) * rate)
local allowed = 0
local retry_after = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_after = (cost - tokens) / rate
end

redis.call('HMSET', bucket, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', bucket, math.ceil(burst / rate) + 60)
return {allowed, tostring(tokens), tostring(retry_after)}
"""


@dataclass
class Decision:
    allowed: bool
    remaining: float = 0.0
    retry_after: float = 0.0
    limit: int = 0


class RateLimiter(abc.ABC):
    @abc.abstractmethod
    async def check(self, key: str, *, rpm: int, burst: int | None = None) -> Decision: ...

    async def close(self) -> None:  # pragma: no cover - trivial
        return None


class InMemoryRateLimiter(RateLimiter):
    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}

    async def check(self, key: str, *, rpm: int, burst: int | None = None) -> Decision:
        if rpm <= 0:
            return Decision(allowed=True, remaining=float("inf"))
        rate = rpm / 60.0
        cap = float(burst or rpm)
        now = time.monotonic()
        tokens, ts = self._buckets.get(key, (cap, now))
        tokens = min(cap, tokens + (now - ts) * rate)
        if tokens >= 1.0:
            self._buckets[key] = (tokens - 1.0, now)
            return Decision(allowed=True, remaining=tokens - 1.0, limit=rpm)
        self._buckets[key] = (tokens, now)
        RATE_LIMITED.labels(key=key).inc()
        return Decision(
            allowed=False, remaining=tokens, retry_after=(1.0 - tokens) / rate, limit=rpm
        )


class RedisRateLimiter(RateLimiter):
    def __init__(self, redis) -> None:
        self.redis = redis
        self._script = redis.register_script(_LUA)
        self._fallback = InMemoryRateLimiter()

    async def check(self, key: str, *, rpm: int, burst: int | None = None) -> Decision:
        if rpm <= 0:
            return Decision(allowed=True, remaining=float("inf"))
        rate = rpm / 60.0
        cap = float(burst or rpm)
        try:
            allowed, remaining, retry_after = await self._script(
                keys=[f"sb:rl:{key}"], args=[rate, cap, time.time(), 1]
            )
        except Exception:
            # Losing Redis must not lock every caller out of the gateway.
            return await self._fallback.check(key, rpm=rpm, burst=burst)

        if not int(allowed):
            RATE_LIMITED.labels(key=key).inc()
        return Decision(
            allowed=bool(int(allowed)),
            remaining=float(remaining),
            retry_after=float(retry_after),
            limit=rpm,
        )


class BudgetTracker:
    """Rolling daily spend per API key, enforced alongside the rate limit."""

    def __init__(self) -> None:
        self._spend: dict[str, tuple[str, float]] = {}

    @staticmethod
    def _today() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def add(self, key: str, cost_usd: float) -> float:
        day = self._today()
        stored_day, total = self._spend.get(key, (day, 0.0))
        total = total if stored_day == day else 0.0
        total += cost_usd
        self._spend[key] = (day, total)
        return total

    def spent(self, key: str) -> float:
        day, total = self._spend.get(key, (self._today(), 0.0))
        return total if day == self._today() else 0.0

    def over_budget(self, key: str, budget_usd: float | None) -> bool:
        return budget_usd is not None and self.spent(key) >= budget_usd

    def snapshot(self) -> dict[str, float]:
        today = self._today()
        return {k: round(v, 6) for k, (d, v) in self._spend.items() if d == today}
