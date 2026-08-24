from __future__ import annotations

import asyncio

import pytest

from switchboard.errors import AuthError, RateLimitedError
from switchboard.ratelimit import BudgetTracker, InMemoryRateLimiter

from .conftest import ask


async def test_bucket_allows_burst_then_blocks():
    limiter = InMemoryRateLimiter()
    for _ in range(3):
        assert (await limiter.check("k", rpm=60, burst=3)).allowed
    decision = await limiter.check("k", rpm=60, burst=3)
    assert decision.allowed is False
    assert decision.retry_after > 0


async def test_bucket_refills_over_time():
    limiter = InMemoryRateLimiter()
    # 6000 rpm = 100 tokens/second, so ~30ms restores a token.
    assert (await limiter.check("k", rpm=6000, burst=1)).allowed
    assert (await limiter.check("k", rpm=6000, burst=1)).allowed is False
    await asyncio.sleep(0.05)
    assert (await limiter.check("k", rpm=6000, burst=1)).allowed


async def test_unlimited_when_rpm_is_zero():
    limiter = InMemoryRateLimiter()
    for _ in range(50):
        assert (await limiter.check("k", rpm=0)).allowed


async def test_keys_have_independent_buckets():
    limiter = InMemoryRateLimiter()
    assert (await limiter.check("a", rpm=60, burst=1)).allowed
    assert (await limiter.check("a", rpm=60, burst=1)).allowed is False
    assert (await limiter.check("b", rpm=60, burst=1)).allowed


async def test_gateway_enforces_per_key_limit(gateway):
    # sk-batch is configured at rpm=2, burst=2.
    for i in range(2):
        await gateway.complete(ask(f"batch job {i}", model="llama3"), api_key="sk-batch")
    with pytest.raises(RateLimitedError) as exc:
        await gateway.complete(ask("batch job 3", model="llama3"), api_key="sk-batch")
    assert exc.value.status_code == 429
    assert exc.value.retry_after > 0


async def test_unknown_key_rejected(gateway):
    with pytest.raises(AuthError):
        await gateway.complete(ask("hi"), api_key="sk-nope")


async def test_missing_key_rejected_when_auth_required(gateway):
    with pytest.raises(AuthError, match="missing API key"):
        await gateway.complete(ask("hi"), api_key=None)


async def test_anonymous_allowed_when_auth_disabled(gateway):
    from .conftest import make_policy

    gateway.reload(make_policy(require_auth=False))
    result = await gateway.complete(ask("hi"), api_key=None)
    assert result.response.text()


def test_budget_tracker_accumulates_and_trips():
    budgets = BudgetTracker()
    budgets.add("team", 0.4)
    budgets.add("team", 0.4)
    assert budgets.spent("team") == pytest.approx(0.8)
    assert budgets.over_budget("team", 1.0) is False
    budgets.add("team", 0.3)
    assert budgets.over_budget("team", 1.0) is True
    assert budgets.over_budget("team", None) is False


async def test_gateway_blocks_when_daily_budget_exhausted(gateway):
    from .conftest import make_policy

    gateway.reload(
        make_policy(
            api_keys=[
                {"key": "sk-test", "name": "tester", "tags": [], "daily_budget_usd": 0.000001}
            ]
        )
    )
    # The premium route bills against `primary`, which carries per-token pricing.
    await gateway.complete(ask("first call"), api_key="sk-test")
    with pytest.raises(RateLimitedError, match="budget"):
        await gateway.complete(ask("an entirely different second call"), api_key="sk-test")
