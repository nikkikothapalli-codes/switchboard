from __future__ import annotations

import asyncio

import pytest

from switchboard.errors import AllTargetsFailedError, NoRouteError
from switchboard.router.breaker import CircuitBreaker, State

from .conftest import ask, make_policy


def rebuild(gateway, **route_overrides):
    """Swap in a policy variant without rebuilding the whole fixture graph."""
    policy = make_policy(**route_overrides)
    gateway.reload(policy)
    return gateway


async def test_retries_then_succeeds_on_same_provider(gateway):
    rebuild(
        gateway,
        providers=[
            {"name": "primary", "type": "mock", "model": "m", "params": {"fail_times": 2}},
            {"name": "secondary", "type": "mock", "model": "m2"},
        ],
        routes=[{"name": "only", "targets": ["primary", "secondary"]}],
    )
    result = await gateway.complete(ask("hello"), api_key="sk-test")

    assert result.decision.provider == "primary"
    assert [a["status"] for a in result.decision.attempts] == [503, 503, "ok"]


async def test_fails_over_to_next_target(gateway):
    rebuild(
        gateway,
        providers=[
            {"name": "primary", "type": "mock", "model": "m", "params": {"always_fail": True}},
            {"name": "secondary", "type": "mock", "model": "m2", "params": {"text": "rescued"}},
        ],
        routes=[{"name": "only", "targets": ["primary", "secondary"]}],
    )
    result = await gateway.complete(ask("hello"), api_key="sk-test")

    assert result.decision.provider == "secondary"
    assert result.response.text() == "rescued"
    assert {a["provider"] for a in result.decision.attempts} == {"primary", "secondary"}


async def test_non_retryable_error_skips_remaining_attempts(gateway):
    rebuild(
        gateway,
        providers=[
            {
                "name": "primary",
                "type": "mock",
                "model": "m",
                # 400 is not in the retryable set: one attempt, then fail over.
                "params": {"always_fail": True, "fail_status": 400},
            },
            {"name": "secondary", "type": "mock", "model": "m2"},
        ],
        routes=[{"name": "only", "targets": ["primary", "secondary"]}],
    )
    result = await gateway.complete(ask("hello"), api_key="sk-test")

    primary_attempts = [a for a in result.decision.attempts if a["provider"] == "primary"]
    assert len(primary_attempts) == 1
    assert result.decision.provider == "secondary"


async def test_all_targets_failed_reports_every_attempt(gateway):
    rebuild(
        gateway,
        providers=[
            {"name": "primary", "type": "mock", "model": "m", "params": {"always_fail": True}},
            {"name": "secondary", "type": "mock", "model": "m2", "params": {"always_fail": True}},
        ],
        routes=[
            {
                "name": "only",
                "targets": ["primary", "secondary"],
                "retries": {"max_attempts": 2, "base_delay_ms": 0, "jitter": False},
            }
        ],
    )
    with pytest.raises(AllTargetsFailedError) as exc:
        await gateway.complete(ask("hello"), api_key="sk-test")

    assert len(exc.value.attempts) == 4  # 2 targets x 2 attempts
    assert exc.value.to_payload()["error"]["type"] == "all_targets_failed"


async def test_open_breaker_is_skipped_without_calling_provider(gateway):
    rebuild(
        gateway,
        providers=[
            {"name": "primary", "type": "mock", "model": "m", "params": {"always_fail": True}},
            {"name": "secondary", "type": "mock", "model": "m2"},
        ],
        routes=[
            {
                "name": "only",
                "targets": ["primary", "secondary"],
                "retries": {"max_attempts": 1, "base_delay_ms": 0, "jitter": False},
                # Caching off: a cache hit would short-circuit the router and
                # the breaker would never see the second failure.
                "cache": {"enabled": False},
            }
        ],
    )
    for _ in range(2):  # breaker threshold is 2 in the fixture
        await gateway.complete(ask("hello"), api_key="sk-test")
    assert gateway.breaker.state("primary") is State.OPEN

    calls_before = gateway.registry.get("primary").calls
    result = await gateway.complete(ask("hello again"), api_key="sk-test")

    assert gateway.registry.get("primary").calls == calls_before  # never dialled
    assert result.decision.attempts[0]["status"] == "skipped"
    assert result.decision.provider == "secondary"


async def test_breaker_half_opens_after_cooldown_and_closes_on_success():
    breaker = CircuitBreaker(failure_threshold=2, reset_after_s=0.05)
    breaker.record_failure("p", "boom")
    breaker.record_failure("p", "boom")
    assert breaker.state("p") is State.OPEN
    assert breaker.allow("p") is False

    await asyncio.sleep(0.06)
    assert breaker.allow("p") is True          # one probe
    assert breaker.allow("p") is False         # and only one
    breaker.record_success("p")
    assert breaker.state("p") is State.CLOSED


async def test_half_open_failure_reopens_immediately():
    breaker = CircuitBreaker(failure_threshold=1, reset_after_s=0.01)
    breaker.record_failure("p")
    await asyncio.sleep(0.02)
    assert breaker.allow("p") is True
    breaker.record_failure("p")
    assert breaker.state("p") is State.OPEN


async def test_no_matching_route_raises(gateway):
    rebuild(
        gateway,
        routes=[{"name": "gpt-only", "match": {"model": "gpt-*"}, "targets": ["primary"]}],
    )
    with pytest.raises(NoRouteError):
        await gateway.complete(ask("hi", model="llama3"), api_key="sk-test")


async def test_weighted_strategy_stays_within_declared_targets(gateway):
    rebuild(
        gateway,
        providers=[
            {"name": "primary", "type": "mock", "model": "m", "weight": 5},
            {"name": "secondary", "type": "mock", "model": "m2", "weight": 1},
        ],
        routes=[{"name": "only", "targets": ["primary", "secondary"], "strategy": "weighted"}],
    )
    chosen = set()
    for i in range(40):
        result = await gateway.complete(ask(f"unique prompt {i}"), api_key="sk-test")
        chosen.add(result.decision.provider)
    assert chosen <= {"primary", "secondary"}
