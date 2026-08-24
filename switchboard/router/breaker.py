"""Per-provider circuit breaker.

Retrying into a provider that is comprehensively down wastes the caller's
latency budget and, on metered APIs, their money. After N consecutive failures
the breaker opens and the router skips straight to the next target; after a
cooldown one probe request is allowed through (half-open) to decide whether to
close it again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum

from ..metrics import BREAKER_STATE


class State(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _Circuit:
    failures: int = 0
    opened_at: float = 0.0
    state: State = State.CLOSED
    probing: bool = False
    last_error: str = ""
    total_failures: int = 0
    total_successes: int = 0


@dataclass
class CircuitBreaker:
    failure_threshold: int = 5
    reset_after_s: float = 30.0
    _circuits: dict[str, _Circuit] = field(default_factory=dict)

    def _circuit(self, provider: str) -> _Circuit:
        return self._circuits.setdefault(provider, _Circuit())

    def allow(self, provider: str, *, now: float | None = None) -> bool:
        """True if a call may be attempted right now."""
        now = now if now is not None else time.time()
        c = self._circuit(provider)
        if c.state is State.CLOSED:
            return True
        if c.state is State.OPEN:
            if now - c.opened_at >= self.reset_after_s:
                c.state = State.HALF_OPEN
                c.probing = False
            else:
                return False
        # HALF_OPEN: let exactly one probe through at a time.
        if c.probing:
            return False
        c.probing = True
        return True

    def record_success(self, provider: str) -> None:
        c = self._circuit(provider)
        c.failures = 0
        c.probing = False
        c.total_successes += 1
        if c.state is not State.CLOSED:
            c.state = State.CLOSED
            BREAKER_STATE.labels(provider=provider).set(0)

    def record_failure(self, provider: str, error: str = "", *, now: float | None = None) -> None:
        now = now if now is not None else time.time()
        c = self._circuit(provider)
        c.failures += 1
        c.total_failures += 1
        c.last_error = error[:200]
        c.probing = False
        if c.state is State.HALF_OPEN or c.failures >= self.failure_threshold:
            c.state = State.OPEN
            c.opened_at = now
            BREAKER_STATE.labels(provider=provider).set(1)

    def state(self, provider: str) -> State:
        return self._circuit(provider).state

    def snapshot(self) -> dict[str, dict]:
        now = time.time()
        out = {}
        for name, c in self._circuits.items():
            out[name] = {
                "state": c.state.value,
                "consecutive_failures": c.failures,
                "total_failures": c.total_failures,
                "total_successes": c.total_successes,
                "last_error": c.last_error,
                "reopens_in_s": (
                    round(max(0.0, self.reset_after_s - (now - c.opened_at)), 1)
                    if c.state is State.OPEN
                    else 0.0
                ),
            }
        return out

    def reset(self, provider: str | None = None) -> None:
        if provider is None:
            self._circuits.clear()
            return
        self._circuits.pop(provider, None)
        BREAKER_STATE.labels(provider=provider).set(0)
