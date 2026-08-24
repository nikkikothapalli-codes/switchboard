"""Routing policy, circuit breaker, and the request engine.

`Gateway` is exported lazily: it depends on the provider adapters, which in
turn import the rule models from this package. Importing it eagerly here would
close that loop at module-import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .breaker import CircuitBreaker, State
from .rules import (
    ApiKeyConfig,
    CachePolicy,
    MatchSpec,
    Policy,
    ProviderConfig,
    RetryPolicy,
    RouteConfig,
    load_policy,
)

if TYPE_CHECKING:
    from .engine import Gateway

__all__ = [
    "ApiKeyConfig",
    "CachePolicy",
    "CircuitBreaker",
    "Gateway",
    "MatchSpec",
    "Policy",
    "ProviderConfig",
    "RetryPolicy",
    "RouteConfig",
    "State",
    "load_policy",
]


def __getattr__(name: str) -> Any:
    if name == "Gateway":
        from .engine import Gateway as _Gateway

        return _Gateway
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
