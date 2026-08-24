"""Instrumentation.

Two consumers, one write path:
  * Prometheus collectors, scraped at /metrics for long-term dashboards.
  * A bounded in-process ring buffer, read by /admin/stats to render the live
    dashboard without requiring anyone to stand up Prometheus first.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "switchboard_requests_total",
    "Requests handled, by route and outcome.",
    ["route", "outcome"],
    registry=REGISTRY,
)
PROVIDER_CALLS = Counter(
    "switchboard_provider_calls_total",
    "Upstream calls attempted, by provider and outcome.",
    ["provider", "outcome"],
    registry=REGISTRY,
)
LATENCY = Histogram(
    "switchboard_request_latency_seconds",
    "End-to-end latency as seen by the caller.",
    ["route", "provider", "cache"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
    registry=REGISTRY,
)
TOKENS = Counter(
    "switchboard_tokens_total",
    "Tokens billed upstream, by provider and direction.",
    ["provider", "direction"],
    registry=REGISTRY,
)
COST = Counter(
    "switchboard_cost_usd_total",
    "Estimated spend in USD, by provider.",
    ["provider"],
    registry=REGISTRY,
)
COST_SAVED = Counter(
    "switchboard_cost_saved_usd_total",
    "Spend avoided by serving from the semantic cache.",
    ["route"],
    registry=REGISTRY,
)
CACHE_EVENTS = Counter(
    "switchboard_cache_events_total",
    "Semantic cache outcomes.",
    ["namespace", "event"],
    registry=REGISTRY,
)
CACHE_SIMILARITY = Histogram(
    "switchboard_cache_similarity",
    "Cosine similarity of the best cache candidate at lookup time.",
    buckets=(0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 1.0),
    registry=REGISTRY,
)
RATE_LIMITED = Counter(
    "switchboard_rate_limited_total",
    "Requests rejected by per-key limits.",
    ["key"],
    registry=REGISTRY,
)
BREAKER_STATE = Gauge(
    "switchboard_breaker_open",
    "1 when a provider's circuit breaker is open.",
    ["provider"],
    registry=REGISTRY,
)


@dataclass
class RequestRecord:
    ts: float
    route: str
    provider: str
    model: str
    status: str
    cache: str
    latency_ms: float
    cost_usd: float
    saved_usd: float
    prompt_tokens: int
    completion_tokens: int
    key: str = "anonymous"
    attempts: list[dict] = field(default_factory=list)


class StatsBuffer:
    """Thread-safe ring buffer of recent requests, for the live dashboard."""

    def __init__(self, maxlen: int = 500) -> None:
        self._records: deque[RequestRecord] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.started_at = time.time()

    def add(self, record: RequestRecord) -> None:
        with self._lock:
            self._records.append(record)

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [asdict(r) for r in list(self._records)[-limit:]][::-1]

    def summary(self) -> dict:
        with self._lock:
            records = list(self._records)
        if not records:
            return {
                "requests": 0,
                "uptime_s": round(time.time() - self.started_at, 1),
                "cache_hit_rate": 0.0,
                "error_rate": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "cost_usd": 0.0,
                "cost_saved_usd": 0.0,
                "tokens": 0,
                "by_provider": {},
                "by_route": {},
            }

        latencies = sorted(r.latency_ms for r in records)
        hits = sum(1 for r in records if r.cache == "hit")
        errors = sum(1 for r in records if r.status != "ok")
        cacheable = [r for r in records if r.cache in ("hit", "miss")]

        by_provider: dict[str, dict] = {}
        for r in records:
            entry = by_provider.setdefault(
                r.provider, {"requests": 0, "errors": 0, "cost_usd": 0.0, "latency_ms": 0.0}
            )
            entry["requests"] += 1
            entry["errors"] += int(r.status != "ok")
            entry["cost_usd"] += r.cost_usd
            entry["latency_ms"] += r.latency_ms
        for entry in by_provider.values():
            entry["avg_latency_ms"] = round(entry.pop("latency_ms") / entry["requests"], 1)
            entry["cost_usd"] = round(entry["cost_usd"], 6)

        by_route: dict[str, int] = {}
        for r in records:
            by_route[r.route] = by_route.get(r.route, 0) + 1

        return {
            "requests": len(records),
            "window": len(records),
            "uptime_s": round(time.time() - self.started_at, 1),
            "cache_hit_rate": round(hits / len(cacheable), 4) if cacheable else 0.0,
            "error_rate": round(errors / len(records), 4),
            "p50_latency_ms": round(_percentile(latencies, 0.50), 1),
            "p95_latency_ms": round(_percentile(latencies, 0.95), 1),
            "cost_usd": round(sum(r.cost_usd for r in records), 6),
            "cost_saved_usd": round(sum(r.saved_usd for r in records), 6),
            "tokens": sum(r.prompt_tokens + r.completion_tokens for r in records),
            "by_provider": by_provider,
            "by_route": by_route,
        }


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(round(q * (len(sorted_values) - 1))))
    return sorted_values[idx]


def render_prometheus() -> bytes:
    return generate_latest(REGISTRY)
