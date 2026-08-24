"""Declarative routing policy.

A policy file is a list of `providers` (where traffic can go), `api_keys` (who
may send it and under what quota), and `routes` (ordered match -> target chain).
Matching is first-match-wins, top to bottom, so a policy reads like a firewall
rule set: put the specific rules first and a catch-all last.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..errors import ConfigError
from ..schemas import ChatRequest

ProviderType = Literal["openai", "anthropic", "ollama", "mock"]


class RetryPolicy(BaseModel):
    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_ms: int = Field(default=200, ge=0)
    max_delay_ms: int = Field(default=5_000, ge=0)
    jitter: bool = True


class CachePolicy(BaseModel):
    enabled: bool = True
    threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    """Cosine similarity a candidate must clear to count as a near-duplicate."""
    ttl_s: int = Field(default=3600, ge=0)
    namespace: str | None = None
    """Cache partition. Defaults to the route name; set it explicitly to share
    a cache across routes, or per-tenant to keep them isolated."""
    scope_by_key: bool = False


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: ProviderType
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float | None = None
    weight: int = Field(default=1, ge=0)
    """Relative weight when a route lists several primaries (see `strategy`)."""
    headers: dict[str, str] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    """Extra body params merged into every upstream call (e.g. reasoning effort)."""
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0


class MatchSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | list[str] | None = None
    """Glob(s) matched against the requested model name."""
    key_tags: list[str] | None = None
    """Route only requests whose API key carries *any* of these tags."""
    max_prompt_tokens: int | None = None
    min_prompt_tokens: int | None = None
    header: dict[str, str] | None = None
    """Exact header matches, e.g. {"x-tenant": "acme"}."""
    stream: bool | None = None

    def matches(
        self, request: ChatRequest, *, key_tags: list[str], headers: dict[str, str]
    ) -> bool:
        if self.model is not None:
            patterns = [self.model] if isinstance(self.model, str) else self.model
            if not any(fnmatch.fnmatch(request.model, p) for p in patterns):
                return False
        if self.key_tags is not None and not set(self.key_tags) & set(key_tags):
            return False
        if self.stream is not None and self.stream != request.stream:
            return False
        if self.max_prompt_tokens is not None or self.min_prompt_tokens is not None:
            est = request.estimated_prompt_tokens()
            if self.max_prompt_tokens is not None and est > self.max_prompt_tokens:
                return False
            if self.min_prompt_tokens is not None and est < self.min_prompt_tokens:
                return False
        if self.header:
            lowered = {k.lower(): v for k, v in headers.items()}
            for k, v in self.header.items():
                if lowered.get(k.lower()) != v:
                    return False
        return True


class RouteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    match: MatchSpec = Field(default_factory=MatchSpec)
    targets: list[str] = Field(min_length=1)
    """Ordered failover chain of provider names. Index 0 is the primary."""
    strategy: Literal["failover", "weighted"] = "failover"
    """`weighted` shuffles the chain by provider weight before the first try;
    failover order is still honoured for the remaining targets."""
    cache: CachePolicy | None = None
    retries: RetryPolicy | None = None
    timeout_s: float | None = None


class ApiKeyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    """Literal key, or `env:VAR_NAME` to read it from the environment."""
    name: str = "unnamed"
    tags: list[str] = Field(default_factory=list)
    rpm: int | None = None
    """Requests per minute. None means unlimited."""
    burst: int | None = None
    daily_budget_usd: float | None = None


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    defaults: dict[str, Any] = Field(default_factory=dict)
    providers: list[ProviderConfig]
    routes: list[RouteConfig]
    api_keys: list[ApiKeyConfig] = Field(default_factory=list)
    require_auth: bool = True

    @model_validator(mode="after")
    def _check_targets(self) -> Policy:
        known = {p.name for p in self.providers}
        if len(known) != len(self.providers):
            raise ValueError("provider names must be unique")
        for route in self.routes:
            missing = [t for t in route.targets if t not in known]
            if missing:
                raise ValueError(
                    f"route {route.name!r} targets unknown provider(s): {missing}"
                )
        if len({r.name for r in self.routes}) != len(self.routes):
            raise ValueError("route names must be unique")
        return self

    # -- lookups -----------------------------------------------------------

    def provider(self, name: str) -> ProviderConfig:
        for p in self.providers:
            if p.name == name:
                return p
        raise ConfigError(f"unknown provider {name!r}")

    def select(
        self, request: ChatRequest, *, key_tags: list[str], headers: dict[str, str]
    ) -> RouteConfig | None:
        for route in self.routes:
            if route.match.matches(request, key_tags=key_tags, headers=headers):
                return route
        return None

    def default_retries(self) -> RetryPolicy:
        return RetryPolicy(**self.defaults.get("retries", {}))

    def default_cache(self) -> CachePolicy:
        return CachePolicy(**self.defaults.get("cache", {}))

    def default_timeout(self) -> float | None:
        value = self.defaults.get("timeout_s")
        return float(value) if value is not None else None


def load_policy(path: str | Path) -> Policy:
    """Parse and validate a policy file, raising ConfigError with context."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"policy file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - message passthrough
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    try:
        return Policy.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"invalid policy in {path}: {exc}") from exc
