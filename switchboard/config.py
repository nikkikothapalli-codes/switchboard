"""Process-level settings (env), distinct from the routing policy (YAML).

The split is deliberate: anything an operator changes per-deploy (URLs, secrets,
ports) lives here; anything a *user* of the gateway changes to alter traffic
behaviour lives in routing.yaml and can be hot-reloaded without a restart.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SWITCHBOARD_", env_file=".env", extra="ignore"
    )

    # --- Server -----------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "info"
    json_logs: bool = True

    # --- Policy -----------------------------------------------------------
    config_path: Path = Path("routing.yaml")
    reload_token: str | None = None
    """If set, POST /admin/reload requires this bearer token."""

    # --- State ------------------------------------------------------------
    redis_url: str | None = "redis://localhost:6379/0"
    """Set to empty to run fully in-process (cache + limits become local)."""

    # --- Provider credentials --------------------------------------------
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_version: str = "2023-06-01"
    ollama_base_url: str = "http://localhost:11434"

    # --- Semantic cache ---------------------------------------------------
    cache_enabled: bool = True
    cache_ttl_s: int = 3600
    cache_similarity_threshold: float = 0.95
    cache_max_candidates: int = 512
    """Upper bound on vectors compared per lookup, per (model, namespace)."""
    embedding_backend: str = "auto"
    """auto | openai | hashing. `auto` uses OpenAI when a key is present."""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 512

    # --- Reliability ------------------------------------------------------
    request_timeout_s: float = 60.0
    max_attempts: int = 3
    backoff_base_ms: int = 200
    backoff_max_ms: int = 5000
    breaker_failure_threshold: int = 5
    breaker_reset_after_s: float = 30.0

    metrics_enabled: bool = True
    dashboard_enabled: bool = True

    # Rolling window the live dashboard reads from.
    stats_window: int = Field(default=500, ge=50, le=10_000)


@lru_cache
def get_settings() -> Settings:
    return Settings()
