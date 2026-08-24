"""Provider instantiation.

One shared `httpx.AsyncClient` is reused across every adapter so connection
pools survive between requests — reconnecting per call was measurably the
largest slice of overhead before this was hoisted out.
"""

from __future__ import annotations

import httpx

from ..errors import ConfigError
from ..router.rules import Policy, ProviderConfig
from .anthropic import AnthropicProvider
from .base import Provider
from .mock import MockProvider
from .ollama import OllamaProvider
from .openai import OpenAIProvider

PROVIDER_TYPES: dict[str, type[Provider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
    "mock": MockProvider,
}


def build_provider(config: ProviderConfig, client: httpx.AsyncClient) -> Provider:
    try:
        cls = PROVIDER_TYPES[config.type]
    except KeyError as exc:
        raise ConfigError(f"unknown provider type {config.type!r}") from exc
    return cls(config, client)


class ProviderRegistry:
    """Name -> live adapter, rebuilt whenever the policy is reloaded."""

    def __init__(self, policy: Policy, client: httpx.AsyncClient) -> None:
        self.client = client
        self._providers: dict[str, Provider] = {}
        self.reload(policy)

    def reload(self, policy: Policy) -> None:
        self._providers = {
            p.name: build_provider(p, self.client) for p in policy.providers
        }

    def get(self, name: str) -> Provider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise ConfigError(f"unknown provider {name!r}") from exc

    def names(self) -> list[str]:
        return list(self._providers)

    def __iter__(self):
        return iter(self._providers.values())
