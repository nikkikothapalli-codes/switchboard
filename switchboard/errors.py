"""Error taxonomy.

The router only retries or fails over on errors it can classify as transient.
Anything else (a malformed request, an auth failure on the *caller's* key) is
surfaced immediately so a client does not pay latency for a doomed retry.
"""

from __future__ import annotations


class SwitchboardError(Exception):
    """Base class for every error raised inside the gateway."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider

    def to_payload(self) -> dict:
        return {
            "error": {
                "type": self.code,
                "message": self.message,
                "provider": self.provider,
            }
        }


class ConfigError(SwitchboardError):
    code = "config_error"


class AuthError(SwitchboardError):
    status_code = 401
    code = "authentication_error"


class RateLimitedError(SwitchboardError):
    """The *caller* exceeded their own quota. Never retried."""

    status_code = 429
    code = "rate_limit_exceeded"

    def __init__(self, message: str, *, retry_after: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class NoRouteError(SwitchboardError):
    status_code = 404
    code = "no_route"


class ProviderError(SwitchboardError):
    """A provider call failed. `retryable` drives backoff and failover."""

    status_code = 502
    code = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message, provider=provider)
        self.status = status
        self.retryable = retryable


class ProviderTimeout(ProviderError):
    code = "provider_timeout"
    status_code = 504

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message, provider=provider, retryable=True)


class AllTargetsFailedError(SwitchboardError):
    """Every target in the route's chain was exhausted."""

    status_code = 503
    code = "all_targets_failed"

    def __init__(self, message: str, attempts: list[dict]) -> None:
        super().__init__(message)
        self.attempts = attempts

    def to_payload(self) -> dict:
        payload = super().to_payload()
        payload["error"]["attempts"] = self.attempts
        return payload
