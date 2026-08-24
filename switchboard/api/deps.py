from __future__ import annotations

from fastapi import Request

from ..bootstrap import Runtime
from ..router.engine import Gateway


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def get_gateway(request: Request) -> Gateway:
    return request.app.state.runtime.gateway


def bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return request.headers.get("x-api-key")
