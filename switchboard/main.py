"""Application factory."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import __version__
from .api import admin, chat
from .bootstrap import Runtime, build_runtime
from .config import Settings, get_settings
from .errors import RateLimitedError, SwitchboardError
from .logging_setup import configure_logging
from .router.rules import Policy

log = structlog.get_logger(__name__)
STATIC_DIR = Path(__file__).parent / "static"

DESCRIPTION = """
A provider-agnostic LLM gateway.

* **OpenAI-compatible** — point any existing client at `/v1`.
* **Declarative routing** — match on model, key tag, prompt size, or header;
  each route carries an ordered failover chain.
* **Semantic caching** — near-duplicate prompts are served from cache by
  embedding distance rather than exact string match.
* **Guardrails** — per-key token-bucket limits, daily budgets, circuit
  breakers, and exponential backoff with jitter.
"""


def create_app(
    settings: Settings | None = None,
    policy: Policy | None = None,
    runtime: Runtime | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.json_logs)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime or await build_runtime(settings, policy)
        try:
            yield
        finally:
            if runtime is None:  # only tear down what we created
                await app.state.runtime.aclose()

    app = FastAPI(
        title="Switchboard",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
    )

    app.include_router(chat.router)
    app.include_router(admin.router)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        structlog.contextvars.bind_contextvars(request_id=request_id, path=request.url.path)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()
        response.headers["x-request-id"] = request_id
        elapsed = (time.perf_counter() - started) * 1000
        if request.url.path.startswith("/v1"):
            log.info(
                "request.completed",
                request_id=request_id,
                status=response.status_code,
                route=response.headers.get("x-switchboard-route"),
                provider=response.headers.get("x-switchboard-provider"),
                cache=response.headers.get("x-switchboard-cache"),
                latency_ms=round(elapsed, 2),
            )
        return response

    @app.exception_handler(SwitchboardError)
    async def handle_switchboard_error(request: Request, exc: SwitchboardError):
        headers = {}
        if isinstance(exc, RateLimitedError):
            headers["retry-after"] = str(max(1, int(exc.retry_after)))
        log.warning("request.failed", code=exc.code, error=exc.message)
        return JSONResponse(
            status_code=exc.status_code, content=exc.to_payload(), headers=headers
        )

    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "name": "switchboard",
            "version": __version__,
            "docs": "/docs",
            "dashboard": "/dashboard" if settings.dashboard_enabled else None,
            "metrics": "/metrics" if settings.metrics_enabled else None,
        }

    if settings.dashboard_enabled:

        @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
        async def dashboard():
            return HTMLResponse((STATIC_DIR / "dashboard.html").read_text())

    return app


app = create_app  # uvicorn --factory switchboard.main:app
