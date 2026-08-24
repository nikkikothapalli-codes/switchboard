"""Operational surface: health, metrics, policy reload, live stats."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ..config import get_settings
from ..metrics import render_prometheus
from ..router.rules import load_policy
from .deps import bearer_token, get_gateway, get_runtime

router = APIRouter(tags=["admin"])


@router.get("/healthz")
async def healthz():
    """Liveness. Deliberately does not touch providers or Redis."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(runtime=Depends(get_runtime)):
    gateway = runtime.gateway
    breakers = gateway.breaker.snapshot()
    open_providers = [n for n, s in breakers.items() if s["state"] == "open"]
    # Ready as long as at least one target of every route can still be tried.
    unusable = [
        route.name
        for route in gateway.policy.routes
        if all(t in open_providers for t in route.targets)
    ]
    return {
        "status": "degraded" if unusable else "ok",
        "state_backend": runtime.backend,
        "open_breakers": open_providers,
        "routes_without_targets": unusable,
    }


@router.get("/metrics")
async def metrics():
    if not get_settings().metrics_enabled:
        raise HTTPException(status_code=404, detail="metrics disabled")
    return Response(content=render_prometheus(), media_type="text/plain; version=0.0.4")


@router.get("/admin/routes")
async def routes(gateway=Depends(get_gateway)):
    policy = gateway.policy
    return {
        "version": policy.version,
        "routes": [
            {
                "name": r.name,
                "match": r.match.model_dump(exclude_none=True),
                "targets": r.targets,
                "strategy": r.strategy,
                "cache": (r.cache or policy.default_cache()).model_dump(),
                "retries": (r.retries or policy.default_retries()).model_dump(),
            }
            for r in policy.routes
        ],
        "providers": [
            {
                "name": p.name,
                "type": p.type,
                "model": p.model,
                "weight": p.weight,
                "cost_per_1k_input": p.cost_per_1k_input,
                "cost_per_1k_output": p.cost_per_1k_output,
            }
            for p in policy.providers
        ],
    }


@router.get("/admin/stats")
async def stats(limit: int = 25, runtime=Depends(get_runtime)):
    gateway = runtime.gateway
    return {
        "summary": gateway.stats.summary(),
        "cache": gateway.cache.stats(),
        "breakers": gateway.breaker.snapshot(),
        "budgets": gateway.budgets.snapshot(),
        "state_backend": runtime.backend,
        "recent": gateway.stats.recent(limit),
    }


@router.post("/admin/reload")
async def reload_policy(request: Request, runtime=Depends(get_runtime)):
    """Hot-reload routing.yaml.

    Guarded by SWITCHBOARD_RELOAD_TOKEN when set. The new policy is validated
    before it is swapped in, so a typo leaves the running config untouched.
    """
    settings = runtime.settings
    if settings.reload_token and bearer_token(request) != settings.reload_token:
        raise HTTPException(status_code=403, detail="invalid reload token")
    policy = load_policy(settings.config_path)
    runtime.gateway.reload(policy)
    return {
        "status": "reloaded",
        "routes": [r.name for r in policy.routes],
        "providers": [p.name for p in policy.providers],
    }


@router.post("/admin/cache/clear")
async def clear_cache(namespace: str | None = None, gateway=Depends(get_gateway)):
    removed = await gateway.cache.clear(namespace)
    return {"status": "cleared", "namespace": namespace or "*", "entries_removed": removed}


@router.post("/admin/breakers/reset")
async def reset_breakers(provider: str | None = None, gateway=Depends(get_gateway)):
    gateway.breaker.reset(provider)
    return {"status": "reset", "provider": provider or "*"}


@router.get("/admin/providers/health")
async def provider_health(runtime=Depends(get_runtime)):
    """Probe every provider. Slow by design; not on the readiness path."""
    results = {}
    for provider in runtime.gateway.registry:
        results[provider.name] = {
            "type": provider.type,
            "model": provider.config.model,
            "reachable": await provider.health(),
            "breaker": runtime.gateway.breaker.state(provider.name).value,
        }
    return results
