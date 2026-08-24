"""OpenAI-compatible inference surface.

Point any OpenAI client at the gateway's base URL and it works unchanged:

    client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-demo-team")

Every response carries `x-switchboard-*` headers describing what the router
actually did, which is what makes a failover or a cache hit debuggable after
the fact instead of invisible.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from ..schemas import ChatRequest, ChatResponse, RouteDecision
from .deps import bearer_token, get_gateway

router = APIRouter(prefix="/v1", tags=["inference"])


@router.post("/chat/completions")
async def chat_completions(
    body: ChatRequest,
    request: Request,
    response: Response,
    gateway=Depends(get_gateway),
):
    result = await gateway.complete(
        body,
        api_key=bearer_token(request),
        headers=dict(request.headers),
    )
    if body.stream:
        return StreamingResponse(
            _sse(result.response, result.decision),
            media_type="text/event-stream",
            headers={**_decision_headers(result.decision), "cache-control": "no-cache"},
        )
    for header, value in _decision_headers(result.decision).items():
        response.headers[header] = value
    return result.response


@router.get("/models")
async def list_models(gateway=Depends(get_gateway)):
    """Advertise the *route-facing* model globs plus concrete backing models."""
    data = []
    for provider in gateway.policy.providers:
        data.append(
            {
                "id": provider.name,
                "object": "model",
                "owned_by": provider.type,
                "backing_model": provider.model,
            }
        )
    return {"object": "list", "data": data}


def _decision_headers(decision: RouteDecision) -> dict[str, str]:
    headers = {
        "x-switchboard-route": decision.route,
        "x-switchboard-provider": decision.provider,
        "x-switchboard-cache": decision.cache,
        "x-switchboard-latency-ms": f"{decision.latency_ms:.1f}",
        "x-switchboard-cost-usd": f"{decision.cost_usd:.6f}",
        "x-switchboard-attempts": str(len(decision.attempts) or 1),
    }
    if decision.similarity is not None:
        headers["x-switchboard-similarity"] = f"{decision.similarity:.4f}"
    failed = [a["provider"] for a in decision.attempts if a.get("status") != "ok"]
    if failed:
        headers["x-switchboard-failover-from"] = ",".join(dict.fromkeys(failed))
    return headers


async def _sse(response: ChatResponse, decision: RouteDecision):
    """Emulated streaming.

    The gateway resolves a completion fully before it can cache it or decide
    whether to fail over, so upstream streams are not proxied token-by-token.
    Clients that ask for `stream: true` still get a well-formed SSE sequence —
    it just arrives in one burst. Real passthrough streaming is the next thing
    on this file's roadmap; it needs the cache write to move to a tee.
    """
    text = response.text()
    base = {
        "id": response.id,
        "object": "chat.completion.chunk",
        "created": response.created,
        "model": response.model,
        "system_fingerprint": f"switchboard-{decision.provider}",
    }
    first = {
        **base,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(first)}\n\n"

    # Fixed-size slices: enough to let incremental renderers behave normally.
    step = 40
    for i in range(0, len(text), step):
        chunk = {
            **base,
            "choices": [
                {"index": 0, "delta": {"content": text[i : i + step]}, "finish_reason": None}
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    final = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"
