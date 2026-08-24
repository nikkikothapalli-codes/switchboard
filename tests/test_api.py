from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

AUTH = {"Authorization": "Bearer sk-test"}


@pytest.fixture
def api(app):
    with TestClient(app) as client:
        yield client


def body(text: str, model: str = "gpt-4o", **extra) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        **extra,
    }


def test_chat_completion_is_openai_shaped(api):
    response = api.post("/v1/chat/completions", json=body("hello there"), headers=AUTH)
    assert response.status_code == 200

    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["usage"]["total_tokens"] > 0


def test_decision_headers_describe_the_route(api):
    response = api.post("/v1/chat/completions", json=body("hello there"), headers=AUTH)
    assert response.headers["x-switchboard-route"] == "premium"
    assert response.headers["x-switchboard-provider"] == "primary"
    assert response.headers["x-switchboard-cache"] == "miss"
    assert float(response.headers["x-switchboard-latency-ms"]) >= 0
    assert response.headers["x-request-id"]


def test_cache_hit_is_visible_in_headers(api):
    api.post("/v1/chat/completions", json=body("what is the deploy runbook?"), headers=AUTH)
    second = api.post(
        "/v1/chat/completions", json=body("What is the deploy runbook?  "), headers=AUTH
    )
    assert second.headers["x-switchboard-cache"] == "hit"
    assert float(second.headers["x-switchboard-similarity"]) > 0.9


def test_missing_key_is_401(api):
    response = api.post("/v1/chat/completions", json=body("hi"))
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"


def test_rate_limited_key_gets_429_with_retry_after(api):
    for i in range(2):
        api.post("/v1/chat/completions", json=body(f"job {i}", model="llama3"),
                 headers={"Authorization": "Bearer sk-batch"})
    response = api.post(
        "/v1/chat/completions",
        json=body("job 3", model="llama3"),
        headers={"Authorization": "Bearer sk-batch"},
    )
    assert response.status_code == 429
    assert "retry-after" in response.headers


def test_malformed_request_is_422(api):
    response = api.post("/v1/chat/completions", json={"model": "gpt-4o"}, headers=AUTH)
    assert response.status_code == 422


def test_streaming_emits_well_formed_sse(api):
    response = api.post(
        "/v1/chat/completions", json=body("stream this", stream=True), headers=AUTH
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    lines = [ln for ln in response.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    first = json.loads(lines[0][6:])
    assert first["object"] == "chat.completion.chunk"
    assembled = "".join(
        json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
        for ln in lines[:-1]
    )
    assert "stream this" in assembled


def test_models_endpoint_lists_providers(api):
    data = api.get("/v1/models").json()
    assert {m["id"] for m in data["data"]} == {"primary", "secondary", "fallback"}


def test_health_and_readiness(api):
    assert api.get("/healthz").json()["status"] == "ok"
    ready = api.get("/readyz").json()
    assert ready["status"] == "ok"
    assert ready["state_backend"] == "memory"


def test_metrics_exposes_prometheus_text(api):
    api.post("/v1/chat/completions", json=body("metric me"), headers=AUTH)
    text = api.get("/metrics").text
    assert "switchboard_requests_total" in text
    assert "switchboard_request_latency_seconds_bucket" in text


def test_admin_routes_reflects_policy(api):
    data = api.get("/admin/routes").json()
    assert [r["name"] for r in data["routes"]] == ["premium", "default"]
    assert data["routes"][0]["targets"] == ["primary", "secondary", "fallback"]


def test_admin_stats_summarises_traffic(api):
    api.post("/v1/chat/completions", json=body("stat me"), headers=AUTH)
    data = api.get("/admin/stats").json()
    assert data["summary"]["requests"] == 1
    assert data["recent"][0]["route"] == "premium"
    assert data["cache"]["enabled"] is True


def test_cache_can_be_cleared(api):
    api.post("/v1/chat/completions", json=body("clear me"), headers=AUTH)
    assert api.post("/admin/cache/clear").json()["status"] == "cleared"
    again = api.post("/v1/chat/completions", json=body("clear me"), headers=AUTH)
    assert again.headers["x-switchboard-cache"] == "miss"


def test_breakers_can_be_reset(api):
    assert api.post("/admin/breakers/reset").json()["status"] == "reset"


def test_dashboard_renders(api):
    response = api.get("/dashboard")
    assert response.status_code == 200
    assert "Switchboard" in response.text
    assert "/admin/stats" in response.text  # it polls the live endpoint


def test_root_advertises_surfaces(api):
    data = api.get("/").json()
    assert data["name"] == "switchboard"
    assert data["dashboard"] == "/dashboard"
