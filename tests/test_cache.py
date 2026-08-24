from __future__ import annotations

import numpy as np
import pytest

from switchboard.cache.embeddings import HashingEmbedder, cosine
from switchboard.cache.semantic import SemanticCache
from switchboard.cache.store import CacheEntry, InMemoryVectorStore, stack
from switchboard.router.rules import CachePolicy

from .conftest import ask

# --- embedder behaviour ----------------------------------------------------

def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(dim=256)
    a = embedder.embed_sync("How do I rotate the billing API keys?")
    b = embedder.embed_sync("How do I rotate the billing API keys?")
    assert np.allclose(a, b)
    assert pytest.approx(1.0, abs=1e-5) == float(np.linalg.norm(a))


def test_near_duplicates_score_above_unrelated_text():
    embedder = HashingEmbedder(dim=512)
    base = embedder.embed_sync("How do I rotate the billing API keys?")
    variant = embedder.embed_sync("how do i rotate the billing api keys??")
    unrelated = embedder.embed_sync("What is the office parking policy for contractors?")

    assert cosine(base, variant) > 0.9
    assert cosine(base, unrelated) < 0.5


def test_empty_text_embeds_to_zero_vector_without_dividing_by_zero():
    assert not np.any(HashingEmbedder(dim=64).embed_sync(""))


def test_stack_zeroes_entries_of_mismatched_dimension():
    entries = [
        CacheEntry(id="a", vector=np.ones(4, dtype=np.float32), payload={}, created_at=0),
        CacheEntry(id="b", vector=np.ones(8, dtype=np.float32), payload={}, created_at=0),
    ]
    matrix = stack(entries, 4)
    assert matrix.shape == (2, 4)
    assert matrix[1].sum() == 0  # stale dimensionality is ignored, not fatal


# --- cache semantics -------------------------------------------------------

async def test_near_duplicate_prompt_is_served_from_cache(gateway):
    first = await gateway.complete(ask("How do I rotate the billing API keys?"), api_key="sk-test")
    assert first.decision.cache == "miss"

    second = await gateway.complete(
        ask("  how do i rotate the billing API keys?  "), api_key="sk-test"
    )
    assert second.decision.cache == "hit"
    assert second.decision.similarity >= 0.9
    assert second.response.text() == first.response.text()
    assert second.decision.cost_usd == 0.0


async def test_unrelated_prompt_misses(gateway):
    await gateway.complete(ask("How do I rotate the billing API keys?"), api_key="sk-test")
    result = await gateway.complete(
        ask("Who owns the data ingestion pipeline this quarter?"), api_key="sk-test"
    )
    assert result.decision.cache == "miss"


async def test_temperature_partitions_the_cache(gateway):
    await gateway.complete(ask("summarise the runbook"), api_key="sk-test")
    hot = ask("summarise the runbook")
    hot.temperature = 0.9
    result = await gateway.complete(hot, api_key="sk-test")
    # Different sampling settings must never read each other's entries.
    assert result.decision.cache == "miss"


async def test_disabled_cache_route_bypasses(gateway):
    result = await gateway.complete(ask("anything", model="llama3"), api_key="sk-test")
    assert result.decision.route == "default"
    assert result.decision.cache == "bypass"


async def test_threshold_is_respected():
    from switchboard.schemas import ChatResponse

    cache = SemanticCache(InMemoryVectorStore(), HashingEmbedder(dim=512))
    policy = CachePolicy(enabled=True, threshold=0.999, ttl_s=60)
    request = ask("What is the retention policy for support transcripts?")
    namespace = SemanticCache.namespace(request, policy, "r")

    response = ChatResponse(
        id="x", created=0, model="m",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "90 days."}}],
    )
    await cache.store_response(request, response, policy, namespace)

    near = ask("What is the retention policy for support transcripts in the EU?")
    lookup = await cache.lookup(near, policy, namespace)
    assert lookup.hit is False           # close, but below a 0.999 threshold
    assert lookup.similarity > 0.8       # ...and the near-miss is still reported

    exact = await cache.lookup(request, policy, namespace)
    assert exact.hit is True


async def test_empty_completions_are_not_cached():
    from switchboard.schemas import ChatResponse

    cache = SemanticCache(InMemoryVectorStore(), HashingEmbedder(dim=128))
    policy = CachePolicy()
    request = ask("hello")
    stored = await cache.store_response(
        request,
        ChatResponse(
            id="x", created=0, model="m",
            choices=[{"index": 0, "message": {"role": "assistant", "content": "   "}}],
        ),
        policy,
        "ns",
    )
    assert stored is False


async def test_streaming_requests_bypass_the_cache():
    cache = SemanticCache(InMemoryVectorStore(), HashingEmbedder(dim=128))
    request = ask("hello")
    request.stream = True
    lookup = await cache.lookup(request, CachePolicy(), "ns")
    assert lookup.hit is False


async def test_ttl_expiry_evicts_entries(monkeypatch):
    import switchboard.cache.store as store_mod

    store = InMemoryVectorStore()
    entry = CacheEntry(
        id="a", vector=np.ones(4, dtype=np.float32), payload={}, created_at=0.0
    )
    await store.add("ns", entry, ttl_s=1)
    assert len(await store.candidates("ns", 10)) == 1

    real_time = store_mod.time.time
    monkeypatch.setattr(store_mod.time, "time", lambda: real_time() + 5)
    assert await store.candidates("ns", 10) == []


async def test_namespace_scoping_by_key():
    policy = CachePolicy(scope_by_key=True)
    request = ask("hello")
    assert SemanticCache.namespace(request, policy, "r", "team-a") != SemanticCache.namespace(
        request, policy, "r", "team-b"
    )


async def test_cache_hit_records_avoided_spend(gateway):
    await gateway.complete(ask("a question about deploys"), api_key="sk-test")
    await gateway.complete(ask("a question about deploys!"), api_key="sk-test")
    summary = gateway.stats.summary()
    assert summary["cost_saved_usd"] > 0
    assert summary["cache_hit_rate"] == 0.5
