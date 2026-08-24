"""Semantic response cache.

An exact-match cache on LLM traffic barely fires: real callers vary whitespace,
punctuation, and phrasing between otherwise identical questions. This cache
compares the *embedding* of the incoming prompt against recent entries in the
same namespace and serves a stored response when the best candidate clears a
tunable cosine threshold.

Correctness guards, because a wrong hit is worse than a miss:
  * Sampling parameters are part of the namespace key. A request at
    temperature 0.9 never reads an entry stored at temperature 0.
  * Only successful, non-empty, non-streaming responses are stored.
  * The threshold is per-route. Support-style FAQ traffic tolerates 0.92;
    anything doing code generation should sit at 0.98 or be turned off.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..metrics import CACHE_EVENTS, CACHE_SIMILARITY
from ..schemas import ChatRequest, ChatResponse
from .embeddings import Embedder
from .store import CacheEntry, VectorStore, stack

if TYPE_CHECKING:  # `router` imports this module, so keep the edge type-only
    from ..router.rules import CachePolicy


@dataclass
class CacheLookup:
    hit: bool
    response: ChatResponse | None = None
    similarity: float | None = None
    entry_id: str | None = None
    namespace: str = ""


class SemanticCache:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        max_candidates: int = 512,
        enabled: bool = True,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.max_candidates = max_candidates
        self.enabled = enabled
        self.lookups = 0
        self.hits = 0

    # -- namespacing -------------------------------------------------------

    @staticmethod
    def namespace(
        request: ChatRequest, policy: CachePolicy, route_name: str, key_id: str = ""
    ) -> str:
        base = policy.namespace or route_name
        # Sampling settings change the distribution of valid answers, so they
        # partition the cache rather than being ignored at lookup time.
        signature = hashlib.blake2b(
            "|".join(
                [
                    request.model,
                    str(request.temperature),
                    str(request.top_p),
                    str(request.max_tokens),
                    str(request.stop),
                    key_id if policy.scope_by_key else "",
                ]
            ).encode(),
            digest_size=6,
        ).hexdigest()
        return f"{base}:{signature}"

    # -- read/write --------------------------------------------------------

    async def lookup(
        self, request: ChatRequest, policy: CachePolicy, namespace: str
    ) -> CacheLookup:
        if not (self.enabled and policy.enabled) or request.stream:
            return CacheLookup(hit=False, namespace=namespace)

        self.lookups += 1
        vector = await self.embedder.embed(request.prompt_text())
        entries = await self.store.candidates(namespace, self.max_candidates)
        if not entries:
            CACHE_EVENTS.labels(namespace=namespace, event="miss").inc()
            return CacheLookup(hit=False, similarity=None, namespace=namespace)

        matrix = stack(entries, vector.shape[0])
        scores = matrix @ vector
        best_idx = int(np.argmax(scores))
        best = float(scores[best_idx])
        CACHE_SIMILARITY.observe(max(0.0, best))

        if best >= policy.threshold:
            self.hits += 1
            CACHE_EVENTS.labels(namespace=namespace, event="hit").inc()
            entry = entries[best_idx]
            response = ChatResponse.model_validate(entry.payload)
            return CacheLookup(
                hit=True,
                response=response,
                similarity=round(best, 4),
                entry_id=entry.id,
                namespace=namespace,
            )

        CACHE_EVENTS.labels(namespace=namespace, event="miss").inc()
        return CacheLookup(hit=False, similarity=round(best, 4), namespace=namespace)

    async def store_response(
        self,
        request: ChatRequest,
        response: ChatResponse,
        policy: CachePolicy,
        namespace: str,
    ) -> bool:
        if not (self.enabled and policy.enabled) or request.stream:
            return False
        if not response.text().strip():
            return False  # never cache an empty completion
        vector = await self.embedder.embed(request.prompt_text())
        entry = CacheEntry(
            id=uuid.uuid4().hex,
            vector=vector,
            payload=response.model_dump(),
            created_at=time.time(),
        )
        await self.store.add(namespace, entry, policy.ttl_s)
        CACHE_EVENTS.labels(namespace=namespace, event="store").inc()
        return True

    async def clear(self, namespace: str | None = None) -> int:
        return await self.store.clear(namespace)

    @property
    def hit_rate(self) -> float:
        return round(self.hits / self.lookups, 4) if self.lookups else 0.0

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "lookups": self.lookups,
            "hits": self.hits,
            "hit_rate": self.hit_rate,
            "max_candidates": self.max_candidates,
        }
