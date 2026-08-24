"""Vector storage behind the semantic cache.

Deliberately not a vector database. A cache namespace holds at most
`max_candidates` recent entries, so an exact brute-force cosine scan over a
contiguous float32 matrix is both faster than an ANN index at this size and
free of an extra service to operate. Redis holds the entries so the cache
survives restarts and is shared across gateway replicas; an in-process store
is used when Redis is not configured (tests, single-node dev).

Layout in Redis:
    sb:c:{ns}:{id}   -> JSON entry (vector base64-packed float32) with TTL
    sb:cx:{ns}       -> sorted set of ids scored by insertion time (the index)
"""

from __future__ import annotations

import abc
import base64
import json
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class CacheEntry:
    id: str
    vector: np.ndarray
    payload: dict
    created_at: float

    def to_json(self) -> str:
        return json.dumps(
            {
                "id": self.id,
                "v": base64.b64encode(self.vector.astype(np.float32).tobytes()).decode(),
                "p": self.payload,
                "t": self.created_at,
            }
        )

    @staticmethod
    def from_json(raw: str | bytes) -> CacheEntry:
        data = json.loads(raw)
        vector = np.frombuffer(base64.b64decode(data["v"]), dtype=np.float32)
        return CacheEntry(id=data["id"], vector=vector, payload=data["p"], created_at=data["t"])


class VectorStore(abc.ABC):
    @abc.abstractmethod
    async def add(self, namespace: str, entry: CacheEntry, ttl_s: int) -> None: ...

    @abc.abstractmethod
    async def candidates(self, namespace: str, limit: int) -> list[CacheEntry]: ...

    @abc.abstractmethod
    async def clear(self, namespace: str | None = None) -> int: ...

    async def size(self, namespace: str) -> int:
        return len(await self.candidates(namespace, 10_000))

    async def close(self) -> None:  # pragma: no cover - trivial
        return None


class InMemoryVectorStore(VectorStore):
    def __init__(self, max_per_namespace: int = 512) -> None:
        self.max_per_namespace = max_per_namespace
        self._data: dict[str, list[tuple[float, CacheEntry]]] = {}

    async def add(self, namespace: str, entry: CacheEntry, ttl_s: int) -> None:
        bucket = self._data.setdefault(namespace, [])
        expires = time.time() + ttl_s if ttl_s else float("inf")
        bucket.append((expires, entry))
        if len(bucket) > self.max_per_namespace:
            del bucket[: len(bucket) - self.max_per_namespace]

    async def candidates(self, namespace: str, limit: int) -> list[CacheEntry]:
        now = time.time()
        bucket = [(e, entry) for e, entry in self._data.get(namespace, []) if e > now]
        self._data[namespace] = bucket
        return [entry for _, entry in bucket[-limit:]]

    async def clear(self, namespace: str | None = None) -> int:
        if namespace is None:
            n = sum(len(v) for v in self._data.values())
            self._data.clear()
            return n
        return len(self._data.pop(namespace, []))


class RedisVectorStore(VectorStore):
    def __init__(self, redis, max_per_namespace: int = 512) -> None:
        self.redis = redis
        self.max_per_namespace = max_per_namespace

    @staticmethod
    def _key(namespace: str, entry_id: str) -> str:
        return f"sb:c:{namespace}:{entry_id}"

    @staticmethod
    def _index(namespace: str) -> str:
        return f"sb:cx:{namespace}"

    async def add(self, namespace: str, entry: CacheEntry, ttl_s: int) -> None:
        key = self._key(namespace, entry.id)
        index = self._index(namespace)
        pipe = self.redis.pipeline()
        if ttl_s:
            pipe.set(key, entry.to_json(), ex=ttl_s)
        else:
            pipe.set(key, entry.to_json())
        pipe.zadd(index, {entry.id: entry.created_at})
        # Keep the index bounded; expired entries are also swept on read.
        pipe.zremrangebyrank(index, 0, -(self.max_per_namespace + 1))
        await pipe.execute()

    async def candidates(self, namespace: str, limit: int) -> list[CacheEntry]:
        index = self._index(namespace)
        ids = await self.redis.zrevrange(index, 0, max(0, limit - 1))
        if not ids:
            return []
        ids = [i.decode() if isinstance(i, bytes) else i for i in ids]
        raws = await self.redis.mget([self._key(namespace, i) for i in ids])

        entries: list[CacheEntry] = []
        stale: list[str] = []
        for entry_id, raw in zip(ids, raws, strict=True):
            if raw is None:
                stale.append(entry_id)
                continue
            try:
                entries.append(CacheEntry.from_json(raw))
            except (ValueError, KeyError):
                stale.append(entry_id)
        if stale:
            await self.redis.zrem(index, *stale)
        return entries

    async def clear(self, namespace: str | None = None) -> int:
        pattern = f"sb:c:{namespace}:*" if namespace else "sb:c:*"
        removed = 0
        async for key in self.redis.scan_iter(match=pattern, count=500):
            await self.redis.delete(key)
            removed += 1
        index_pattern = f"sb:cx:{namespace}" if namespace else "sb:cx:*"
        async for key in self.redis.scan_iter(match=index_pattern, count=500):
            await self.redis.delete(key)
        return removed

    async def close(self) -> None:
        await self.redis.aclose()


def stack(entries: list[CacheEntry], dim: int) -> np.ndarray:
    """Pack candidate vectors into one (n, dim) matrix for a single dot product.

    Entries whose dimensionality does not match the live embedder (because the
    embedding backend changed under a warm cache) are zeroed out rather than
    dropped, so index positions stay aligned with `entries`.
    """
    matrix = np.zeros((len(entries), dim), dtype=np.float32)
    for i, entry in enumerate(entries):
        if entry.vector.shape[0] == dim:
            matrix[i] = entry.vector
    return matrix
