"""Embedding backends for the semantic cache.

The cache needs a cheap, stable vector for a prompt. Two backends ship:

* `OpenAIEmbedder` — text-embedding-3-small, truncated to `embedding_dim`.
  Best recall; costs a fraction of a cent per thousand lookups.
* `HashingEmbedder` — a dependency-free, deterministic hashed bag of word
  unigrams, bigrams, and character 4-grams. No network, no model download, no
  key. Recall is worse than a learned model but it reliably catches the
  whitespace/punctuation/word-order variants that make up most near-duplicate
  traffic, which is exactly what a cache needs to catch.

`auto` picks OpenAI when a key is configured and falls back to hashing, so the
gateway runs offline out of the box.
"""

from __future__ import annotations

import abc
import hashlib
import re

import httpx
import numpy as np

from ..config import Settings

_WORD_RE = re.compile(r"[a-z0-9']+")


class Embedder(abc.ABC):
    dim: int

    @abc.abstractmethod
    async def embed(self, text: str) -> np.ndarray:
        """Return an L2-normalised float32 vector."""

    @property
    def name(self) -> str:
        return type(self).__name__


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    async def embed(self, text: str) -> np.ndarray:
        return self.embed_sync(text)

    def embed_sync(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        normalised = text.lower().strip()
        words = _WORD_RE.findall(normalised)

        for w in words:
            _add(vec, f"w:{w}", 1.0, self.dim)
        for a, b in zip(words, words[1:], strict=False):
            _add(vec, f"b:{a}_{b}", 0.7, self.dim)

        # Character n-grams give partial credit for typos and morphology, and
        # keep short prompts from producing near-empty vectors.
        squashed = " ".join(words)
        for i in range(max(0, len(squashed) - 3)):
            _add(vec, f"c:{squashed[i:i + 4]}", 0.35, self.dim)

        return _normalise(vec)


class OpenAIEmbedder(Embedder):
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        base_url: str,
        model: str,
        dim: int,
    ) -> None:
        self.client = client
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim

    async def embed(self, text: str) -> np.ndarray:
        response = await self.client.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": text[:8000], "dimensions": self.dim},
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=10.0,
        )
        response.raise_for_status()
        vector = np.asarray(response.json()["data"][0]["embedding"], dtype=np.float32)
        return _normalise(vector)


class FallbackEmbedder(Embedder):
    """Wraps a primary embedder and degrades to hashing on failure.

    A cache is an optimisation, never a dependency: if the embedding API is
    having a bad day the gateway must keep serving, not start returning 500s.
    """

    def __init__(self, primary: Embedder, fallback: Embedder) -> None:
        self.primary = primary
        self.fallback = fallback
        self.dim = primary.dim
        self.degraded = False

    async def embed(self, text: str) -> np.ndarray:
        try:
            vector = await self.primary.embed(text)
            self.degraded = False
            return vector
        except Exception:
            self.degraded = True
            return await self.fallback.embed(text)

    @property
    def name(self) -> str:
        return f"{self.primary.name}+fallback"


def build_embedder(settings: Settings, client: httpx.AsyncClient) -> Embedder:
    backend = settings.embedding_backend
    hashing = HashingEmbedder(dim=settings.embedding_dim)
    if backend == "hashing":
        return hashing
    if backend in ("auto", "openai") and settings.openai_api_key:
        primary = OpenAIEmbedder(
            client,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
        )
        return FallbackEmbedder(primary, hashing)
    return hashing


def _add(vec: np.ndarray, token: str, weight: float, dim: int) -> None:
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    h = int.from_bytes(digest, "big")
    # Signed hashing keeps collisions from systematically inflating similarity.
    vec[h % dim] += weight if (h >> 63) & 1 else -weight


def _normalise(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return (vec / norm).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for vectors that are already L2-normalised."""
    return float(np.dot(a, b))
