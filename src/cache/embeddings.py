"""Dense embedding providers for the semantic cache.

The default provider runs ``sentence-transformers/all-MiniLM-L6-v2`` in-process
on CPU. Keeping the embedder local is what makes a sub-25ms cache hit possible:
a remote embedding API call alone costs 100-300ms of network round trip.

All providers return L2-normalised float32 vectors, which is the dtype the
RediSearch index is declared with (FLOAT32). Sending float64 bytes to a FLOAT32
index is a silent corruption bug, so the dtype is enforced here.
"""

from __future__ import annotations

import re
import threading
from functools import lru_cache
from typing import Protocol

import numpy as np

_WS = re.compile(r"\s+")
_TRAILING_PUNCT = re.compile(r"[\s?!.,;:]+$")


def normalize_query(text: str) -> str:
    """Canonicalise a query before embedding / keying.

    Lowercase, trim, collapse whitespace and drop trailing punctuation so that
    trivially different strings ("Reset password?" vs "reset password") share
    one cache entry. Semantic matching handles everything beyond this.
    """
    text = _WS.sub(" ", text.strip().lower())
    return _TRAILING_PUNCT.sub("", text)


class Embedder(Protocol):
    name: str

    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> np.ndarray: ...

    def warmup(self) -> None: ...


def _to_unit_float32(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Embedding model returned a zero vector")
    return arr / norm


class SentenceTransformerEmbedder:
    """Local CPU embedder (default). Loaded lazily and shared across threads."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.name = model_name
        self._model = None
        self._dim: int | None = None
        self._lock = threading.Lock()
        # per-instance memo of normalized text -> vector (repeat queries skip the model)
        self._embed_cached = lru_cache(maxsize=2048)(self._embed_uncached)

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    # One request embeds one short string; extra intra-op
                    # threads only add scheduling overhead on small cloud CPUs.
                    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
                    self._model = SentenceTransformer(self.name, device="cpu")
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed("dimension probe").shape[0])
        return self._dim

    def warmup(self) -> None:
        self._load()
        self.embed("warm up the embedding model")

    def embed(self, text: str) -> np.ndarray:
        return self._embed_cached(normalize_query(text)).copy()

    def _embed_uncached(self, normalized: str) -> np.ndarray:
        model = self._load()
        vec = model.encode(normalized, normalize_embeddings=True, convert_to_numpy=True)
        return _to_unit_float32(vec)


class OpenAIEmbedder:
    """Remote embedder (``text-embedding-3-small``). Slower, but no local model."""

    def __init__(self, api_key: str, model_name: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self.name = model_name
        self._client = OpenAI(api_key=api_key)
        self._dim: int | None = None
        self._embed_cached = lru_cache(maxsize=2048)(self._embed_uncached)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed("dimension probe").shape[0])
        return self._dim

    def warmup(self) -> None:
        _ = self.dim

    def embed(self, text: str) -> np.ndarray:
        return self._embed_cached(normalize_query(text)).copy()

    def _embed_uncached(self, normalized: str) -> np.ndarray:
        resp = self._client.embeddings.create(model=self.name, input=normalized)
        return _to_unit_float32(resp.data[0].embedding)


def build_embedder(settings) -> Embedder:
    if settings.embedding_provider == "openai":
        if not settings.llm_configured:
            raise RuntimeError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY")
        model = settings.embedding_model
        if model.startswith("sentence-transformers/"):
            model = "text-embedding-3-small"
        return OpenAIEmbedder(settings.openai_api_key.get_secret_value(), model)
    return SentenceTransformerEmbedder(settings.embedding_model)


def slugify_model(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
