"""Redis vector-similarity semantic cache (RediSearch HNSW, COSINE).

Distance vs. similarity
-----------------------
RediSearch's COSINE metric returns a *distance*::

    distance = 1 - cosine_similarity        (0.0 = identical, 2.0 = opposite)

The cache is configured with a *similarity* threshold (default 0.95), so a
lookup is a hit only when ``distance <= 1 - threshold`` (<= 0.05). Comparing
the raw distance against 0.95 inverts the test and turns nearly every
unrelated query into a false-positive hit; ``_is_hit`` is the single place the
comparison lives and it is covered by tests.

Storage layout (one Redis HASH per cached answer, TTL 24h by default)::

    <prefix><model-slug>:<sha256(normalized query)[:32]>
        query, normalized, response, embedding(FLOAT32 bytes), tokens_used,
        cost_usd, latency_ms, model, created_at
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from redis.asyncio import Redis
from redis.commands.search.field import NumericField, TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from .embeddings import Embedder, normalize_query, slugify_model

_RETURN_FIELDS = (
    "query",
    "response",
    "tokens_used",
    "cost_usd",
    "latency_ms",
    "model",
    "created_at",
    "vector_distance",
)


@dataclass
class CacheLookup:
    hit: bool
    similarity: float | None = None
    distance: float | None = None
    matched_query: str | None = None
    response: str | None = None
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0
    original_latency_ms: float = 0.0
    model: str | None = None
    embed_ms: float = 0.0
    search_ms: float = 0.0
    lookup_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict[str, Any]:
        return {
            "cached": self.hit,
            "similarity": self.similarity,
            "response": self.response,
            "tokens_saved": self.tokens_saved,
        }


def _s(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)


class SemanticCache:
    def __init__(
        self,
        redis: Redis,
        embedder: Embedder,
        *,
        threshold: float = 0.95,
        ttl_seconds: int = 86_400,
        index_name: str = "idx:semantic_cache",
        key_prefix: str = "llmops:cache:",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 200,
        hnsw_ef_runtime: int = 10,
        tracer: Any | None = None,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold is a cosine *similarity* in (0, 1]")
        self.redis = redis
        self.embedder = embedder
        self.threshold = threshold
        self.max_distance = round(1.0 - threshold, 10)
        self.ttl_seconds = ttl_seconds
        slug = slugify_model(embedder.name)
        self.index_name = f"{index_name}:{slug}"
        self.key_prefix = f"{key_prefix}{slug}:"
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_ef_runtime = hnsw_ef_runtime
        self._tracer = tracer
        self._index_ready = False
        self._index_lock = asyncio.Lock()

    # ------------------------------------------------------------- helpers
    def _span(self, name: str, **kw):
        return self._tracer.span(name, **kw) if self._tracer is not None else nullcontext(None)

    def _is_hit(self, distance: float) -> bool:
        """COSINE distance -> hit iff similarity >= threshold."""
        return distance <= self.max_distance + 1e-9

    def key_for(self, query_text: str) -> str:
        digest = hashlib.sha256(normalize_query(query_text).encode("utf-8")).hexdigest()[:32]
        return f"{self.key_prefix}{digest}"

    async def _embed(self, text: str) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        # asyncio.to_thread copies contextvars into the worker thread, so any
        # span opened by the embedder stays attached to the current trace.
        vec = await asyncio.to_thread(self.embedder.embed, text)
        if vec.dtype != np.float32:
            vec = vec.astype(np.float32)
        return vec, (time.perf_counter() - t0) * 1000

    # --------------------------------------------------------------- index
    async def ensure_index(self) -> None:
        if self._index_ready:
            return
        async with self._index_lock:
            if self._index_ready:
                return
            try:
                await self.redis.ft(self.index_name).info()
            except ResponseError:
                dim = await asyncio.to_thread(lambda: self.embedder.dim)
                schema = (
                    TextField("query"),
                    TagField("model"),
                    NumericField("created_at"),
                    VectorField(
                        "embedding",
                        "HNSW",
                        {
                            "TYPE": "FLOAT32",
                            "DIM": dim,
                            "DISTANCE_METRIC": "COSINE",
                            "M": self.hnsw_m,
                            "EF_CONSTRUCTION": self.hnsw_ef_construction,
                            "EF_RUNTIME": self.hnsw_ef_runtime,
                        },
                    ),
                )
                try:
                    await self.redis.ft(self.index_name).create_index(
                        schema,
                        definition=IndexDefinition(prefix=[self.key_prefix], index_type=IndexType.HASH),
                    )
                except ResponseError as exc:  # another worker created it first
                    if "already exists" not in str(exc).lower():
                        raise
            self._index_ready = True

    # -------------------------------------------------------------- lookup
    async def lookup(self, query_text: str) -> CacheLookup:
        """Embed + KNN(1). Always reports the nearest neighbour's similarity,
        even on a miss, so callers can see how close the miss was."""
        await self.ensure_index()
        t0 = time.perf_counter()
        with self._span("Embedding Generation", as_type="embedding", model=self.embedder.name,
                        input=normalize_query(query_text)) as es:
            vec, embed_ms = await self._embed(query_text)
            if es is not None:
                es.update(metadata={"dimensions": int(vec.shape[0]), "duration_ms": round(embed_ms, 3)})

        with self._span("Vector KNN Search", metadata={"index": self.index_name, "k": 1}) as ks:
            t1 = time.perf_counter()
            q = (
                Query("*=>[KNN 1 @embedding $vec EF_RUNTIME $ef AS vector_distance]")
                .sort_by("vector_distance")
                .return_fields(*_RETURN_FIELDS)
                .paging(0, 1)
                .dialect(2)
            )
            res = await self.redis.ft(self.index_name).search(
                q, query_params={"vec": vec.tobytes(), "ef": self.hnsw_ef_runtime}
            )
            search_ms = (time.perf_counter() - t1) * 1000
            if ks is not None:
                ks.update(metadata={"duration_ms": round(search_ms, 3), "results": len(res.docs)})

        lookup_ms = (time.perf_counter() - t0) * 1000
        if not res.docs:
            return CacheLookup(hit=False, embed_ms=embed_ms, search_ms=search_ms, lookup_ms=lookup_ms)

        doc = res.docs[0]
        distance = float(_s(doc.vector_distance))
        similarity = round(1.0 - distance, 6)
        result = CacheLookup(
            hit=self._is_hit(distance),
            similarity=similarity,
            distance=round(distance, 6),
            matched_query=_s(getattr(doc, "query", "")),
            embed_ms=embed_ms,
            search_ms=search_ms,
            lookup_ms=lookup_ms,
        )
        if result.hit:
            result.response = _s(doc.response)
            result.tokens_saved = int(float(_s(getattr(doc, "tokens_used", 0))))
            result.cost_saved_usd = float(_s(getattr(doc, "cost_usd", 0.0)))
            result.original_latency_ms = float(_s(getattr(doc, "latency_ms", 0.0)))
            result.model = _s(getattr(doc, "model", ""))
        return result

    async def get(self, query_text: str) -> Optional[dict]:
        """Spec interface: cached payload on a hit, else ``None``."""
        found = await self.lookup(query_text)
        return found.as_payload() if found.hit else None

    # ----------------------------------------------------------------- set
    async def set(
        self,
        query_text: str,
        response_text: str,
        tokens_used: int,
        ttl: int | None = None,
        *,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
        model: str = "",
    ) -> str:
        await self.ensure_index()
        vec, _ = await self._embed(query_text)
        key = self.key_for(query_text)
        mapping = {
            "query": query_text,
            "normalized": normalize_query(query_text),
            "response": response_text,
            "embedding": vec.astype(np.float32).tobytes(),
            "tokens_used": int(tokens_used),
            "cost_usd": f"{float(cost_usd):.8f}",
            "latency_ms": f"{float(latency_ms):.3f}",
            "model": model or "unknown",
            "created_at": int(time.time()),
        }
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, int(ttl or self.ttl_seconds))
            await pipe.execute()
        return key

    # --------------------------------------------------------------- admin
    async def clear(self) -> int:
        deleted = 0
        async for key in self.redis.scan_iter(match=f"{self.key_prefix}*", count=500):
            deleted += await self.redis.delete(key)
        return deleted

    async def drop_index(self) -> None:
        try:
            await self.redis.ft(self.index_name).dropindex(delete_documents=True)
        except ResponseError:
            pass
        self._index_ready = False

    async def size(self) -> int:
        try:
            info = await self.redis.ft(self.index_name).info()
            return int(_s(info.get("num_docs", info.get(b"num_docs", 0))))
        except ResponseError:
            return 0
