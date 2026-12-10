# AI DRAFT (first pass, unaudited) - src/cache/semantic_cache.py
# Preserved for the audit in ai_prompt_log.md. Do not import.
import asyncio
import uuid
from typing import Optional

import numpy as np
import redis.asyncio as redis
from langfuse import observe
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from sentence_transformers import SentenceTransformer

INDEX_NAME = "semantic_cache_idx"
PREFIX = "cache:"


class SemanticCache:
    def __init__(self, redis_url: str, threshold: float = 0.95):
        self.redis = redis.from_url(redis_url)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.threshold = threshold

    async def create_index(self):
        try:
            await self.redis.ft(INDEX_NAME).info()
        except Exception:
            schema = (
                TextField("query"),
                TextField("response"),
                VectorField("embedding", "HNSW", {"TYPE": "FLOAT32", "DIM": 384, "DISTANCE_METRIC": "COSINE"}),
            )
            await self.redis.ft(INDEX_NAME).create_index(
                schema, definition=IndexDefinition(prefix=[PREFIX], index_type=IndexType.HASH)
            )

    @observe(name="Embedding Generation", as_type="embedding")
    def _encode(self, text: str) -> np.ndarray:
        return self.model.encode(text)

    async def embed(self, text: str) -> np.ndarray:
        loop = asyncio.get_event_loop()
        # run the CPU-bound model off the event loop
        return await loop.run_in_executor(None, self._encode, text)

    @observe(name="Semantic Cache Lookup")
    async def get(self, query_text: str) -> Optional[dict]:
        vector = await self.embed(query_text)
        q = (
            Query("*=>[KNN 1 @embedding $vec AS score]")
            .sort_by("score")
            .return_fields("query", "response", "tokens_used", "score")
            .dialect(2)
        )
        res = await self.redis.ft(INDEX_NAME).search(q, query_params={"vec": vector.tobytes()})
        if not res.docs:
            return None
        doc = res.docs[0]
        score = float(doc.score)
        # cosine similarity must be at least the threshold
        if score >= self.threshold:
            return {
                "cached": True,
                "similarity": score,
                "response": doc.response,
                "tokens_saved": int(doc.tokens_used),
            }
        return None

    async def set(self, query_text: str, response_text: str, tokens_used: int, ttl: int = 86400):
        vector = await self.embed(query_text)
        key = f"{PREFIX}{uuid.uuid4()}"
        await self.redis.hset(key, mapping={
            "query": query_text,
            "response": response_text,
            "tokens_used": tokens_used,
            "embedding": vector.tobytes(),
        })
        await self.redis.expire(key, ttl)
