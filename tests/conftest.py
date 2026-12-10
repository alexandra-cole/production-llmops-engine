"""Shared fixtures.

The tests run against a REAL Redis Stack (RediSearch) and the REAL local
embedding model, because the things worth testing (vector distance semantics,
paraphrase similarity, HNSW lookups) only exist there. Only the frontier LLM
is replaced with a deterministic fake, so the suite is free and repeatable.

Redis:  docker compose up -d redis      (REDIS_URL defaults to localhost:6379)
Run:    uv run pytest -v                (or: docker compose --profile test run --rm tests)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from types import SimpleNamespace

import pytest
import pytest_asyncio
from redis.asyncio import Redis

from src.agent.backend import AgentBackend
from src.cache.embeddings import SentenceTransformerEmbedder
from src.cache.semantic_cache import SemanticCache
from src.config import Settings
from src.telemetry.metrics import MetricsStore
from src.telemetry.tracing import Tracer

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
THRESHOLD = 0.95


# ---------------------------------------------------------------------------
# Fake OpenAI client (same shape as AsyncOpenAI().chat.completions.create)
# ---------------------------------------------------------------------------
class FakeLLM:
    """Deterministic stand-in for the frontier model.

    * Policy / access / password questions -> first call requests the
      ``search_policies`` tool, second call answers.
    * "status" questions -> requests the live ``get_service_status`` tool.
    * Anything else -> answers directly.
    Every answer embeds a call counter so a regenerated answer is
    distinguishable from a cached one.
    """

    def __init__(self, latency_s: float = 0.05) -> None:
        self.calls = 0
        self.latency_s = latency_s
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @staticmethod
    def _plan(text: str) -> tuple[str, str] | None:
        t = text.lower()
        if "status" in t:
            return "get_service_status", '{"service": "payments"}'
        if any(w in t for w in ("access", "password", "policy", "permission", "k8s", "kubernetes")):
            return "search_policies", '{"query": "%s"}' % text.replace('"', "")
        return None

    async def _create(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(self.latency_s)
        messages = kwargs["messages"]
        user = next(m["content"] for m in messages if m["role"] == "user")
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        plan = self._plan(user)
        prompt_tokens = 180 + 12 * len(messages)
        if plan and not has_tool_result and kwargs.get("tool_choice") != "none":
            name, args = plan
            call = SimpleNamespace(id=f"call_{self.calls}", type="function",
                                   function=SimpleNamespace(name=name, arguments=args))
            msg = SimpleNamespace(content=None, tool_calls=[call])
            usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=22)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], usage=usage)
        msg = SimpleNamespace(content=f"[answer #{self.calls}] Grounded response to: {user}", tool_calls=None)
        usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=64)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def embedder() -> SentenceTransformerEmbedder:
    emb = SentenceTransformerEmbedder(EMBEDDING_MODEL)
    emb.warmup()
    return emb


@pytest.fixture
def ns() -> str:
    """Unique key namespace per test so tests never touch demo data."""
    return f"test-{uuid.uuid4().hex[:10]}"


@pytest.fixture
def test_settings(ns: str) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        redis_url=REDIS_URL,
        semantic_cache_threshold=THRESHOLD,
        cache_index_name=f"idx:{ns}",
        cache_key_prefix=f"{ns}:cache:",
        metrics_key=f"{ns}:metrics",
        embedding_model=EMBEDDING_MODEL,
        openai_api_key=None,
        langfuse_public_key=None,
        langfuse_secret_key=None,
    )


@pytest_asyncio.fixture
async def redis_client():
    client = Redis.from_url(REDIS_URL, decode_responses=False, socket_connect_timeout=3)
    try:
        await client.ping()
    except Exception as exc:  # make the failure actionable
        pytest.fail(f"Redis Stack not reachable at {REDIS_URL} ({exc}). "
                    "Start it with: docker compose up -d redis")
    yield client
    await client.aclose()


@pytest.fixture
def tracer() -> Tracer:
    return Tracer(None)  # local span recorder only; tests never export to Langfuse


@pytest_asyncio.fixture
async def cache(redis_client, embedder, tracer, ns):
    c = SemanticCache(
        redis_client, embedder,
        threshold=THRESHOLD,
        index_name=f"idx:{ns}",
        key_prefix=f"{ns}:cache:",
        tracer=tracer,
    )
    await c.ensure_index()
    yield c
    await c.drop_index()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest_asyncio.fixture
async def backend(cache, tracer, redis_client, fake_llm, ns):
    metrics = MetricsStore(redis_client, f"{ns}:metrics")
    yield AgentBackend(cache=cache, tracer=tracer, metrics=metrics, llm_client=fake_llm,
                       model="gpt-4o-mini", max_steps=4)
    await metrics.reset()
