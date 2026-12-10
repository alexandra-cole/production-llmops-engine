"""FastAPI entrypoint: chat, health, metrics, trace lookup, and the cockpit UI."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from .agent.backend import AgentBackend, LLMUnavailableError
from .app import router as ui_router
from .cache.embeddings import Embedder, build_embedder
from .cache.semantic_cache import SemanticCache
from .config import Settings, get_settings
from .telemetry.metrics import MetricsStore
from .telemetry.tracing import Tracer

log = logging.getLogger("llmops")


def _module_name(module: dict) -> str:
    value = module.get(b"name", module.get("name", b""))
    return (value.decode() if isinstance(value, bytes) else str(value)).lower()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default_factory=lambda: f"session-{uuid.uuid4().hex[:12]}", max_length=128)
    force_refresh: bool = False


def create_app(*, settings: Settings | None = None, llm_client: Any | None = None,
               embedder: Embedder | None = None, tracer: Tracer | None = None) -> FastAPI:
    """App factory. Tests inject a fake LLM / settings; production uses env."""
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        redis = Redis.from_url(settings.redis_url, decode_responses=False,
                               socket_connect_timeout=5, socket_timeout=5, health_check_interval=30)
        emb = embedder or build_embedder(settings)
        trc = tracer or Tracer(settings)
        cache = SemanticCache(
            redis, emb,
            threshold=settings.semantic_cache_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            index_name=settings.cache_index_name,
            key_prefix=settings.cache_key_prefix,
            hnsw_m=settings.hnsw_m,
            hnsw_ef_construction=settings.hnsw_ef_construction,
            hnsw_ef_runtime=settings.hnsw_ef_runtime,
            tracer=trc,
        )
        llm = llm_client
        if llm is None and settings.llm_configured:
            from openai import AsyncOpenAI

            llm = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value(), timeout=60, max_retries=2)
        if llm is None:
            log.warning("OPENAI_API_KEY not set: cache hits work, cache misses will return 503")

        # Load the embedding model before taking traffic so the first request
        # is not a 2-second cold start.
        await asyncio.to_thread(emb.warmup)
        try:
            await cache.ensure_index()
        except Exception:
            log.exception("Redis index not ready at startup; will retry on first request")
        if trc.backend == "langfuse":
            # prime the project-id lookup used for trace deep links
            app.state.warmup_task = asyncio.create_task(asyncio.to_thread(trc.trace_url, "warmup"))

        app.state.settings = settings
        app.state.redis = redis
        app.state.cache = cache
        app.state.tracer = trc
        app.state.metrics = MetricsStore(redis, settings.metrics_key)
        app.state.backend = AgentBackend(
            cache=cache, tracer=trc, metrics=app.state.metrics, llm_client=llm,
            model=settings.openai_model, temperature=settings.llm_temperature,
            max_steps=settings.agent_max_steps,
        )
        app.state.started = time.time()
        log.info("ready: index=%s threshold=%.2f tracing=%s", cache.index_name,
                 settings.semantic_cache_threshold, trc.backend)
        try:
            yield
        finally:
            trc.shutdown()
            await redis.aclose()

    app = FastAPI(title="Production LLMOps Engine", version="1.0.0", lifespan=lifespan)
    app.include_router(ui_router)

    # ------------------------------------------------------------- routes
    @app.post("/api/chat")
    async def chat(req: ChatRequest, request: Request) -> dict[str, Any]:
        backend: AgentBackend = request.app.state.backend
        try:
            result = await backend.chat(req.message, req.session_id, req.force_refresh)
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return result.to_dict()

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        st = request.app.state
        t = time.perf_counter()
        body: dict[str, Any] = {
            "status": "ok",
            "service": settings.app_name,
            "environment": settings.environment,
            "uptime_seconds": round(time.time() - st.started, 1),
            "embedding_model": st.cache.embedder.name,
            "cache_index": st.cache.index_name,
            "similarity_threshold": st.cache.threshold,
            "llm_configured": st.backend.llm is not None,
            "llm_model": settings.openai_model,
            "tracing_backend": st.tracer.backend,
        }
        try:
            pong = await st.redis.ping()
            body["redis"] = "connected" if pong else "unreachable"
            modules = await st.redis.module_list()
            names = {_module_name(m) for m in modules}
            body["redis_search"] = "search" in names or "ft" in names
            body["cached_entries"] = await st.cache.size()
        except Exception as exc:
            body.update(status="degraded", redis="unreachable", redis_error=type(exc).__name__)
        body["check_ms"] = round((time.perf_counter() - t) * 1000, 2)
        code = 200 if body["status"] == "ok" else 503
        return JSONResponse(body, status_code=code)

    @app.get("/api/metrics")
    @app.get("/metrics")
    async def metrics(request: Request) -> dict[str, Any]:
        snap = await request.app.state.metrics.snapshot()
        snap["cached_entries"] = await request.app.state.cache.size()
        return snap

    @app.get("/api/traces/{trace_id}")
    async def get_trace(trace_id: str, request: Request) -> dict[str, Any]:
        rec = request.app.state.tracer.get_trace(trace_id)
        if rec is None:
            raise HTTPException(404, "trace not found (only the last 100 are kept in memory)")
        return {"trace_id": trace_id, "trace_url": request.app.state.tracer.trace_url(trace_id),
                "waterfall": rec.waterfall()}

    @app.delete("/api/cache")
    async def clear_cache(request: Request, x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
        expected = settings.admin_token.get_secret_value() if settings.admin_token else None
        if not expected or x_admin_token != expected:
            raise HTTPException(403, "set ADMIN_TOKEN and send it as X-Admin-Token")
        deleted = await request.app.state.cache.clear()
        await request.app.state.metrics.reset()
        return {"deleted": deleted, "metrics": "reset"}

    return app


app = create_app()
