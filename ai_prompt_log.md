# AI Prompt Audit & Verification Log

**Project:** production-llmops-engine (AD331 Week 10, LLMOps capstone)
**AI coding assistant:** Claude (Anthropic), used as the code generator for the baseline draft
**Draft output preserved at:** [`docs/ai_draft/`](docs/ai_draft/) (unmodified first pass, for the before/after comparison)

This log records the prompt that produced the baseline, what came back, every defect found during review, and the change that fixed it. Each fix has a regression test, so the audit can be checked by running `pytest -v`.

---

## 1. Initial prompt

The course's sample prompt, used as given:

```text
You are a Principal AI Platform and LLMOps Infrastructure Architect.
Build a production-grade, containerized LLMOps service in Python 3.11+ featuring distributed
tracing with Langfuse, an in-memory semantic cache using Redis Vector Similarity Search, and a
FastAPI backend.

Architecture & Requirements:
1. Semantic Cache (src/cache/semantic_cache.py):
 - Ingest user query strings, generate dense embeddings using `text-embedding-3-small` or
   `sentence-transformers/all-MiniLM-L6-v2`.
 - Connect to Redis. Implement index creation with RediSearch vector indexing (HNSW or FLAT
   index, COSINE distance metric).
 - Method `get(query_text: str) -> Optional[dict]`:
   * Embed query; run KNN vector query against Redis.
   * If nearest neighbor cosine similarity >= 0.95 (distance <= 0.05), return cached response
     payload with metadata: `{"cached": True, "similarity": float, "response": str, "tokens_saved": int}`.
 - Method `set(query_text: str, response_text: str, tokens_used: int, ttl: int = 86400)`:
   * Store embedding vector, text, and response with a 24-hour TTL.

2. Distributed Tracing (src/telemetry/tracing.py):
 - Initialize Langfuse (or OpenTelemetry) client.
 - Instrument the agent workflow:
   * Root Trace: User Session ID, input prompt, metadata (cache hit vs miss).
   * Child Span 1: "Semantic Cache Lookup" (records duration, score, hit/miss status).
   * Child Span 2: "LLM Generation" (records model name, input/output token counts,
     calculated USD cost, latency).
   * Child Span 3: "Tool Execution" (records tool name, arguments, and return payload).

3. FastAPI Backend (src/main.py):
 - Endpoint `POST /api/chat`: Ingests `{"message": str, "session_id": str, "force_refresh": bool}`.
 - Checks semantic cache (unless `force_refresh=True`).
 - If hit: emits trace with cache metadata and returns response in <25ms.
 - If miss: invokes LLM agent, stores result in semantic cache, logs full waterfall trace,
   and returns response.
 - Endpoint `GET /health`: Checks Redis connection and returns system status.

4. Containerization:
 - Provide a multi-stage `Dockerfile` for the Python FastAPI application using `uv`.
 - Provide a `docker-compose.yml` orchestrating:
   * `api`: The FastAPI backend running on port 8000.
   * `redis`: Official `redis/redis-stack-server:latest` (with RediSearch enabled) on port
     6379 with persistent volume.

Provide clean, modular, production-ready code split across the designated files.
```

## 2. What the AI generated

The first pass came back as runnable-looking code that, on a quick read, appeared to meet the prompt:

| File | What it did |
|---|---|
| `semantic_cache.py` | Loaded MiniLM in `__init__`, created an HNSW/COSINE index, `get()` ran a KNN-1 query and compared the score with `0.95`, `set()` wrote a HASH with a random key and `EXPIRE`. |
| `main.py` | `POST /api/chat` with `@observe` decorators, cache check, single OpenAI call, cache write, `GET /health` that pinged Redis. |
| `Dockerfile` | Single stage on `python:3.11`, `COPY . .`, `uv sync`, `uv run uvicorn`. |
| `docker-compose.yml` | `api` + `redis-stack-server`, Redis published on `0.0.0.0:6379`. |

It started, served requests, and returned answers. Every finding below came from reading the code against the spec and the RediSearch/Langfuse documentation and then proving the defect with a test. None of them would show up as a crash.

## 3. Audit findings

| # | Finding | Severity | Category | Regression test |
|---|---|---|---|---|
| F1 | Cosine **distance** compared as if it were **similarity** | Critical | Correctness | `test_threshold_is_similarity_not_distance`, `test_semantic_paraphrase_hit`, `test_dissimilar_query_miss` |
| F2 | Embedding span detached from the trace (`run_in_executor` drops context) | High | Tracing | `test_context_propagation_across_threads`, `test_span_context_integrity` |
| F3 | Cache pollution: temporal, PII and live-data answers cached for everyone | High | Correctness / privacy | `test_temporal_query_is_never_cached`, `test_live_tool_answers_are_not_cached` |
| F4 | Container runs as root, `.env` copied into an image layer, Redis exposed publicly | Critical | Security | Dockerfile review + `docker run --rm <image> id` |
| F5 | `force_refresh` never refreshes the stale entry | Medium | Correctness | `test_force_refresh_bypass` |
| F6 | No tool-execution path and no USD cost on generations | Medium | Spec gap | `test_span_context_integrity` |
| F7 | Duplicate cache entries, model loaded at import, no HNSW tuning | Low | Performance | `test_force_refresh_bypass` (overwrite), startup warm-up |

### F1: Distance vs. similarity inversion in RediSearch (critical)

**Where:** `docs/ai_draft/semantic_cache.py`, `get()`

RediSearch's `COSINE` metric returns a **distance**, `1 - cosine_similarity`: `0.0` means identical vectors and `2.0` means opposite ones. The draft aliased that distance as `score` and then tested `score >= 0.95`, which treats it as a similarity. The check is backwards in both directions:

* A true paraphrase (distance about `0.01`) fails `0.01 >= 0.95`, so it is a **miss** and the cache never saves anything.
* An unrelated query (distance about `0.95` to `1.0`) passes, so it is a **hit** and returns some other question's answer. That is the false-positive collision the rubric warns about.
* The returned `"similarity"` field reported the distance, so dashboards would show `0.98 similarity` for the worst matches.

```diff
-            Query("*=>[KNN 1 @embedding $vec AS score]")
-            .sort_by("score")
+            Query("*=>[KNN 1 @embedding $vec EF_RUNTIME $ef AS vector_distance]")
+            .sort_by("vector_distance")
 ...
-        score = float(doc.score)
-        # cosine similarity must be at least the threshold
-        if score >= self.threshold:
-            return {"cached": True, "similarity": score, ...}
+        distance = float(_s(doc.vector_distance))          # RediSearch COSINE = 1 - similarity
+        similarity = round(1.0 - distance, 6)
+        result = CacheLookup(hit=self._is_hit(distance), similarity=similarity, distance=distance, ...)
+
+    def _is_hit(self, distance: float) -> bool:
+        """COSINE distance -> hit iff similarity >= threshold."""
+        return distance <= self.max_distance + 1e-9          # max_distance = 1 - 0.95 = 0.05
```

The alias was renamed to `vector_distance` so the quantity's meaning is in its name. The comparison now lives in one function (`_is_hit`) that is unit-tested at the boundaries (`0.05` hit, `0.06` miss, `0.95` miss). `scripts/calibrate_threshold.py` prints the fixed and the draft verdicts side by side for real query pairs.

### F2: Trace context lost across the thread pool: orphaned embedding spans (high)

**Where:** `docs/ai_draft/semantic_cache.py`, `embed()` and `_encode()`

The draft moved the CPU-bound `model.encode()` off the event loop with `loop.run_in_executor(None, ...)` and decorated `_encode` with `@observe`. Langfuse v3+ is built on OpenTelemetry, which tracks the active span in `contextvars`. `run_in_executor` does **not** copy the caller's context into the worker thread, so the span opened inside `_encode` finds no parent. It becomes a separate root trace called "Embedding Generation" in the Langfuse dashboard, and the request trace shows a cache lookup with an unexplained gap where the embedding should be. Under load this happens on every request, so the "waterfall" is split across thousands of one-span traces.

```diff
-    async def embed(self, text: str) -> np.ndarray:
-        loop = asyncio.get_event_loop()
-        # run the CPU-bound model off the event loop
-        return await loop.run_in_executor(None, self._encode, text)
+    async def _embed(self, text: str) -> tuple[np.ndarray, float]:
+        # asyncio.to_thread copies contextvars into the worker thread, so any
+        # span opened by the embedder stays attached to the current trace.
+        vec = await asyncio.to_thread(self.embedder.embed, text)
```

All spans now go through a context-manager API (`tracer.span(...)` wrapping Langfuse's `start_as_current_observation`). Each span is closed on every exit path, exceptions included. The tracer also counts spans opened with no active parent (`Tracer.orphaned_spans`), so a future regression fails the build rather than silently fragmenting traces. `test_context_propagation_across_threads` reproduces the bug: the same function nests correctly through `asyncio.to_thread` and is orphaned through a raw `run_in_executor`.

### F3: Cache pollution by dynamic and state-dependent prompts (high)

**Where:** `docs/ai_draft/main.py`, `chat()`

The draft wrote every LLM answer into the shared cache. Three classes of answer must never be shared:

1. **Temporal prompts.** The answer to *"What time is it right now?"* or *"latest deploy status"* would be served, stale, to the next person for 24 hours.
2. **Personalised prompts and PII.** *"Reset the password for jane.doe@corp.com"* or *"status of my ticket"* would be embedded and served to a different user whose question happens to land nearby. That is a data leak.
3. **Answers built from live tool data.** A service-status answer looks like a generic question but carries a point-in-time reading.

```diff
-    if not req.force_refresh:
-        cached = await cache.get(req.message)
+    if force_refresh:
+        bypass_reason = "force_refresh"
+    else:
+        bypass_reason = evaluate_bypass(message).reason     # temporal | PII | personal state | live record id
 ...
-    if not req.force_refresh:
-        await cache.set(req.message, answer, tokens)
+    if bypass_reason and bypass_reason != "force_refresh":
+        not_stored = f"bypass policy: {bypass_reason}"
+    elif not run["cacheable"]:                              # any tool with cacheable=False was used
+        not_stored = "answer used live (non-cacheable) tool data"
+    else:
+        await self.cache.set(...)
```

`src/cache/policy.py` holds the pre-lookup guards (temporal tokens, email, phone, SSN, credential and employee-ID patterns, "my ticket/account/..." phrasing, incident IDs). Every tool in `src/agent/tools.py` declares `cacheable`. The bypass reason is shown in the UI badge and recorded on the trace.

### F4: Docker root user and secret leakage (critical)

**Where:** `docs/ai_draft/Dockerfile`, `docs/ai_draft/docker-compose.yml`

* `COPY . .` with no `.dockerignore` copies the local **`.env` (OpenAI and Langfuse secrets) into an image layer**. Anyone who can pull the image can read them with `docker history` or by unpacking the layer, and deleting the file in a later layer does not remove it.
* No `USER` instruction, so the app runs as **root**. Any code execution bug in the app is root inside the container.
* A single stage on the full `python:3.11` image ships compilers, `uv` and build caches, so the image is large and the attack surface wide. The prompt explicitly asked for multi-stage.
* The default PyPI `torch` wheel on Linux pulls several GB of CUDA libraries the service never uses.
* Redis was published on `0.0.0.0:6379` with no password: anyone who can reach the host can read or flush the cache.

```diff
-FROM python:3.11
-WORKDIR /app
-RUN pip install uv
-COPY . .
-RUN uv sync
-CMD ["uv", "run", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
+FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder
+COPY pyproject.toml uv.lock* ./
+RUN uv sync --no-dev --no-install-project          # deps only, cached layer
+RUN /app/.venv/bin/python -c "...SentenceTransformer('all-MiniLM-L6-v2')"   # bake model
+
+FROM python:3.11-slim-bookworm AS runtime
+RUN groupadd --system --gid 10001 appuser && useradd --system --uid 10001 --gid appuser ... appuser
+COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
+COPY --chown=appuser:appuser src ./src                # only application code
+USER appuser
+HEALTHCHECK ... /health
```

```diff
   redis:
     image: redis/redis-stack-server:latest
-    ports:
-      - "6379:6379"
+    networks: [backend]
+    ports:
+      - "127.0.0.1:6379:6379"     # localhost only, for running pytest on the host
+    healthcheck: { test: ["CMD", "redis-cli", "ping"] }
```

A `.dockerignore` now excludes `.env*`, `.venv`, `__pycache__`, `.git` and `docs/`. `torch` comes from the CPU-only index on Linux. Secrets are injected at runtime only, through `env_file` locally and platform variables on Railway. The cloud Redis runs with `--requirepass` and is reachable only on the platform's private network (see `docs/DEPLOYMENT.md`).

### F5: `force_refresh` does not refresh anything (medium)

**Where:** `docs/ai_draft/main.py`

The draft skipped the cache *write* as well as the read when `force_refresh=True`. The user gets one fresh answer, but the stale entry stays in Redis and every following user still receives it until the TTL runs out. That defeats the purpose of "deliberately refresh stale data". Cache keys were also random `uuid4()`s, so even a write would have added a duplicate rather than replacing the stale entry.

```diff
-    if not req.force_refresh:
-        await cache.set(req.message, answer, tokens)
+    # force_refresh skips the lookup but still writes, overwriting the stale entry
+    key = await self.cache.set(message, run["response"], ...)
 ...
-        key = f"{PREFIX}{uuid.uuid4()}"
+        digest = hashlib.sha256(normalize_query(query_text).encode()).hexdigest()[:32]
+        key = f"{self.key_prefix}{digest}"                  # deterministic -> overwrite in place
```

`test_force_refresh_bypass` checks the whole sequence: miss, then hit, then forced regeneration (LLM called, lookup skipped), then a hit that returns the **new** answer.

### F6: Spec gaps: no tool execution and no cost attribution (medium)

The draft made one bare `chat.completions.create` call with no tools, so the required **Child Span 3 "Tool Execution"** could never appear, and "agent" was a single prompt. Generations recorded token counts but no **USD cost**.

**Fix:** a tool-calling loop (`src/agent/backend.py`, up to `AGENT_MAX_STEPS`) over four mock operations tools (`search_policies`, `get_runbook`, `get_service_status`, `lookup_incident`). Each call is traced as `Tool Execution: <name>` with its arguments and return payload. Each generation records `usage_details`, `cost_details` (from `src/telemetry/cost.py`) and latency.

### F7: Lower-severity issues fixed along the way

* **Model loaded at import time** (`SemanticCache()` at module scope): a 2 to 5 second cold start on the first request, and pytest imports were slow. The model now loads in the FastAPI lifespan with a warm-up call, and is baked into the image.
* **No HNSW tuning**, so the defaults were implicit. `M`, `EF_CONSTRUCTION` and `EF_RUNTIME` are now explicit and configurable.
* **Index name not tied to the embedding model.** Switching from MiniLM (384-d) to `text-embedding-3-small` (1536-d) would query a 384-d index with 1536-d vectors. The index and key prefix now include the model slug.
* **Deprecated `@app.on_event("startup")`** was replaced with a lifespan context manager.
* **`/health` raised a 500 when Redis was down** instead of reporting it. It now returns `503` with `{"status": "degraded", "redis": "unreachable"}` and also verifies that the RediSearch module is loaded.

## 4. Verification

| Check | How |
|---|---|
| Distance math, paraphrase hit, dissimilar miss | `pytest tests/test_semantic_cache.py -v` against Redis Stack and the real MiniLM model |
| Span hierarchy, tokens, cost, no orphans | `pytest tests/test_tracing.py -v` |
| Container health and sub-25ms hit budget | `pytest tests/test_health_e2e.py -v` (in-process, or `API_BASE_URL=<live url>`) |
| Real-model similarity numbers, draft vs. fixed verdict | `uv run python scripts/calibrate_threshold.py` |
| Non-root container | `docker compose exec api id` → `uid=10001(appuser)` |
| No secrets in image | `docker run --rm production-llmops-engine ls -la /app` (no `.env`) |
| Traces in Langfuse | Langfuse → Traces → `ops-assistant-request`: one trace per request, embedding nested under the cache lookup |

## 5. Takeaways

The AI draft got the shape right on the first pass: files, endpoints and libraries. The defects were all semantic: a backwards inequality, a context that silently does not propagate, a cache with no notion of what is safe to share, and a container that leaks its own secrets. None of them raises an exception, which is why each one is now pinned by a test, not just fixed.
