# Video Walkthrough Script (target 6:00; must be 5:00 to 7:00)

**Setup before recording**

* Webcam overlay on and visible for the **entire** recording (this is a rubric requirement). If you record narration separately and merge it later, the screen capture still needs the webcam overlay.
* Reset the demo: `curl -X DELETE $APP/api/cache -H "X-Admin-Token: …"`
* Have these tabs ready: GitHub repo (README), VS Code (`docker-compose.yml`, `Dockerfile`, `ai_prompt_log.md`, `semantic_cache.py`), the live cockpit (`https://<app>.up.railway.app`), the Langfuse Traces page, and a terminal in the repo with Redis up (`docker compose up -d redis`).
* Run `uv run python scripts/calibrate_threshold.py` once beforehand so the output is on screen.
* Zoom the browser and editor to about 125% so text is readable at 1080p.

| # | Segment | Time | Running total |
|---|---|---|---|
| 1 | Architecture & infrastructure | 1:00 | 1:00 |
| 2 | AI code generation & audit | 1:30 | 2:30 |
| 3 | Live demo: semantic caching | 1:30 | 4:00 |
| 4 | Observability deep-dive | 1:30 | 5:30 |
| 5 | QA tests & container health | 0:30 | 6:00 |

---

## 1. Architecture & infrastructure overview (~1:00)

**Show:** README Mermaid diagram → `docker-compose.yml` → `Dockerfile`

> "This is my production LLMOps engine: an internal operations assistant with a Redis semantic cache, Langfuse distributed tracing, and a containerized FastAPI backend deployed on Railway.
>
> A request comes into FastAPI. A bypass policy runs first. If the query is eligible, I embed it in-process with MiniLM and run a one-nearest-neighbour search on a RediSearch HNSW index. A hit returns immediately for zero dollars. A miss goes to the LLM agent, which can call tools, and the answer is written back to the cache with a 24-hour TTL.
>
> The compose file runs two services: the API on the frontend and backend networks, and Redis Stack on the backend network only, with health checks and a persistent volume. The Dockerfile has three stages: a uv builder that also bakes the embedding model into the image, a test stage, and a slim runtime stage that runs as a non-root user, uid 10001, with no secrets in any layer."

## 2. AI code generation & audit review (~1:30)

**Show:** `ai_prompt_log.md` (prompt section, then the findings table, then the F1 and F2 diffs) → calibration output in the terminal

> "I generated the baseline with an AI coding assistant from the sample prompt. The draft is preserved in `docs/ai_draft`. It ran and looked right, but the audit found seven issues. I'll walk through the two that matter most.
>
> **First, a distance/similarity inversion.** RediSearch's cosine metric returns a distance, one minus similarity. The draft compared that distance against 0.95 as if it were a similarity. *(point at the diff)* So a real paraphrase with distance 0.01 missed, and an unrelated query near distance 1 hit and got someone else's answer. Here's the calibration script on the real model: the 'draft' column misses every paraphrase and hits only unrelated pairs. The fix is `distance <= 1 - threshold`, isolated in `_is_hit` and tested at the boundary.
>
> **Second, detached async spans.** The draft ran the embedding model with `run_in_executor`, which doesn't copy the trace context to the worker thread. In Langfuse every embedding became its own orphan trace. I switched to `asyncio.to_thread`, which does copy the context, and the tracer now counts orphaned spans so a test fails if this regresses.
>
> The audit also fixed cache pollution, where 'what time is it' and live-status answers were cached for everyone, and a Dockerfile that ran as root and copied the `.env` file into the image."

## 3. Live demonstration: semantic caching in action (~1:30)

**Show:** the live cockpit on the Railway URL (point at the address bar once)

> "This is the live deployment on Railway. Counters are at zero."

1. Type **"How do I request access to the staging Kubernetes cluster?"** and send.
   > "Cache miss. About *N* seconds end to end, *X* tokens, a fraction of a cent. The drawer shows the agent called the `search_policies` tool, and the nearest cached similarity is empty because the cache is cold."
2. Send **"How can I request access to the staging Kubernetes cluster?"**
   > "A paraphrase, and it's a cache hit from the Redis vector store in *N* milliseconds, zero dollars, cosine similarity *0.9x*, above the 0.95 line on this gauge. The counters now show latency and dollars saved."
3. (Optional, 10 s) Send **"What time is it right now?"**
   > "The bypass policy catches the temporal token, so this is never cached."
4. Tick **Force Cache Bypass** and resend the paraphrase.
   > "Force bypass skips the lookup, regenerates the answer, and overwrites the stale entry. That's how an operator refreshes outdated data."

## 4. Live observability & distributed tracing (~1:30)

**Show:** click **Open trace in Langfuse ↗** in the drawer (or Langfuse → Traces)

> "Every request is one trace in Langfuse."

1. Open the **cache-miss** trace.
   > "The root span is `ops-assistant-request` with my session ID. Underneath, in order: Semantic Cache Lookup, with Embedding Generation and Vector KNN Search nested inside it, which proves the thread context propagates. Then LLM Generation, the tool execution with its arguments and payload, a second LLM Generation, and Cache Update."
2. Click an **LLM Generation** span.
   > "Model name, prompt tokens versus completion tokens, latency, and the USD cost calculated from the token counts."
3. Open the **cache-hit** trace.
   > "The hit has a single lookup span with similarity and distance, no LLM call, and total latency in milliseconds. The cost of the request is visible per trace."

## 5. QA test suite & container health (~0:30)

**Show:** terminal

```bash
docker compose --profile test run --rm tests
# or: REDIS_URL=redis://localhost:6379/0 uv run pytest -v
```

> "Finally, twelve pytest tests against real Redis Stack and the real embedding model: exact hits, paraphrase hits, dissimilar misses, the threshold maths, force-refresh, the pollution guards, span context integrity, and the container health endpoint. All passing. Thanks for watching."

---

**Timing tips:** rehearse once with a stopwatch. Segments 2 and 4 are where people run long. If you're over 7:00, drop the optional temporal-query step and shorten the Dockerfile description.
