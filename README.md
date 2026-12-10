# Production LLMOps Engine

A production-hardened agent backend for an internal operations assistant ("OpsDesk"). It has four layers:

* a **Redis vector semantic cache** (RediSearch HNSW, cosine), so a paraphrased question is answered in milliseconds for $0;
* **distributed tracing with Langfuse** (OpenTelemetry): every request is one trace with nested cache, embedding, LLM, tool and cache-write spans, including tokens, latency and USD cost;
* a **tool-calling FastAPI agent** with a strict cache-bypass policy for temporal, personal and live-data questions;
* a **multi-stage, non-root Docker image** orchestrated with Docker Compose and deployed to Railway.

The **LLMOps Live Operations Cockpit** web UI at `/` (the spec's *FastAPI + HTML/Tailwind* option, served by the API so the whole system is one public container) shows cache hit/miss badges, live savings counters, and a trace drawer with the span waterfall and a deep link into Langfuse.

| | |
|---|---|
| **Live deployment** | https://production-llmops-engine-production-4625745a.up.railway.app |
| **Observability** | [Public Langfuse trace (cache miss, full waterfall)](https://us.cloud.langfuse.com/project/cmxi46txt03yxad0kciwnj8we/traces/bce083f905d6b6a42053b9909b8b418d) |
| **Video walkthrough** | `https://youtu.be/<id>` |

---

## Repository layout

```
production-llmops-engine/
├── Dockerfile                 # builder -> test -> runtime (non-root) stages
├── docker-compose.yml         # api + redis-stack-server (+ tests profile)
├── pyproject.toml             # uv project; CPU-only torch on Linux
├── .env.example
├── ai_prompt_log.md           # AI draft audit with before/after diffs
├── src/
│   ├── config.py              # typed settings & environment validation (pydantic-settings)
│   ├── cache/
│   │   ├── semantic_cache.py  # Redis vector similarity cache engine
│   │   ├── embeddings.py      # MiniLM (local) / text-embedding-3-small providers
│   │   └── policy.py          # cache-bypass rules (temporal, PII, personal state)
│   ├── telemetry/
│   │   ├── tracing.py         # Langfuse / OpenTelemetry tracing + local span recorder
│   │   ├── cost.py            # USD cost attribution per generation
│   │   └── metrics.py         # savings counters persisted in Redis
│   ├── agent/
│   │   ├── backend.py         # core agent logic & tool dispatcher
│   │   └── tools.py           # mock operations tools (policies, runbooks, live status)
│   ├── main.py                # FastAPI entrypoint: chat, health, metrics, traces
│   ├── app.py                 # web UI router (cockpit)
│   └── templates/cockpit.html
├── tests/
│   ├── test_semantic_cache.py # cache hit, miss, threshold, bypass, pollution guards
│   ├── test_tracing.py        # span hierarchy & context propagation
│   └── test_health_e2e.py     # container health & latency assertions
├── scripts/
│   └── calibrate_threshold.py # empirical similarity table for the 0.95 threshold
└── docs/
    ├── DEPLOYMENT.md          # Railway + Langfuse step-by-step
    └── ai_draft/              # unaudited AI first pass (kept for the audit)
```

---

## 1. System architecture

```mermaid
flowchart LR
    U([Client / Browser]) --> LB[Cloud Load Balancer<br/>Railway edge, TLS]
    LB --> API[FastAPI Application Container<br/>non-root, uvicorn]

    subgraph API_C [API container]
        API --> POL{Bypass policy<br/>force_refresh / temporal / PII}
        POL -- bypass --> LLM
        POL -- eligible --> SC[Semantic Cache Check<br/>embed MiniLM-L6-v2 -> KNN 1]
        SC <--> RS[(Redis Stack<br/>RediSearch HNSW COSINE)]
        SC -- "HIT: distance <= 0.05" --> HIT[Immediate Response<br/>~10-20 ms, $0]
        SC -- "MISS" --> LLM[LLM Gateway<br/>OpenAI chat + tools]
        LLM <--> TD[Tool Dispatch<br/>policies / runbooks / live status]
        LLM --> CU[Cache Update<br/>only if every tool was cacheable]
        CU --> RS
    end

    HIT --> U
    CU --> U
    API_C -. "async batch export (OTel)" .-> TEL[Asynchronous Telemetry Exporter]
    TEL -.-> LF[(Langfuse Observability Platform)]
```

**Request lifecycle:**

1. The bypass policy decides whether the query may touch the cache.
2. The query is normalised and embedded in-process (no network hop), then a KNN-1 search runs against the HNSW index.
3. On a **hit**, the cached answer is returned without calling the LLM.
4. On a **miss**, the agent loop calls the LLM, which may call tools. The final answer is written back with a 24 h TTL, but only when the question and every tool used were cacheable.
5. Spans are buffered in memory and exported to Langfuse by a background OpenTelemetry batch processor, so telemetry never sits on the request's critical path.

**Trace structure** (one trace per request):

```
ops-assistant-request                     agent       session_id, input, cache_hit, latency, cost
├── Semantic Cache Lookup                 retriever   similarity, distance, threshold, hit/miss/bypassed
│   ├── Embedding Generation              embedding   model, dimensions, duration
│   └── Vector KNN Search                 span        index, k, duration
├── LLM Generation                        generation  model, input/output tokens, USD cost, latency
├── Tool Execution: search_policies       tool        name, arguments, return payload, cacheable
├── LLM Generation                        generation
└── Cache Update                          span        key, TTL, overwrite
```

## 2. Containerization & deployment architecture

**Dockerfile** (three stages):

| Stage | Base | Purpose |
|---|---|---|
| `builder` | `ghcr.io/astral-sh/uv:python3.11-bookworm-slim` | `uv sync --no-dev` into `/app/.venv` (dependency layer cached separately from code). Downloads and **bakes the MiniLM model** into `/opt/models` so containers start offline with no cold download. |
| `test` | `builder` | Adds dev dependencies, `tests/` and `scripts/`. Used by `docker compose --profile test run --rm tests`. |
| `runtime` | `python:3.11-slim-bookworm` | Copies only `.venv`, the model and `src/`. Runs as **`appuser` (uid 10001)**, `HF_HUB_OFFLINE=1`, `HEALTHCHECK` on `/health`, honours the platform `$PORT`. |

**User permissions and secrets:** no `.env` is ever copied into an image (`.dockerignore`), and secrets arrive only as runtime environment variables. The runtime image has no compiler, no `uv` and no tests. PyTorch comes from the CPU-only wheel index on Linux, which keeps several GB of CUDA libraries out of the image.

**docker-compose.yml:**

| Service | Image | Networks | Notes |
|---|---|---|---|
| `api` | built `runtime` target | `frontend`, `backend` | Port 8000. `depends_on: redis (service_healthy)`, healthcheck on `/health`, `no-new-privileges`. |
| `redis` | `redis/redis-stack-server:latest` | `backend` only | AOF persistence on the `redis-data` volume, `redis-cli ping` healthcheck, bound to `127.0.0.1:6379` only (for host-side pytest). |
| `tests` (profile `test`) | built `test` target | `backend` | Waits for both services to be healthy, then runs `pytest -v` with `API_BASE_URL=http://api:8000`. |

**Cloud (Railway):** two services in one project, `redis` (the `redis/redis-stack-server` image with a volume and `--requirepass`) and `api` (built from this repo's Dockerfile). They talk over Railway's private network, and only the API gets a public domain. Full steps are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## 3. Semantic cache mathematical specification

**Embedding.** `sentence-transformers/all-MiniLM-L6-v2` produces 384-dimensional vectors. They are L2-normalised and stored as `FLOAT32` (384 × 4 = 1,536 bytes per vector). Queries are lowercased, whitespace-collapsed and stripped of trailing punctuation before embedding. The model runs in-process on CPU (about 5 to 15 ms per short query), which is what makes a sub-25 ms hit possible. A hosted embedding API would add 100 to 300 ms of network time to every lookup. `EMBEDDING_PROVIDER=openai` switches to `text-embedding-3-small` (1536-d), which gets its own index automatically.

**Distance vs. similarity.** For unit vectors $a, b$:

$$\text{similarity}(a,b) = \cos\theta = a \cdot b \qquad\qquad \text{distance}_{\text{RediSearch COSINE}}(a,b) = 1 - a \cdot b \in [0, 2]$$

The configured threshold is a **similarity**, $\tau = 0.95$. RediSearch returns a **distance** $d$, so a lookup is a hit iff

$$1 - d \ge \tau \iff d \le 1 - \tau = 0.05$$

Comparing $d \ge 0.95$ instead (the AI draft's bug) inverts the test: true paraphrases ($d \approx 0.01$) miss and unrelated queries ($d \approx 1$) hit.

**Index (HNSW).**

```
FT.CREATE idx:semantic_cache:<model-slug> ON HASH PREFIX 1 llmops:cache:<model-slug>:
  SCHEMA query TEXT  model TAG  created_at NUMERIC
         embedding VECTOR HNSW 12 TYPE FLOAT32 DIM 384 DISTANCE_METRIC COSINE
                                  M 16 EF_CONSTRUCTION 200 EF_RUNTIME 10
FT.SEARCH ... "*=>[KNN 1 @embedding $vec EF_RUNTIME $ef AS vector_distance]"
              SORTBY vector_distance ASC  DIALECT 2  PARAMS 4 vec <1536 bytes> ef 10
```

| Parameter | Value | Meaning |
|---|---|---|
| `M` | 16 | Max graph neighbours per node per layer. Higher means better recall and more memory (about `M × 2 × 4` bytes per vector per layer). |
| `EF_CONSTRUCTION` | 200 | Candidate list size while inserting. Higher means a better-quality graph and slower writes (writes happen only on misses). |
| `EF_RUNTIME` | 10 | Candidate list size at query time. For `k = 1` over a cache of this size, 10 gives effectively exact recall in well under 1 ms. |
| `DIM` | 384 | MiniLM-L6-v2 output size. |
| TTL | 86,400 s | Every entry expires after 24 h (`EXPIRE` set in the same `MULTI` as the `HSET`). |

**Why 0.95.** `scripts/calibrate_threshold.py` embeds labelled pairs (exact, close paraphrase, loose paraphrase, related-but-different intent, unrelated) and prints each similarity, distance and verdict. With sentence embeddings, close paraphrases that keep the wording ("How do I…" / "How can I…") score highest. Heavily reworded questions score lower, in the same range as *different questions about the same topic* ("reset my password" vs "reset my VPN connection"). A threshold low enough to catch loose rewrites would also start serving one question's answer to a different question. An answer to the wrong question is worse than a missed saving, so the cache keeps the strict 0.95 and accepts a lower hit rate in exchange for no false-positive collisions.

Calibration run (`scripts/calibrate_threshold.py`, all-MiniLM-L6-v2, threshold 0.95 → hit iff distance ≤ 0.05):

| Pair type | Example | Similarity | Distance | Fixed check | Draft's inverted check |
|---|---|---|---|---|---|
| exact | "How do I request access to the staging Kubernetes cluster?" ×2 | 1.0000 | 0.0000 | HIT | miss |
| case / punctuation | "How do I reset my password?" vs "how do i reset my password" | 1.0000 | 0.0000 | HIT | miss |
| close paraphrase | "How do I reset my password?" vs "How can I reset my password?" | 0.9915 | 0.0085 | HIT | miss |
| close paraphrase | "How do I request access…" vs "How can I request access…" | 0.9975 | 0.0025 | HIT | miss |
| loose paraphrase | "…reset my password?" vs "What are the steps to change my login password?" | 0.7516 | 0.2484 | miss | miss |
| loose paraphrase | "…staging Kubernetes cluster?" vs "What is the procedure to get permissions for the staging k8s environment?" | 0.6364 | 0.3636 | miss | miss |
| related, different intent | "…reset my password?" vs "How do I reset my VPN connection?" | 0.4248 | 0.5752 | miss | miss |
| dissimilar | "…reset my password?" vs "What is on the cafeteria lunch menu this Friday?" | −0.0106 | 1.0106 | miss | **HIT** |
| dissimilar | "…staging Kubernetes cluster?" vs "Summarise the redis failover runbook" | 0.1184 | 0.8816 | miss | miss |

Close paraphrases clear 0.95 with room to spare (0.99+). The loosest *same-intent* rewrite (0.75) scores barely above a *different-intent* question on the same topic (0.42 for the VPN reset), so a threshold low enough to catch loose rewrites would start serving wrong answers. The last column shows the AI draft's bug in action: it misses every genuine match and "hits" the completely unrelated cafeteria question.

**Cache-bypass policy** (`src/cache/policy.py`). Some queries never read or write the cache:

* `force_refresh` skips the lookup and overwrites the entry;
* temporal tokens (*now, today, current, latest, what time…*);
* PII (email, phone, SSN, credentials, employee ID);
* personal state (*my ticket / account / …*);
* live record IDs (`INC-1234`).

Answers that used a non-cacheable tool (`get_service_status`, `lookup_incident`) are not stored either.

## 4. Environment & secrets configuration

Copy `.env.example` to `.env`. `.env` is git-ignored and docker-ignored.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | yes (for misses) | none | Frontier model calls. Without it, cache hits still work and misses return `503`. |
| `OPENAI_MODEL` | no | `gpt-4o-mini` | Chat model; also selects the price row in `src/telemetry/cost.py`. |
| `REDIS_URL` | yes | `redis://redis:6379/0` | Redis Stack connection. Locally use `redis://localhost:6379/0`; on Railway use `redis://default:<pw>@redis.railway.internal:6379/0`. |
| `SEMANTIC_CACHE_THRESHOLD` | no | `0.95` | Cosine **similarity** threshold, validated to be in `[0.5, 1.0]`. |
| `CACHE_TTL_SECONDS` | no | `86400` | Entry lifetime. |
| `EMBEDDING_PROVIDER` | no | `local` | `local` (MiniLM in-process) or `openai`. |
| `EMBEDDING_MODEL` | no | `sentence-transformers/all-MiniLM-L6-v2` | Model name (also part of the index name). |
| `HNSW_M`, `HNSW_EF_CONSTRUCTION`, `HNSW_EF_RUNTIME` | no | `16`, `200`, `10` | Index tuning. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | for tracing | none | Langfuse project keys. If unset, tracing stays local (cockpit waterfall only). |
| `LANGFUSE_HOST` | no | `https://cloud.langfuse.com` | Use `https://us.cloud.langfuse.com` for a US-region project. (Langfuse's own snippets call this `LANGFUSE_BASE_URL`.) |
| `LANGFUSE_PROJECT_ID` | no | none | The id in your Langfuse project URL (`…/project/<id>/…`). Builds the cockpit's "Open trace in Langfuse" link locally. |
| `ADMIN_TOKEN` | no | unset | Enables `DELETE /api/cache` (header `X-Admin-Token`) for resetting demos. |
| `MODEL_PRICING_JSON` | no | none | Override prices, e.g. `{"gpt-4o-mini": [0.15, 0.60]}` (USD per 1M input/output tokens). |

All settings are parsed and validated once at startup by `src/config.py`. Keys are `SecretStr`, so they never appear in logs or in `/health`.

## 5. Local & cloud execution commands

**Prerequisites:** Docker Desktop, [uv](https://docs.astral.sh/uv/), and an OpenAI key (plus Langfuse keys for tracing).

```bash
git clone https://github.com/alexandra-cole/production-llmops-engine.git
cd production-llmops-engine
cp .env.example .env            # fill in OPENAI_API_KEY and the LANGFUSE_* keys

# 1) Full stack in containers
docker compose up --build -d
docker compose ps               # api and redis should both show (healthy)
curl -f http://localhost:8000/health
open http://localhost:8000      # LLMOps Live Operations Cockpit

# 2) Test suite inside containers (real Redis Stack + real MiniLM, fake LLM)
docker compose --profile test run --rm tests

# 3) ...or on the host against the compose Redis
uv sync
REDIS_URL=redis://localhost:6379/0 uv run pytest -v

# Threshold calibration table
uv run python scripts/calibrate_threshold.py
```

**Hot-reload development without Docker for the API:**

```bash
docker compose up -d redis
REDIS_URL=redis://localhost:6379/0 uv run uvicorn src.main:app --reload
```

**Cloud:** see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). In short: create a Railway project, add a `redis/redis-stack-server` service with a volume and password, then add the GitHub repo as a second service (it builds the Dockerfile) with the variables above, and generate a public domain. Verify with:

```bash
curl -f https://<your-app>.up.railway.app/health
API_BASE_URL=https://<your-app>.up.railway.app REDIS_URL=redis://localhost:6379/0 uv run pytest tests/test_health_e2e.py -v
```

**API reference:**

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/chat` | `{"message": str, "session_id": str, "force_refresh": bool}` → answer, `cached`, `similarity`, `latency_ms`, `cost_usd`, tokens, `trace_id`, `trace_url`, `waterfall`. |
| `GET` | `/health` | Redis ping, RediSearch module present, index size, model, tracing backend. Returns `503` if degraded. |
| `GET` | `/api/metrics` | Total queries, hit rate, latency saved, USD saved and spent, tokens saved. |
| `GET` | `/api/traces/{id}` | Span waterfall for one of the last 100 requests. |
| `DELETE` | `/api/cache` | Clear cache and counters (requires `ADMIN_TOKEN`). |
| `GET` | `/` | Cockpit UI. |

**Test suite** (12 tests; Redis Stack and the embedding model are real, the LLM is a deterministic fake):

| File | Tests |
|---|---|
| `test_semantic_cache.py` | 1 exact-match hit (> 0.99) · 2 paraphrase hit (≥ 0.95) · 3 dissimilar miss (< 0.80) · threshold is similarity, not distance · 4 force-refresh bypass and overwrite · temporal query never cached · live-tool answer never cached |
| `test_tracing.py` | 5 span context integrity (hierarchy, tokens, cost, non-zero latencies, no orphans) · cache-hit trace has no LLM span · context propagates through `to_thread` but not a raw executor |
| `test_health_e2e.py` | 6 container `/health` 200 with Redis connected (uses `API_BASE_URL` when set) · end-to-end hit latency under the 25 ms budget, plus the metrics counters |

## 6. AI audit log summary

The baseline was generated with an AI coding assistant from the course's sample prompt. The unmodified draft is kept in [`docs/ai_draft/`](docs/ai_draft/), and the full audit with before/after diffs is in [`ai_prompt_log.md`](ai_prompt_log.md). Key flaws found and fixed:

1. **Distance/similarity inversion (critical).** The draft compared RediSearch's cosine *distance* with `>= 0.95`, so paraphrases missed and unrelated queries hit. Fixed with `distance <= 1 - threshold`, isolated in `_is_hit()` and boundary-tested.
2. **Detached async spans (high).** `run_in_executor` dropped the OpenTelemetry context, so every embedding span became its own orphan trace. Fixed with `asyncio.to_thread` plus context-manager spans, and orphan detection in the tracer.
3. **Cache pollution (high).** Temporal, PII and live-tool answers were cached and shared across users. Fixed with a pre-lookup bypass policy and per-tool `cacheable` flags.
4. **Root container leaking `.env` into an image layer, with Redis public (critical).** Fixed with a multi-stage build, non-root `appuser`, `.dockerignore`, private Redis network and a password in the cloud.
5. **`force_refresh` never refreshed** the stale entry, because of random keys and no write-back. Fixed with deterministic keys and overwrite on refresh.
6. **Spec gaps.** There were no tool-execution spans and no USD cost. Fixed with a tool-calling agent loop and per-generation cost attribution.
