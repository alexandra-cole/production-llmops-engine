# Deployment Guide: Langfuse + Railway

Plan for about 30 minutes. The first Railway build takes 5 to 8 minutes because it downloads PyTorch (CPU) and bakes the embedding model.

---

## Part A: Langfuse (observability)

1. Sign up at **https://cloud.langfuse.com** (EU) or **https://us.cloud.langfuse.com** (US). Pick one and remember it, because the keys only work on that host.
2. Create an organization, then a project named `production-llmops-engine`.
3. Go to **Project Settings → API Keys → Create new API keys**. Copy:
   * Secret key `sk-lf-…` → `LANGFUSE_SECRET_KEY` (shown once)
   * Public key `pk-lf-…` → `LANGFUSE_PUBLIC_KEY`. Copy it from the **Public Key column of the API keys table** with its copy icon. Langfuse's generated `.env` snippet may show the *project id* (e.g. `cmx…`) in that slot instead, and with that value no traces arrive.
   * Host → `LANGFUSE_HOST` (`https://cloud.langfuse.com` or `https://us.cloud.langfuse.com`; Langfuse's snippet calls it `LANGFUSE_BASE_URL`)
   * Project id (the part after `/project/` in the browser's address bar) → `LANGFUSE_PROJECT_ID`
4. Put the four values in your local `.env`.
5. Smoke test locally: `docker compose up --build -d`, send one question in the cockpit at http://localhost:8000, then open Langfuse → **Tracing → Traces**. An `ops-assistant-request` trace should appear within a few seconds. In the cockpit, the status pill should read `tracing: langfuse`.

**For the submission's "Observability Dashboard URL":** open a trace in Langfuse, click **Share** (globe icon) to make that single trace public, and copy its URL. Also save screenshots of a cache-miss and a cache-hit trace into `docs/images/` and commit them.

---

## Part B: Railway (cloud deployment)

### 1. Push the repo to GitHub

```bash
git init && git add . && git commit -m "Production LLMOps engine"
git branch -M main
git remote add origin https://github.com/alexandra-cole/production-llmops-engine.git
git push -u origin main
```

Optional but recommended: run `uv lock` locally first and commit `uv.lock`, so the cloud build installs exactly the versions you tested.

### 2. Create the project and the Redis Stack service

1. https://railway.com → **New Project → Empty Project**.
2. **+ Create → Docker Image** → `redis/redis-stack-server:latest`. Rename the service to **`redis`** (the API's variables below reference this name).
3. In the `redis` service, open **Variables** and add:

   | Name | Value |
   |---|---|
   | `REDIS_PASSWORD` | a long random string (e.g. from `openssl rand -hex 24`) |
   | `REDIS_ARGS` | `--requirepass ${{REDIS_PASSWORD}} --appendonly yes --bind 0.0.0.0 ::` |

   `--bind 0.0.0.0 ::` makes Redis listen on IPv4 and IPv6, which Railway's private network needs. Don't use the `*` wildcard form: the image's entrypoint passes `REDIS_ARGS` through the shell unquoted, so `*` gets expanded into file names and Redis listens on the wrong addresses.
4. Right-click the service → **Attach Volume**, mount path **`/data`**. This keeps the cache across redeploys.
5. Do **not** generate a public domain for Redis. Only the API should be reachable from the internet.

> Use the `redis/redis-stack-server` image, not Railway's one-click "Redis" database. The one-click database is plain Redis without the RediSearch module, so `FT.CREATE` fails with `unknown command`.

### 3. Create the API service

1. **+ Create → GitHub Repo** → `alexandra-cole/production-llmops-engine`. Railway detects the `Dockerfile` and builds its last stage (`runtime`).
2. In **Variables**, add:

   | Name | Value |
   |---|---|
   | `OPENAI_API_KEY` | your key |
   | `OPENAI_MODEL` | `gpt-4o-mini` |
   | `REDIS_URL` | `redis://default:${{redis.REDIS_PASSWORD}}@${{redis.RAILWAY_PRIVATE_DOMAIN}}:6379/0` |
   | `SEMANTIC_CACHE_THRESHOLD` | `0.95` |
   | `LANGFUSE_PUBLIC_KEY` | `pk-lf-…` (from the API keys table) |
   | `LANGFUSE_SECRET_KEY` | `sk-lf-…` |
   | `LANGFUSE_HOST` | `https://cloud.langfuse.com` (or the US host) |
   | `LANGFUSE_PROJECT_ID` | the id after `/project/` in your Langfuse URL |
   | `ENVIRONMENT` | `production` |
   | `PORT` | `8000` (pins the port so it matches the domain's target port and the healthcheck) |
   | `ADMIN_TOKEN` | optional: any random string, lets you reset the demo |

   The container listens on `$PORT`. Railway would otherwise pick its own port (8080), which wouldn't match a domain created with target port 8000, so `PORT=8000` is set explicitly.
3. **Settings → Deploy → Healthcheck Path** = `/health`.
4. **Settings → Networking → Generate Domain**. You get `https://<something>.up.railway.app`. If Railway asks for a port, enter `8000`.
5. Memory: PyTorch plus MiniLM uses about 600 to 900 MB of RAM, which the Hobby plan allows. If the service restarts with an out-of-memory error, raise the memory limit in **Settings → Resources**.

### 4. Verify the live deployment

```bash
export APP=https://<something>.up.railway.app
curl -s $APP/health | python -m json.tool     # status ok, redis connected, redis_search true, tracing_backend langfuse

curl -s -X POST $APP/api/chat -H 'content-type: application/json' \
  -d '{"message":"How do I request access to the staging Kubernetes cluster?","session_id":"smoke"}' | python -m json.tool | head -20
# send the paraphrase -> "cached": true, latency_ms in the low tens
curl -s -X POST $APP/api/chat -H 'content-type: application/json' \
  -d '{"message":"How can I request access to the staging Kubernetes cluster?","session_id":"smoke"}' | python -m json.tool | head -12
```

Then open `$APP` in the browser (the cockpit) and check that the traces appear in Langfuse.

Optional: run the health test against the cloud URL. Local Redis must be up, because the suite's other fixtures use it.

```bash
docker compose up -d redis
API_BASE_URL=$APP REDIS_URL=redis://localhost:6379/0 uv run pytest tests/test_health_e2e.py -v
```

### 5. Reset the demo before recording (optional)

```bash
curl -X DELETE $APP/api/cache -H "X-Admin-Token: <ADMIN_TOKEN>"
```

This clears the cached answers and zeroes the savings counters, so the video starts from a cold cache.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `/health` → `503`, `redis: unreachable`, or "Redis index not ready at startup" with a connection traceback | `REDIS_URL` is wrong or Redis isn't listening on the private network. Check that the service is named `redis`, that `REDIS_ARGS` ends in `--bind 0.0.0.0 ::`, and that the password matches. |
| Healthcheck fails with `connection refused` on port 8080 | The app is on Railway's default port. Add `PORT=8000` to the API service variables. |
| `unknown command 'FT.INFO'` / `FT.CREATE` in the logs | You're on plain Redis. Use the `redis/redis-stack-server` image. |
| `NOAUTH Authentication required` | `REDIS_URL` is missing `default:<password>@`. |
| Cockpit shows `tracing: local` | The Langfuse keys aren't set on the API service, or they contain the `your_…` placeholders. |
| Traces never show up in Langfuse | Public key isn't the `pk-lf-…` value from the API keys table, or `LANGFUSE_HOST` region doesn't match the project (EU keys on the US host, or the reverse). |
| No "Open trace in Langfuse" link | Set `LANGFUSE_PROJECT_ID`. |
| Cache miss returns `503 OPENAI_API_KEY is not configured` | Set `OPENAI_API_KEY` on the API service and redeploy. |
| First hit after a deploy is slower | The first query warms the CPU caches. Hits settle at their normal latency after one or two queries. |
| Build is very slow or huge | Make sure `pyproject.toml` still contains the `pytorch-cpu` index block, otherwise Linux pulls CUDA wheels. |

## Alternative: Option B (any VM with Docker)

On an AWS EC2 / GCP / DigitalOcean VM with Docker installed:

```bash
git clone https://github.com/alexandra-cole/production-llmops-engine.git && cd production-llmops-engine
cp .env.example .env && nano .env
docker compose up --build -d
```

Put a TLS reverse proxy (Caddy or nginx) in front of port 8000, and keep 6379 closed in the security group. The compose file already binds Redis to `127.0.0.1` only.
