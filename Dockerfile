# =============================================================================
# Stage 1 - builder: resolve + install dependencies with uv, bake the model
# =============================================================================
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/models \
    SENTENCE_TRANSFORMERS_HOME=/opt/models

WORKDIR /app

# Dependency layer first (cached unless pyproject/uv.lock change).
# uv.lock* is optional: if it is missing uv resolves and locks inside the build.
COPY pyproject.toml uv.lock* ./
RUN uv sync --no-dev --no-install-project

# Bake the embedding model into the image: no Hugging Face download at
# container start, no cold-start latency, works with egress restrictions.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN /app/.venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}', device='cpu')"

# =============================================================================
# Stage 2 - test: same deps + pytest, used by `docker compose --profile test`
# =============================================================================
FROM builder AS test
RUN uv sync --no-install-project
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
CMD ["pytest", "-v"]

# =============================================================================
# Stage 3 - runtime: slim image, no build tools, non-root user
# =============================================================================
FROM python:3.11-slim-bookworm AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/models \
    SENTENCE_TRANSFORMERS_HOME=/opt/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    ENVIRONMENT=production \
    PORT=8000

# Unprivileged service account (fixed uid so volume permissions are predictable)
RUN groupadd --system --gid 10001 appuser \
 && useradd --system --uid 10001 --gid appuser --home-dir /app --shell /usr/sbin/nologin appuser

WORKDIR /app
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /opt/models /opt/models
COPY --chown=appuser:appuser src ./src

# Secrets are injected at runtime (env vars / platform secrets) - never baked.
# .dockerignore keeps .env, .venv, __pycache__, docs and .git out of the build
# context, and this stage copies only src/ (no tests, no scripts).
USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)" || exit 1

# Shell form via `sh -c` so the platform-provided $PORT (Railway/Render) is honoured.
CMD ["sh", "-c", "exec uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
