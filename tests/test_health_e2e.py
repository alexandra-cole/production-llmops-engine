"""Container health + end-to-end latency assertions.

If API_BASE_URL is set (e.g. inside `docker compose --profile test`, or
pointed at the live cloud URL) the health check hits that running container
over HTTP. Otherwise the app is booted in-process against the same Redis.
"""

from __future__ import annotations

import os

import httpx
import pytest
import redis
from fastapi.testclient import TestClient

from src.main import create_app
from src.telemetry.tracing import Tracer
from tests.conftest import FakeLLM

API_BASE_URL = os.getenv("API_BASE_URL")


@pytest.fixture
def client(test_settings, embedder):
    app = create_app(settings=test_settings, llm_client=FakeLLM(), embedder=embedder, tracer=Tracer(None))
    with TestClient(app) as c:
        index_name = app.state.cache.index_name
        yield c
    # drop this test's index + documents and its metrics hash
    r = redis.Redis.from_url(test_settings.redis_url)
    try:
        r.ft(index_name).dropindex(delete_documents=True)
    except redis.ResponseError:
        pass
    r.delete(test_settings.metrics_key)
    r.close()


# --- Test 6 -----------------------------------------------------------------
def test_container_health_endpoint(client):
    if API_BASE_URL:
        resp = httpx.get(f"{API_BASE_URL.rstrip('/')}/health", timeout=10)
    else:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["redis"] == "connected"
    assert body["redis_search"] is True
    assert body["check_ms"] < 500


def test_e2e_cache_hit_latency_budget(client, test_settings):
    q = "How do I request access to the staging Kubernetes cluster?"
    miss = client.post("/api/chat", json={"message": q, "session_id": "e2e"})
    assert miss.status_code == 200 and miss.json()["cached"] is False

    # a few hits; the median must sit inside the sub-25ms budget
    latencies = []
    for _ in range(5):
        hit = client.post("/api/chat", json={"message": "How can I request access to the staging Kubernetes cluster?",
                                             "session_id": "e2e"})
        assert hit.status_code == 200
        body = hit.json()
        assert body["cached"] is True and body["cost_usd"] == 0.0
        latencies.append(body["latency_ms"])
    latencies.sort()
    assert latencies[len(latencies) // 2] < test_settings.hit_latency_budget_ms, latencies

    m = client.get("/api/metrics").json()
    assert m["total_queries"] == 6 and m["cache_hits"] == 5
    assert m["cost_saved_usd"] > 0 and m["latency_saved_seconds"] > 0
