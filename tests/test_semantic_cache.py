"""Cache precision tests: exact hits, paraphrase hits, dissimilar misses,
threshold maths, force-refresh bypass, and the cache-pollution guards."""

from __future__ import annotations

import pytest

KUBE_Q = "How do I request access to the staging Kubernetes cluster?"
PASSWORD_Q = "How do I reset my password?"
PASSWORD_PARAPHRASE = "How can I reset my password?"
UNRELATED_Q = "What is on the cafeteria lunch menu this Friday?"


# --- Test 1 -----------------------------------------------------------------
async def test_exact_match_hit(cache):
    await cache.set(KUBE_Q, "Open a ServiceNow 'Platform Access' request...", tokens_used=412,
                    cost_usd=0.00031, latency_ms=1850.0, model="gpt-4o-mini")

    got = await cache.get(KUBE_Q)

    assert got is not None
    assert got["cached"] is True
    assert got["similarity"] > 0.99
    assert got["tokens_saved"] == 412
    assert got["response"].startswith("Open a ServiceNow")


# --- Test 2 -----------------------------------------------------------------
async def test_semantic_paraphrase_hit(cache):
    await cache.set(PASSWORD_Q, "Go to id.example.internal and choose 'Forgot password'.", tokens_used=300)

    found = await cache.lookup(PASSWORD_PARAPHRASE)

    assert found.hit is True, f"paraphrase similarity {found.similarity} below threshold"
    assert found.similarity >= 0.95
    assert found.similarity < 0.9999, "should be a genuine paraphrase, not a byte-identical string"
    assert found.matched_query == PASSWORD_Q
    assert found.distance == pytest.approx(1 - found.similarity, abs=1e-6)


# --- Test 3 -----------------------------------------------------------------
async def test_dissimilar_query_miss(cache):
    await cache.set(PASSWORD_Q, "Go to id.example.internal and choose 'Forgot password'.", tokens_used=300)

    found = await cache.lookup(UNRELATED_Q)

    assert found.hit is False
    assert found.similarity is not None and found.similarity < 0.80
    assert await cache.get(UNRELATED_Q) is None


async def test_threshold_is_similarity_not_distance(cache):
    """Guards the RediSearch distance/similarity inversion bug."""
    assert cache.threshold == 0.95
    assert cache.max_distance == pytest.approx(0.05)
    assert cache._is_hit(0.0)          # identical vectors
    assert cache._is_hit(0.05)         # exactly at the threshold
    assert not cache._is_hit(0.06)     # just outside
    assert not cache._is_hit(0.95)     # the inverted comparison would call this a hit


# --- Test 4 -----------------------------------------------------------------
async def test_force_refresh_bypass(backend, fake_llm):
    first = await backend.chat(KUBE_Q, "s-refresh")
    assert first.cached is False and first.cache_stored is True
    assert fake_llm.calls == 2  # tool call + final answer

    second = await backend.chat(KUBE_Q, "s-refresh")
    assert second.cached is True
    assert fake_llm.calls == 2  # served from Redis, no LLM call

    third = await backend.chat(KUBE_Q, "s-refresh", force_refresh=True)
    assert third.cached is False
    assert third.bypass_reason == "force_refresh"
    assert third.cache_lookup_ms is None  # lookup skipped entirely
    assert fake_llm.calls == 4            # fresh generation happened
    assert third.response != first.response

    fourth = await backend.chat(KUBE_Q, "s-refresh")
    assert fourth.cached is True
    assert fourth.response == third.response  # refreshed answer replaced the stale one


async def test_temporal_query_is_never_cached(backend, fake_llm):
    q = "What time is it right now?"
    r1 = await backend.chat(q, "s-temporal")
    r2 = await backend.chat(q, "s-temporal")

    assert r1.bypass_reason and r1.bypass_reason.startswith("temporal token")
    assert r1.cache_stored is False and r2.cached is False
    assert fake_llm.calls == 2
    assert await backend.cache.get(q) is None


async def test_live_tool_answers_are_not_cached(backend, fake_llm):
    q = "Is the payments service status healthy?"
    r = await backend.chat(q, "s-live")

    assert [t["tool"] for t in r.tool_calls] == ["get_service_status"]
    assert r.cache_stored is False
    assert "non-cacheable" in (r.not_stored_reason or "")
    assert await backend.cache.get(q) is None
