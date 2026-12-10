"""Distributed tracing tests: span hierarchy, token/latency attribution and
trace-context propagation across threads."""

from __future__ import annotations

import asyncio

KUBE_Q = "How do I request access to the staging Kubernetes cluster?"


# --- Test 5 -----------------------------------------------------------------
async def test_span_context_integrity(backend, tracer):
    result = await backend.chat(KUBE_Q, "trace-session")
    root = tracer.get_trace(result.trace_id)
    assert root is not None and root.name == "ops-assistant-request"
    assert root.attributes["session_id"] == "trace-session"

    # Root -> ordered children: cache check, LLM, tool, LLM, cache write
    assert [c.name for c in root.children] == [
        "Semantic Cache Lookup",
        "LLM Generation",
        "Tool Execution: search_policies",
        "LLM Generation",
        "Cache Update",
    ]

    # The embedding runs in a worker thread; it must still nest under the lookup.
    lookup = root.children[0]
    assert [c.name for c in lookup.children] == ["Embedding Generation", "Vector KNN Search"]
    assert lookup.attributes["status"] == "miss"

    generations = root.find("LLM Generation")
    assert len(generations) == 2
    for gen in generations:
        assert gen.attributes["usage_details"]["input"] > 0
        assert gen.attributes["usage_details"]["output"] > 0
        assert gen.attributes["cost_details"]["total"] > 0
        assert gen.duration_ms > 0

    tool = root.find("Tool Execution")[0]
    assert tool.attributes["tool"] == "search_policies"
    assert tool.attributes["cacheable"] is True
    assert "results" in tool.attributes["output"]

    for row in result.waterfall:
        assert row["duration_ms"] > 0, f"span {row['name']} has zero latency"
    assert result.tokens["total"] == result.tokens["prompt"] + result.tokens["completion"] > 0
    assert tracer.orphaned_spans == []


async def test_cache_hit_trace_skips_llm(backend, tracer):
    await backend.chat(KUBE_Q, "hit-session")
    hit = await backend.chat("How can I request access to the staging Kubernetes cluster?", "hit-session")
    root = tracer.get_trace(hit.trace_id)

    assert hit.cached is True
    assert [c.name for c in root.children] == ["Semantic Cache Lookup"]
    assert root.children[0].attributes["status"] == "hit"
    assert root.find("LLM Generation") == []
    assert hit.cost_usd == 0.0 and hit.tokens_saved > 0


async def test_context_propagation_across_threads(tracer):
    """asyncio.to_thread copies contextvars (span nests); a raw
    run_in_executor does not (span is orphaned). This is the detached-span
    anti-pattern found in the AI draft."""

    def work(name: str) -> None:
        with tracer.span(name):
            pass

    with tracer.trace("propagation-check", session_id="ctx") as trace:
        await asyncio.to_thread(work, "propagated")
        await asyncio.get_running_loop().run_in_executor(None, work, "leaked")

    assert [c.name for c in trace.record.children] == ["propagated"]
    assert [s.name for s in tracer.orphaned_spans] == ["leaked"]
