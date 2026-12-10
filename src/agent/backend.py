"""Core agent logic: cache-first request lifecycle + tool-calling LLM loop.

Request lifecycle (one root trace per call)::

    POST /api/chat
      -> bypass policy (force_refresh / temporal / PII / personal state)
      -> Semantic Cache Lookup (embed -> KNN(1) -> similarity >= threshold?)
           HIT  -> return cached answer (no LLM call, $0)
           MISS -> LLM Generation <-> Tool Execution (up to AGENT_MAX_STEPS)
                -> Cache Update (only if every tool used was cacheable)
      -> metrics counters
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from ..cache.policy import evaluate_bypass
from ..cache.semantic_cache import CacheLookup, SemanticCache
from ..telemetry.cost import cost_usd
from ..telemetry.metrics import MetricsStore
from ..telemetry.tracing import Tracer
from .tools import TOOL_REGISTRY, TOOL_SCHEMAS, dispatch

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are OpsDesk, the internal operations assistant for an enterprise engineering org. "
    "Answer questions about technical policies, look up live service and incident data, and "
    "summarise runbooks. Always ground policy answers in the search_policies or get_runbook "
    "tools; use get_service_status / lookup_incident for live data. Be concise: a short "
    "answer, then numbered steps when there is a procedure."
)


class LLMUnavailableError(RuntimeError):
    pass


@dataclass
class ChatResult:
    response: str
    cached: bool
    session_id: str
    trace_id: str
    trace_url: str | None
    latency_ms: float
    cost_usd: float
    model: str
    similarity: float | None = None
    distance: float | None = None
    threshold: float = 0.95
    matched_query: str | None = None
    cache_lookup_ms: float | None = None
    bypass_reason: str | None = None
    cache_stored: bool = False
    not_stored_reason: str | None = None
    tokens: dict[str, int] = field(default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0})
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0
    latency_saved_ms: float = 0.0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    waterfall: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentBackend:
    def __init__(self, *, cache: SemanticCache, tracer: Tracer, metrics: MetricsStore,
                 llm_client: Any | None, model: str, temperature: float = 0.2,
                 max_steps: int = 4) -> None:
        self.cache = cache
        self.tracer = tracer
        self.metrics = metrics
        self.llm = llm_client
        self.model = model
        self.temperature = temperature
        self.max_steps = max_steps

    # ------------------------------------------------------------------ chat
    async def chat(self, message: str, session_id: str, force_refresh: bool = False) -> ChatResult:
        t0 = time.perf_counter()
        with self.tracer.trace("ops-assistant-request", session_id=session_id, input=message,
                               metadata={"force_refresh": force_refresh}) as trace:
            # 1) bypass policy -----------------------------------------------
            if force_refresh:
                bypass_reason: str | None = "force_refresh"
            else:
                bypass_reason = evaluate_bypass(message).reason

            # 2) semantic cache lookup ----------------------------------------
            lookup: CacheLookup | None = None
            with self.tracer.span("Semantic Cache Lookup", as_type="retriever", input=message,
                                  metadata={"threshold": self.cache.threshold,
                                            "max_distance": self.cache.max_distance}) as cs:
                if bypass_reason:
                    cs.update(metadata={"status": "bypassed", "bypass_reason": bypass_reason})
                else:
                    lookup = await self.cache.lookup(message)
                    cs.update(
                        output={"hit": lookup.hit, "similarity": lookup.similarity,
                                "matched_query": lookup.matched_query},
                        metadata={"status": "hit" if lookup.hit else "miss",
                                  "similarity": lookup.similarity, "distance": lookup.distance,
                                  "duration_ms": round(lookup.lookup_ms, 3)},
                    )

            # 3a) HIT -------------------------------------------------------
            if lookup is not None and lookup.hit:
                latency_ms = (time.perf_counter() - t0) * 1000
                result = ChatResult(
                    response=lookup.response or "",
                    cached=True,
                    session_id=session_id,
                    trace_id=trace.trace_id,
                    trace_url=None,
                    latency_ms=round(latency_ms, 3),
                    cost_usd=0.0,
                    model=lookup.model or self.model,
                    similarity=lookup.similarity,
                    distance=lookup.distance,
                    threshold=self.cache.threshold,
                    matched_query=lookup.matched_query,
                    cache_lookup_ms=round(lookup.lookup_ms, 3),
                    tokens_saved=lookup.tokens_saved,
                    cost_saved_usd=lookup.cost_saved_usd,
                    latency_saved_ms=round(max(0.0, lookup.original_latency_ms - latency_ms), 3),
                )
                trace.update(output=result.response,
                             metadata={"cache_hit": True, "similarity": lookup.similarity,
                                       "latency_ms": result.latency_ms, "cost_usd": 0.0})
            # 3b) MISS / BYPASS --------------------------------------------
            else:
                run = await self._run_agent(message)
                latency_ms = (time.perf_counter() - t0) * 1000
                stored, not_stored = False, None
                if bypass_reason and bypass_reason != "force_refresh":
                    not_stored = f"bypass policy: {bypass_reason}"
                elif not run["cacheable"]:
                    not_stored = "answer used live (non-cacheable) tool data"
                else:
                    with self.tracer.span("Cache Update", metadata={"ttl_seconds": self.cache.ttl_seconds}) as us:
                        key = await self.cache.set(
                            message, run["response"], run["tokens"]["total"],
                            cost_usd=run["cost_usd"], latency_ms=latency_ms, model=self.model,
                        )
                        us.update(metadata={"key": key, "overwrite": force_refresh})
                    stored = True
                result = ChatResult(
                    response=run["response"],
                    cached=False,
                    session_id=session_id,
                    trace_id=trace.trace_id,
                    trace_url=None,
                    latency_ms=round(latency_ms, 3),
                    cost_usd=run["cost_usd"],
                    model=self.model,
                    similarity=lookup.similarity if lookup else None,
                    distance=lookup.distance if lookup else None,
                    threshold=self.cache.threshold,
                    matched_query=lookup.matched_query if lookup else None,
                    cache_lookup_ms=round(lookup.lookup_ms, 3) if lookup else None,
                    bypass_reason=bypass_reason,
                    cache_stored=stored,
                    not_stored_reason=not_stored,
                    tokens=run["tokens"],
                    tool_calls=run["tool_calls"],
                )
                trace.update(output=result.response,
                             metadata={"cache_hit": False, "bypass_reason": bypass_reason,
                                       "cache_stored": stored, "latency_ms": result.latency_ms,
                                       "cost_usd": result.cost_usd, "tokens": run["tokens"]})

        result.waterfall = trace.record.waterfall()
        await self.metrics.record(
            cached=result.cached, bypassed=bool(result.bypass_reason), latency_ms=result.latency_ms,
            cost_usd=result.cost_usd, latency_saved_ms=result.latency_saved_ms,
            cost_saved_usd=result.cost_saved_usd, tokens_saved=result.tokens_saved,
        )
        result.trace_url = await asyncio.to_thread(self.tracer.trace_url, result.trace_id)
        return result

    # ----------------------------------------------------------- agent loop
    async def _run_agent(self, message: str) -> dict[str, Any]:
        if self.llm is None:
            raise LLMUnavailableError("OPENAI_API_KEY is not configured; cache misses cannot be answered")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]
        totals = {"prompt": 0, "completion": 0, "total": 0}
        total_cost = 0.0
        tool_calls: list[dict[str, Any]] = []
        cacheable = True
        final_text = ""

        for step in range(1, self.max_steps + 1):
            last_step = step == self.max_steps
            with self.tracer.span("LLM Generation", as_type="generation", model=self.model,
                                  input=messages, metadata={"step": step}) as gen:
                t = time.perf_counter()
                resp = await self.llm.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=TOOL_SCHEMAS,
                    tool_choice="none" if last_step else "auto",
                    temperature=self.temperature,
                )
                llm_ms = (time.perf_counter() - t) * 1000
                usage = getattr(resp, "usage", None)
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = cost_usd(self.model, p_tok, c_tok)
                msg = resp.choices[0].message
                calls = list(getattr(msg, "tool_calls", None) or [])
                gen.update(
                    output=msg.content if not calls else
                    [{"tool": c.function.name, "arguments": c.function.arguments} for c in calls],
                    usage_details={"input": p_tok, "output": c_tok, "total": p_tok + c_tok},
                    cost_details=cost,
                    metadata={"latency_ms": round(llm_ms, 3), "prompt_tokens": p_tok,
                              "completion_tokens": c_tok, "cost_usd": cost["total"],
                              "finish_reason": getattr(resp.choices[0], "finish_reason", None)},
                )
            totals["prompt"] += p_tok
            totals["completion"] += c_tok
            totals["total"] += p_tok + c_tok
            total_cost += cost["total"]

            if not calls:
                final_text = (msg.content or "").strip()
                break

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in calls
                ],
            })
            for c in calls:
                name = c.function.name
                with self.tracer.span(f"Tool Execution: {name}", as_type="tool",
                                      input={"tool": name, "arguments": c.function.arguments}) as ts:
                    t = time.perf_counter()
                    payload, tool_cacheable = await asyncio.to_thread(dispatch, name, c.function.arguments)
                    tool_ms = (time.perf_counter() - t) * 1000
                    ts.update(output=payload, metadata={"tool": name, "cacheable": tool_cacheable,
                                                        "latency_ms": round(tool_ms, 3)})
                cacheable = cacheable and tool_cacheable
                tool_calls.append({"tool": name, "arguments": c.function.arguments,
                                   "cacheable": tool_cacheable})
                messages.append({"role": "tool", "tool_call_id": c.id,
                                 "content": json.dumps(payload)[:8000]})

        if not final_text:
            final_text = "I couldn't complete that request. Please rephrase or try again."
            cacheable = False

        return {
            "response": final_text,
            "tokens": totals,
            "cost_usd": round(total_cost, 8),
            "tool_calls": tool_calls,
            "cacheable": cacheable,
        }


__all__ = ["AgentBackend", "ChatResult", "LLMUnavailableError", "TOOL_REGISTRY"]
