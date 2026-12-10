"""Running savings counters, persisted in a Redis hash so they survive
restarts and are shared by every API replica."""

from __future__ import annotations

from typing import Any

from redis.asyncio import Redis


class MetricsStore:
    def __init__(self, redis: Redis, key: str = "llmops:metrics") -> None:
        self.redis = redis
        self.key = key

    async def record(self, *, cached: bool, bypassed: bool, latency_ms: float,
                     cost_usd: float, latency_saved_ms: float = 0.0,
                     cost_saved_usd: float = 0.0, tokens_saved: int = 0) -> None:
        async with self.redis.pipeline(transaction=True) as p:
            p.hincrby(self.key, "total_queries", 1)
            p.hincrby(self.key, "cache_hits" if cached else "cache_misses", 1)
            if bypassed:
                p.hincrby(self.key, "bypassed", 1)
            p.hincrbyfloat(self.key, "latency_total_ms", float(latency_ms))
            p.hincrbyfloat(self.key, "cost_spent_usd", float(cost_usd))
            if cached:
                p.hincrbyfloat(self.key, "latency_saved_ms", max(0.0, float(latency_saved_ms)))
                p.hincrbyfloat(self.key, "cost_saved_usd", float(cost_saved_usd))
                p.hincrby(self.key, "tokens_saved", int(tokens_saved))
            await p.execute()

    async def snapshot(self) -> dict[str, Any]:
        raw = await self.redis.hgetall(self.key)
        d = {(k.decode() if isinstance(k, bytes) else k): float(v) for k, v in raw.items()}
        total = int(d.get("total_queries", 0))
        hits = int(d.get("cache_hits", 0))
        return {
            "total_queries": total,
            "cache_hits": hits,
            "cache_misses": int(d.get("cache_misses", 0)),
            "bypassed": int(d.get("bypassed", 0)),
            "cache_hit_rate_pct": round(100.0 * hits / total, 1) if total else 0.0,
            "latency_saved_seconds": round(d.get("latency_saved_ms", 0.0) / 1000.0, 3),
            "cost_saved_usd": round(d.get("cost_saved_usd", 0.0), 6),
            "cost_spent_usd": round(d.get("cost_spent_usd", 0.0), 6),
            "tokens_saved": int(d.get("tokens_saved", 0)),
            "avg_latency_ms": round(d.get("latency_total_ms", 0.0) / total, 1) if total else 0.0,
        }

    async def reset(self) -> None:
        await self.redis.delete(self.key)
