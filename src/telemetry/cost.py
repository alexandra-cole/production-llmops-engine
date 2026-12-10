"""Per-request USD cost attribution from token usage.

Prices are USD per 1M tokens (input, output) from OpenAI's public pricing page.
Override or extend with MODEL_PRICING_JSON, e.g.
    MODEL_PRICING_JSON='{"my-model": [0.5, 1.5]}'
"""

from __future__ import annotations

import json
import os

PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5": (1.25, 10.00),
}

_override = os.getenv("MODEL_PRICING_JSON")
if _override:
    try:
        PRICING_PER_MTOK.update({k: (float(v[0]), float(v[1])) for k, v in json.loads(_override).items()})
    except Exception:  # bad override should not crash the service
        pass


def price_for(model: str) -> tuple[float, float]:
    if model in PRICING_PER_MTOK:
        return PRICING_PER_MTOK[model]
    # dated snapshots, e.g. gpt-4o-mini-2024-07-18 -> longest matching prefix
    for name in sorted(PRICING_PER_MTOK, key=len, reverse=True):
        if model.startswith(name):
            return PRICING_PER_MTOK[name]
    return (0.0, 0.0)


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> dict[str, float]:
    p_in, p_out = price_for(model)
    inp = prompt_tokens * p_in / 1_000_000
    out = completion_tokens * p_out / 1_000_000
    return {"input": round(inp, 8), "output": round(out, 8), "total": round(inp + out, 8)}
