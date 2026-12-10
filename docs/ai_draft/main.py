# AI DRAFT (first pass, unaudited) - src/main.py
# Preserved for the audit in ai_prompt_log.md. Do not import.
import os
import time

from fastapi import FastAPI
from langfuse import get_client, observe
from openai import AsyncOpenAI
from pydantic import BaseModel

from src.cache.semantic_cache import SemanticCache

app = FastAPI()
cache = SemanticCache(os.getenv("REDIS_URL", "redis://redis:6379/0"),
                      float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95")))
client = AsyncOpenAI()
langfuse = get_client()
MODEL = "gpt-4o-mini"


class ChatRequest(BaseModel):
    message: str
    session_id: str
    force_refresh: bool = False


@app.on_event("startup")
async def startup():
    await cache.create_index()


@observe(name="LLM Generation", as_type="generation")
async def call_llm(message: str):
    resp = await client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": message}]
    )
    langfuse.update_current_generation(
        model=MODEL,
        usage_details={"input": resp.usage.prompt_tokens, "output": resp.usage.completion_tokens},
    )
    return resp.choices[0].message.content, resp.usage.total_tokens


@app.post("/api/chat")
@observe(name="chat-request")
async def chat(req: ChatRequest):
    start = time.time()
    langfuse.update_current_trace(session_id=req.session_id, input=req.message)

    if not req.force_refresh:
        cached = await cache.get(req.message)
        if cached:
            langfuse.update_current_trace(metadata={"cache_hit": True})
            return {**cached, "latency_ms": (time.time() - start) * 1000}

    answer, tokens = await call_llm(req.message)
    if not req.force_refresh:
        await cache.set(req.message, answer, tokens)
    langfuse.update_current_trace(metadata={"cache_hit": False})
    return {"cached": False, "response": answer, "latency_ms": (time.time() - start) * 1000}


@app.get("/health")
async def health():
    await cache.redis.ping()
    return {"status": "ok"}
