"""LLMOps Live Operations Cockpit (web UI).

Served by the same FastAPI process at ``/`` (the "FastAPI + HTML/Tailwind"
option in the spec), so the whole system deploys as one public container:
chat console with cache hit/miss badges, live savings counters, and a trace
inspection drawer with a Langfuse deep link and an embedded span waterfall.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

_TEMPLATE = Path(__file__).parent / "templates" / "cockpit.html"


@lru_cache(maxsize=1)
def _page() -> str:
    return _TEMPLATE.read_text(encoding="utf-8")


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def cockpit() -> HTMLResponse:
    return HTMLResponse(_page())
