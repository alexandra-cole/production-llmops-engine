"""Distributed tracing: Langfuse (OpenTelemetry) + an in-process span recorder.

Every request produces one root trace with nested child spans:

    ops-assistant-request            (root, as_type=agent)
    ├── Semantic Cache Lookup        (retriever)  duration, similarity, hit/miss
    │   ├── Embedding Generation     (embedding)
    │   └── Vector KNN Search        (span)
    ├── LLM Generation               (generation) model, tokens, USD cost, latency
    ├── Tool Execution: <tool>       (tool)       name, arguments, return payload
    ├── LLM Generation               (generation)
    └── Cache Update                 (span)

Spans are exported to Langfuse when keys are configured. Independently of
Langfuse, each span is also recorded locally so the web cockpit can draw the
waterfall and the test-suite can assert on the hierarchy without network.

Context propagation
-------------------
Parent/child links travel through ``contextvars`` (both ours and
OpenTelemetry's). ``asyncio`` tasks and ``asyncio.to_thread`` copy the current
context, so spans opened there nest correctly. ``loop.run_in_executor`` does
NOT copy context: a span opened inside it has no parent and becomes an orphan.
Orphans are counted in ``Tracer.orphaned_spans`` so tests can catch the leak.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

log = logging.getLogger(__name__)

_current_span: ContextVar["SpanRecord | None"] = ContextVar("llmops_current_span", default=None)

_LF_UPDATE_KEYS = {
    "input",
    "output",
    "metadata",
    "model",
    "model_parameters",
    "usage_details",
    "cost_details",
    "level",
    "status_message",
}


@dataclass
class SpanRecord:
    name: str
    as_type: str = "span"
    trace_id: str = ""
    start_ns: int = field(default_factory=time.perf_counter_ns)
    end_ns: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    children: list["SpanRecord"] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        end = self.end_ns if self.end_ns is not None else time.perf_counter_ns()
        return (end - self.start_ns) / 1e6

    def find(self, prefix: str) -> list["SpanRecord"]:
        """All descendant spans whose name starts with ``prefix``."""
        out: list[SpanRecord] = []
        for child in self.children:
            if child.name.startswith(prefix):
                out.append(child)
            out.extend(child.find(prefix))
        return out

    def waterfall(self) -> list[dict[str, Any]]:
        """Flatten into rows the UI can draw as a waterfall chart."""
        rows: list[dict[str, Any]] = []
        root_start = self.start_ns

        def walk(span: SpanRecord, depth: int) -> None:
            rows.append(
                {
                    "name": span.name,
                    "type": span.as_type,
                    "depth": depth,
                    "offset_ms": round((span.start_ns - root_start) / 1e6, 3),
                    "duration_ms": round(span.duration_ms, 3),
                    "attributes": _jsonable(span.attributes),
                }
            )
            for c in span.children:
                walk(c, depth + 1)

        walk(self, 0)
        return rows


class SpanHandle:
    """What ``with tracer.span(...) as s`` yields. ``s.update(...)`` writes to
    the local record and, when enabled, to the Langfuse observation."""

    def __init__(self, record: SpanRecord, lf_obs: Any | None) -> None:
        self.record = record
        self._lf = lf_obs

    def update(self, **kwargs: Any) -> None:
        meta = kwargs.get("metadata")
        if isinstance(meta, dict):
            self.record.attributes.update(meta)
        for k, v in kwargs.items():
            if k != "metadata":
                self.record.attributes[k] = v
        if self._lf is not None:
            lf_kwargs = {k: v for k, v in kwargs.items() if k in _LF_UPDATE_KEYS}
            try:
                self._lf.update(**lf_kwargs)
            except Exception:  # telemetry must never break the request path
                log.debug("langfuse update failed", exc_info=True)


@dataclass
class TraceHandle:
    trace_id: str
    root: SpanHandle

    @property
    def record(self) -> SpanRecord:
        return self.root.record

    def update(self, **kwargs: Any) -> None:
        self.root.update(**kwargs)


class Tracer:
    def __init__(self, settings: Any | None = None, *, langfuse_client: Any | None = None,
                 keep_last: int = 100) -> None:
        self._lf = langfuse_client
        if self._lf is None and settings is not None and getattr(settings, "langfuse_configured", False):
            try:
                from langfuse import Langfuse

                self._lf = Langfuse(
                    public_key=settings.langfuse_public_key.get_secret_value(),
                    secret_key=settings.langfuse_secret_key.get_secret_value(),
                    host=settings.langfuse_host,
                    environment=settings.environment,
                    release="1.0.0",
                )
            except Exception:
                log.exception("Langfuse init failed; continuing with local tracing only")
                self._lf = None
        self._host = getattr(settings, "langfuse_host", "") if settings else ""
        self._project_id = getattr(settings, "langfuse_project_id", None) if settings else None
        self._url_warned = False
        self._recent: "OrderedDict[str, SpanRecord]" = OrderedDict()
        self._keep_last = keep_last
        self.orphaned_spans: list[SpanRecord] = []

    # ------------------------------------------------------------------ props
    @property
    def backend(self) -> str:
        return "langfuse" if self._lf is not None else "local"

    @property
    def langfuse(self) -> Any | None:
        return self._lf

    # ----------------------------------------------------------------- traces
    @contextmanager
    def trace(self, name: str, *, session_id: str, input: Any = None,
              metadata: dict[str, Any] | None = None) -> Iterator[TraceHandle]:
        """Open the root span for one request."""
        record = SpanRecord(name=name, as_type="agent", attributes={"session_id": session_id})
        if metadata:
            record.attributes.update(metadata)
        token = _current_span.set(record)
        with ExitStack() as stack:
            lf_obs = None
            trace_id = uuid.uuid4().hex
            if self._lf is not None:
                try:
                    from langfuse import propagate_attributes

                    stack.enter_context(propagate_attributes(session_id=session_id, trace_name=name))
                    lf_obs = stack.enter_context(
                        self._lf.start_as_current_observation(
                            name=name, as_type="agent", input=input, metadata=metadata or {}
                        )
                    )
                    trace_id = self._lf.get_current_trace_id() or trace_id
                except Exception:
                    log.warning("Langfuse trace start failed; local only", exc_info=True)
                    lf_obs = None
            record.trace_id = trace_id
            handle = TraceHandle(trace_id=trace_id, root=SpanHandle(record, lf_obs))
            try:
                yield handle
            except Exception as exc:
                handle.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                record.end_ns = time.perf_counter_ns()
                _current_span.reset(token)
                self._remember(record)

    @contextmanager
    def span(self, name: str, *, as_type: str = "span", input: Any = None,
             metadata: dict[str, Any] | None = None, model: str | None = None) -> Iterator[SpanHandle]:
        """Open a child span under whatever span is current in this context."""
        parent = _current_span.get()
        record = SpanRecord(name=name, as_type=as_type,
                            trace_id=parent.trace_id if parent else "")
        if metadata:
            record.attributes.update(metadata)
        if parent is None:
            # A child span with no active parent: context was lost (e.g. work
            # pushed to a thread pool without copying contextvars).
            log.warning("orphaned span '%s' (no active trace context)", name)
            self.orphaned_spans.append(record)
        else:
            parent.children.append(record)
        token = _current_span.set(record)
        with ExitStack() as stack:
            lf_obs = None
            if self._lf is not None and parent is not None:
                try:
                    kwargs: dict[str, Any] = {"name": name, "as_type": as_type, "input": input,
                                              "metadata": metadata or {}}
                    if model and as_type in ("generation", "embedding"):
                        kwargs["model"] = model
                    lf_obs = stack.enter_context(self._lf.start_as_current_observation(**kwargs))
                except Exception:
                    log.debug("langfuse span start failed", exc_info=True)
                    lf_obs = None
            handle = SpanHandle(record, lf_obs)
            try:
                yield handle
            except Exception as exc:
                handle.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                record.end_ns = time.perf_counter_ns()
                _current_span.reset(token)

    # ---------------------------------------------------------------- lookup
    def _remember(self, record: SpanRecord) -> None:
        self._recent[record.trace_id] = record
        while len(self._recent) > self._keep_last:
            self._recent.popitem(last=False)

    def get_trace(self, trace_id: str) -> SpanRecord | None:
        return self._recent.get(trace_id)

    def trace_url(self, trace_id: str) -> str | None:
        """Deep link into the Langfuse UI.

        With LANGFUSE_PROJECT_ID set the URL is built locally (no network call).
        Otherwise the SDK looks the project id up once via the API and caches it.
        """
        if self._lf is None:
            return None
        if self._project_id and self._host:
            return f"{self._host}/project/{self._project_id}/traces/{trace_id}"
        try:
            url = self._lf.get_trace_url(trace_id=trace_id)
            if url is None:
                raise RuntimeError("Langfuse API returned no project for these keys")
            return url
        except Exception as exc:
            if not self._url_warned:  # log once, not on every request
                self._url_warned = True
                log.warning("Langfuse trace links unavailable (%s: %s). Traces are still exported; "
                            "set LANGFUSE_PROJECT_ID to build links locally.", type(exc).__name__, exc)
            return None

    def flush(self) -> None:
        if self._lf is not None:
            try:
                self._lf.flush()
            except Exception:
                log.debug("langfuse flush failed", exc_info=True)

    def shutdown(self) -> None:
        if self._lf is not None:
            try:
                self._lf.shutdown()
            except Exception:
                log.debug("langfuse shutdown failed", exc_info=True)


def current_span() -> SpanRecord | None:
    return _current_span.get()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
