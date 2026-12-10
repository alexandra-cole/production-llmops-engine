"""Cache-bypass policy.

A semantic cache is only safe for answers that are *deterministic and
shareable*. Two classes of query must never be served from (or written to)
the cache:

1. Temporal / state-dependent prompts ("what time is it right now?",
   "current status of payments"): a cached answer is stale by definition.
2. Personalised prompts containing PII (emails, phone numbers, employee IDs,
   "my ticket"): caching them leaks one user's answer to another user whose
   question happens to embed nearby.

A third guard runs *after* generation: if the agent called a tool that reads
live state (see ``tools.TOOL_REGISTRY[...].cacheable``), the answer is not
stored even though the question looked generic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TEMPORAL = re.compile(
    r"\b("
    r"now|right now|today|tonight|tomorrow|yesterday|currently|current|latest|"
    r"this (morning|afternoon|evening|week|month|quarter|year)|"
    r"at the moment|as of|recent(ly)?|live|real[- ]time|up[- ]to[- ]date|"
    r"what time|what day|what date|time is it|date is it"
    r")\b",
    re.IGNORECASE,
)

_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\d)(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "employee_id": re.compile(r"\b(emp|employee|user)[-_ ]?id[:#\s]*\w+", re.IGNORECASE),
    "credential": re.compile(r"\b(password|api[_ -]?key|token|secret)\s*(is|=|:)\s*\S+", re.IGNORECASE),
}

_PERSONAL_STATE = re.compile(
    r"\bmy (ticket|account|order|request|balance|pto balance|laptop|access request|incident|pager)\b",
    re.IGNORECASE,
)

_INCIDENT_ID = re.compile(r"\bINC-?\d{3,}\b", re.IGNORECASE)


@dataclass(frozen=True)
class BypassDecision:
    bypass: bool
    reason: str | None = None

    @classmethod
    def allow(cls) -> "BypassDecision":
        return cls(False, None)


def evaluate_bypass(query: str) -> BypassDecision:
    """Decide *before* lookup whether this query may touch the cache."""
    m = _TEMPORAL.search(query)
    if m:
        return BypassDecision(True, f"temporal token '{m.group(0).lower()}'")
    for label, pattern in _PII_PATTERNS.items():
        if pattern.search(query):
            return BypassDecision(True, f"contains PII ({label})")
    m = _PERSONAL_STATE.search(query)
    if m:
        return BypassDecision(True, f"user-specific state '{m.group(0).lower()}'")
    m = _INCIDENT_ID.search(query)
    if m:
        return BypassDecision(True, f"live record lookup '{m.group(0).upper()}'")
    return BypassDecision.allow()
