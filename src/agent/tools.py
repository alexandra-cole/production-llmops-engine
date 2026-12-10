"""Mock enterprise operations tools for the internal ops assistant.

Each tool declares whether its output is ``cacheable``:

* Policy and runbook lookups return static, shareable knowledge -> cacheable.
* Service-status and incident lookups read live state -> NOT cacheable. If the
  agent calls one of these while answering, the answer is never written to the
  semantic cache (it would be stale for the next user).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

# --------------------------------------------------------------------------
# Knowledge base (static)
# --------------------------------------------------------------------------
POLICIES: dict[str, dict[str, Any]] = {
    "staging-kubernetes-access": {
        "title": "Requesting access to the staging Kubernetes cluster",
        "keywords": ["staging", "kubernetes", "k8s", "cluster", "access", "permissions", "kubectl", "namespace"],
        "body": (
            "1) Open a ServiceNow request in the 'Platform Access' catalog and choose role "
            "'staging-developer'. 2) Your team lead approves the request. 3) Platform Engineering "
            "adds you to the Okta group 'k8s-staging-devs' (SLA: 4 business hours). 4) Authenticate with "
            "'tsh kube login staging' and verify with 'kubectl get ns'. Production access is a separate "
            "request and requires a completed change-management training."
        ),
    },
    "password-reset": {
        "title": "Resetting or changing your login password",
        "keywords": ["password", "reset", "change", "login", "locked", "okta", "credentials", "sso"],
        "body": (
            "Go to https://id.example.internal, choose 'Forgot password', and verify with your Okta Verify "
            "push or hardware key. New passwords need 14+ characters and cannot reuse your last 12. If "
            "your account is locked after 5 failed attempts, it unlocks automatically after 30 minutes, "
            "or the IT Service Desk (ext. 4357) can unlock it after identity verification."
        ),
    },
    "vpn-access": {
        "title": "Connecting to the corporate VPN",
        "keywords": ["vpn", "remote", "globalprotect", "network", "connect", "home"],
        "body": (
            "Install GlobalProtect from Self Service, connect to portal 'vpn.example.internal', and "
            "sign in with SSO. Split tunnelling is disabled for engineering laptops. VPN sessions expire "
            "after 12 hours."
        ),
    },
    "production-deploy-freeze": {
        "title": "Production deployment freeze windows",
        "keywords": ["deploy", "deployment", "freeze", "release", "production", "change", "window", "holiday"],
        "body": (
            "Production deploys are frozen from Dec 20 to Jan 3 and during the last 2 business days of "
            "each quarter. Emergency changes during a freeze need a P1 incident number and VP "
            "Engineering approval in the #change-advisory channel."
        ),
    },
    "pto-policy": {
        "title": "Paid time off policy",
        "keywords": ["pto", "vacation", "time off", "leave", "holiday", "sick"],
        "body": (
            "Full-time employees accrue 20 PTO days per year. Requests of 3+ consecutive days need 2 weeks "
            "notice in Workday. Up to 5 unused days roll over to the next year."
        ),
    },
    "incident-escalation": {
        "title": "Incident severity and escalation",
        "keywords": ["incident", "escalation", "escalate", "sev", "p1", "p2", "on-call", "oncall", "pager", "outage"],
        "body": (
            "P1 (customer-facing outage): page the on-call SRE via PagerDuty and open a bridge within 5 "
            "minutes. P2 (degraded service): notify #ops-incidents within 15 minutes. All P1/P2 incidents "
            "need a blameless postmortem within 5 business days."
        ),
    },
}

RUNBOOKS: dict[str, str] = {
    "redis-failover": (
        "Redis failover: 1) Confirm primary is unreachable (redis-cli -h <primary> ping). 2) Promote "
        "the replica with 'REPLICAOF NO ONE'. 3) Update the REDIS_URL secret and restart API pods. "
        "4) Rebuild a new replica from the promoted node. 5) Open a postmortem ticket."
    ),
    "rollback-deployment": (
        "Rollback: 1) 'kubectl rollout history deploy/<svc>'. 2) 'kubectl rollout undo deploy/<svc> "
        "--to-revision=<n>'. 3) Watch 'kubectl rollout status'. 4) Confirm error rate < 1% in Grafana. "
        "5) Post the rollback note in #deployments."
    ),
    "rotate-api-keys": (
        "Key rotation: 1) Create the new key in the provider console. 2) Write it to Vault at "
        "secret/<svc>/api-key. 3) Trigger a rolling restart. 4) Verify traffic on the new key, then "
        "revoke the old key within 24 hours."
    ),
}

_SERVICES = ["payments", "auth", "search", "checkout", "notifications", "inventory"]
_INCIDENTS = {
    "INC-1042": {"service": "payments", "severity": "P2", "status": "monitoring",
                 "summary": "Elevated 502s from card processor gateway"},
    "INC-1043": {"service": "auth", "severity": "P1", "status": "resolved",
                 "summary": "SSO login failures after IdP certificate rotation"},
}

_TOKEN = re.compile(r"[a-z0-9]+")
_SYNONYMS = {"k8s": "kubernetes", "kube": "kubernetes", "pw": "password", "pwd": "password",
             "vacation": "pto", "oncall": "on-call"}


def _tokens(text: str) -> set[str]:
    return {_SYNONYMS.get(t, t) for t in _TOKEN.findall(text.lower())}


# --------------------------------------------------------------------------
# Tool implementations
# --------------------------------------------------------------------------
def search_policies(query: str) -> dict[str, Any]:
    """Keyword search over the internal policy knowledge base."""
    q = _tokens(query)
    scored = []
    for pid, p in POLICIES.items():
        kw = {_SYNONYMS.get(k, k) for k in p["keywords"]}
        score = len(q & kw) + 0.5 * len(q & _tokens(p["title"]))
        if score > 0:
            scored.append((score, pid, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    return {
        "results": [{"policy_id": pid, "title": p["title"], "body": p["body"]} for _, pid, p in scored[:2]]
    }


def get_runbook(name: str) -> dict[str, Any]:
    key = name.strip().lower().replace(" ", "-")
    if key in RUNBOOKS:
        return {"runbook": key, "steps": RUNBOOKS[key]}
    return {"error": f"runbook '{name}' not found", "available": sorted(RUNBOOKS)}


def get_service_status(service: str) -> dict[str, Any]:
    """Mock live database lookup. Output changes over time."""
    svc = service.strip().lower()
    if svc not in _SERVICES:
        return {"error": f"unknown service '{service}'", "known_services": _SERVICES}
    now = datetime.now(timezone.utc)
    seed = int(hashlib.sha256(f"{svc}{now:%Y%m%d%H%M}".encode()).hexdigest()[:8], 16)
    p99 = 80 + seed % 400
    return {
        "service": svc,
        "status": "degraded" if p99 > 400 else "operational",
        "p99_latency_ms": p99,
        "error_rate_pct": round((seed % 37) / 10, 1),
        "as_of": now.isoformat(timespec="seconds"),
    }


def lookup_incident(incident_id: str) -> dict[str, Any]:
    """Mock live incident database query."""
    iid = incident_id.strip().upper()
    if not iid.startswith("INC-"):
        iid = f"INC-{iid}"
    row = _INCIDENTS.get(iid)
    return {"incident_id": iid, **row} if row else {"error": f"incident {iid} not found"}


# --------------------------------------------------------------------------
# Registry + OpenAI tool schemas
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    name: str
    fn: Callable[..., dict[str, Any]]
    cacheable: bool
    schema: dict[str, Any]


def _schema(name: str, description: str, param: str, param_desc: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {param: {"type": "string", "description": param_desc}},
                "required": [param],
                "additionalProperties": False,
            },
        },
    }


TOOL_REGISTRY: dict[str, Tool] = {
    "search_policies": Tool(
        "search_policies", search_policies, True,
        _schema("search_policies", "Search internal IT / engineering policies (access requests, passwords, "
                "VPN, deploy freezes, PTO, incident escalation).", "query", "Natural-language search query"),
    ),
    "get_runbook": Tool(
        "get_runbook", get_runbook, True,
        _schema("get_runbook", "Fetch an operations runbook by name: redis-failover, rollback-deployment, "
                "rotate-api-keys.", "name", "Runbook name"),
    ),
    "get_service_status": Tool(
        "get_service_status", get_service_status, False,
        _schema("get_service_status", "Live database lookup of a service's current health metrics.",
                "service", "Service name, e.g. payments"),
    ),
    "lookup_incident": Tool(
        "lookup_incident", lookup_incident, False,
        _schema("lookup_incident", "Live incident database lookup by incident id (e.g. INC-1042).",
                "incident_id", "Incident identifier"),
    ),
}

TOOL_SCHEMAS = [t.schema for t in TOOL_REGISTRY.values()]


def dispatch(name: str, arguments: str | dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Run a tool by name. Returns (payload, cacheable). Never raises."""
    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        return {"error": f"unknown tool '{name}'"}, False
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        return tool.fn(**args), tool.cacheable
    except Exception as exc:  # bad JSON or bad arguments from the model
        return {"error": f"{type(exc).__name__}: {exc}"}, False
