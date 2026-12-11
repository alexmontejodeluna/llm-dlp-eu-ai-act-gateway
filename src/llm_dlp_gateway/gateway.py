"""FastAPI DLP gateway sitting between users/apps and any LLM provider."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
import urllib.request
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable, Literal, Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from llm_dlp_gateway.detectors import detect_validated
from llm_dlp_gateway.policy import DECISION_RANK, TokenVault, inspect_text, mask_value


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    use_case: str = "general_assistant"


class InspectRequest(BaseModel):
    text: str
    use_case: str = "general_assistant"


class Upstream(Protocol):
    def complete(self, messages: list[dict]) -> str: ...


class EchoUpstream:
    """Offline stand-in for an LLM: echoes the (sanitized) last user message."""

    def __init__(self) -> None:
        self.received: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> str:
        self.received.append(messages)
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return f"Respuesta simulada del modelo sobre: {last_user}"


class OpenAICompatibleUpstream:
    """Optional real upstream for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, messages: list[dict]) -> str:
        body = json.dumps({"model": self.model, "messages": messages}).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 (operator-configured URL)
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


class AuditLog:
    """Append-only audit trail with HMAC'd prompt fingerprints and zero raw PII."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[dict] = []
        self._key = secrets.token_bytes(32)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict, raw_text: str) -> dict:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": str(uuid.uuid4()),
            "prompt_hmac_sha256": hmac.new(self._key, raw_text.encode("utf-8"), hashlib.sha256).hexdigest(),
            **record,
        }
        self.records.append(record)
        if self.path:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def create_app(
    upstream: Upstream | None = None,
    audit_path: Path | None = None,
    detector: Callable = detect_validated,
) -> FastAPI:
    app = FastAPI(title="LLM DLP & EU AI Act Gateway", version="0.1.0")
    llm = upstream or EchoUpstream()
    audit = AuditLog(audit_path)
    app.state.upstream = llm
    app.state.audit = audit

    def _public_findings(findings) -> list[dict]:
        return [
            {"type": f.entity_type, "start": f.start, "end": f.end, "preview": mask_value(f.entity_type, f.value)}
            for f in findings
        ]

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.post("/v1/inspect")
    def inspect(req: InspectRequest) -> dict:
        t0 = time.perf_counter()
        res = inspect_text(req.text, req.use_case, detector)
        latency_ms = (time.perf_counter() - t0) * 1000
        rec = audit.write(
            {
                "endpoint": "inspect",
                "use_case": req.use_case,
                "decision": res.decision,
                "ai_act_category": res.ai_act_category,
                "human_oversight_required": res.human_oversight_required,
                "entity_counts": dict(Counter(f.entity_type for f in res.findings)),
            },
            req.text,
        )
        return {
            "request_id": rec["request_id"],
            "decision": res.decision,
            "reasons": res.reasons,
            "regulatory_refs": res.regulatory_refs,
            "ai_act_category": res.ai_act_category,
            "human_oversight_required": res.human_oversight_required,
            "findings": _public_findings(res.findings),
            "sanitized_text": res.outgoing_text,
            "latency_ms": round(latency_ms, 3),
        }

    @app.post("/v1/chat")
    def chat(req: ChatRequest) -> dict:
        vault = TokenVault()
        outgoing: list[dict] = []
        decision = "ALLOW"
        reasons: list[str] = []
        refs: list[str] = []
        findings_all = []
        oversight = False
        category = "MINIMAL_OR_LIMITED"
        for msg in req.messages:
            res = inspect_text(msg.content, req.use_case, detector, vault)
            findings_all.extend(res.findings)
            if DECISION_RANK[res.decision] > DECISION_RANK[decision]:
                decision = res.decision
            reasons.extend(r for r in res.reasons if r not in reasons)
            refs.extend(r for r in res.regulatory_refs if r not in refs)
            oversight = oversight or res.human_oversight_required
            category = res.ai_act_category
            outgoing.append({"role": msg.role, "content": res.outgoing_text or ""})

        rec = audit.write(
            {
                "endpoint": "chat",
                "use_case": req.use_case,
                "decision": decision,
                "ai_act_category": category,
                "human_oversight_required": oversight,
                "entity_counts": dict(Counter(f.entity_type for f in findings_all)),
            },
            "\n".join(m.content for m in req.messages),
        )

        if decision == "BLOCK":
            raise HTTPException(
                status_code=403,
                detail={
                    "request_id": rec["request_id"],
                    "decision": "BLOCK",
                    "reasons": reasons,
                    "regulatory_refs": refs,
                    "findings": _public_findings(findings_all),
                },
            )

        provider_reply = llm.complete(outgoing)
        return {
            "request_id": rec["request_id"],
            "decision": decision,
            "reasons": reasons,
            "regulatory_refs": refs,
            "ai_act_category": category,
            "human_oversight_required": oversight,
            "entities_pseudonymised": len(vault.token_to_value),
            "response": vault.detokenize(provider_reply),
        }

    @app.get("/v1/audit/summary")
    def audit_summary() -> dict:
        decisions = Counter(r["decision"] for r in audit.records)
        entities: Counter = Counter()
        for r in audit.records:
            entities.update(r.get("entity_counts", {}))
        return {
            "total_requests": len(audit.records),
            "decisions": dict(decisions),
            "entity_counts": dict(entities),
            "human_oversight_required": sum(1 for r in audit.records if r["human_oversight_required"]),
        }

    return app
