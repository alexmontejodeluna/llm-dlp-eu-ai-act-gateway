"""Gateway policy: reversible tokenization + EU AI Act / GDPR routing decisions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from llm_dlp_gateway.detectors import CREDENTIAL_TYPES, PERSONAL_DATA_TYPES, Finding

# EU AI Act (Regulation (EU) 2024/1689) use-case routing table.
AI_ACT_PROHIBITED: dict[str, str] = {
    "social_scoring": "Art. 5(1)(c) social scoring",
    "untargeted_face_scraping": "Art. 5(1)(e) untargeted facial image scraping",
    "workplace_emotion_recognition": "Art. 5(1)(f) emotion recognition in the workplace",
}
AI_ACT_HIGH_RISK: dict[str, str] = {
    "cv_screening": "Annex III(4)(a) recruitment & candidate screening",
    "student_assessment": "Annex III(3)(b) evaluation of learning outcomes",
    "credit_scoring": "Annex III(5)(b) creditworthiness of natural persons",
    "insurance_pricing": "Annex III(5)(c) life & health insurance pricing",
}

DECISION_RANK = {"ALLOW": 0, "REDACT": 1, "BLOCK": 2}
_TOKEN_RE = re.compile(r"<(DNI|NIE|IBAN|CREDIT_CARD|EMAIL)_(\d+)>")


class TokenVault:
    """Per-request reversible pseudonymisation (GDPR Art. 4(5) / Art. 32)."""

    def __init__(self) -> None:
        self.value_to_token: dict[str, str] = {}
        self.token_to_value: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    def token_for(self, entity_type: str, value: str) -> str:
        key = f"{entity_type}\x00{value}"
        if key not in self.value_to_token:
            self._counters[entity_type] = self._counters.get(entity_type, 0) + 1
            token = f"<{entity_type}_{self._counters[entity_type]}>"
            self.value_to_token[key] = token
            self.token_to_value[token] = value
        return self.value_to_token[key]

    def detokenize(self, text: str) -> str:
        return _TOKEN_RE.sub(lambda m: self.token_to_value.get(m.group(0), m.group(0)), text)


@dataclass
class InspectionResult:
    decision: str
    reasons: list[str]
    findings: list[Finding]
    outgoing_text: str | None
    ai_act_category: str
    human_oversight_required: bool
    regulatory_refs: list[str] = field(default_factory=list)


def classify_use_case(use_case: str) -> tuple[str, str]:
    uc = (use_case or "general_assistant").strip().lower()
    if uc in AI_ACT_PROHIBITED:
        return "PROHIBITED", AI_ACT_PROHIBITED[uc]
    if uc in AI_ACT_HIGH_RISK:
        return "HIGH_RISK", AI_ACT_HIGH_RISK[uc]
    return "MINIMAL_OR_LIMITED", "No Annex III / Art. 5 match"


def tokenize_text(text: str, findings: list[Finding], vault: TokenVault) -> str:
    pieces: list[str] = []
    cursor = 0
    for f in sorted(findings, key=lambda x: x.start):
        if f.start < cursor:
            continue
        pieces.append(text[cursor : f.start])
        pieces.append(vault.token_for(f.entity_type, f.value))
        cursor = f.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def inspect_text(
    text: str,
    use_case: str,
    detector: Callable[[str], list[Finding]],
    vault: TokenVault | None = None,
) -> InspectionResult:
    """Detect, decide (ALLOW / REDACT / BLOCK) and build the outgoing provider payload."""
    vault = vault or TokenVault()
    findings = detector(text)
    tier, tier_ref = classify_use_case(use_case)
    reasons: list[str] = []
    refs: list[str] = []

    credential_hits = sorted({f.entity_type for f in findings if f.entity_type in CREDENTIAL_TYPES})
    personal = [f for f in findings if f.entity_type in PERSONAL_DATA_TYPES]

    if tier == "PROHIBITED":
        decision = "BLOCK"
        reasons.append(f"EU AI Act prohibited practice: {tier_ref}")
        refs.append(f"EU AI Act {tier_ref}")
    elif credential_hits:
        decision = "BLOCK"
        reasons.append(f"Credentials must never leave the perimeter: {', '.join(credential_hits)}")
        refs.extend(["ISO/IEC 27001:2022 A.5.17 Authentication information", "ISO/IEC 27001:2022 A.8.12 Data leakage prevention"])
    elif personal:
        decision = "REDACT"
        types = sorted({f.entity_type for f in personal})
        reasons.append(f"Personal data pseudonymised before egress: {', '.join(types)}")
        refs.extend(["GDPR Art. 25 Data protection by design", "GDPR Art. 32 Pseudonymisation", "ISO/IEC 27001:2022 A.8.11 Data masking"])
    else:
        decision = "ALLOW"
        reasons.append("No sensitive data detected")

    oversight = tier == "HIGH_RISK"
    if oversight:
        reasons.append(f"High-risk AI use case: {tier_ref} -> human oversight & logging required")
        refs.extend(["EU AI Act Art. 12 Record-keeping", "EU AI Act Art. 14 Human oversight"])

    outgoing: str | None
    if decision == "BLOCK":
        outgoing = None
    elif decision == "REDACT":
        outgoing = tokenize_text(text, personal, vault)
    else:
        outgoing = text

    return InspectionResult(
        decision=decision,
        reasons=reasons,
        findings=findings,
        outgoing_text=outgoing,
        ai_act_category=tier,
        human_oversight_required=oversight,
        regulatory_refs=refs,
    )


def mask_value(entity_type: str, value: str) -> str:
    """Safe preview for logs/API responses: never return the raw value."""
    if entity_type in CREDENTIAL_TYPES:
        return f"[{entity_type} len={len(value)}]"
    compact = value.replace(" ", "").replace("-", "")
    if entity_type == "EMAIL" and "@" in compact:
        user, domain = compact.split("@", 1)
        return f"{user[:1]}***@{domain}"
    if len(compact) <= 4:
        return "*" * len(compact)
    return f"{compact[:2]}{'*' * (len(compact) - 4)}{compact[-2:]}"
