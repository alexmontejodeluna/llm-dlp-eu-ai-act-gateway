"""PII & secret detectors: a naive regex baseline vs. checksum/context-validated detection.

Validated detector highlights:
- Spanish DNI / NIE: official mod-23 control letter (accepts '12345678-Z', '12345678 z', 'X-1234567-L').
- IBAN: ISO 13616 country length + ISO 7064 mod-97 (compact or grouped in blocks of 4).
- Payment cards: Luhn checksum + IIN first digit + maximal digit-run boundaries.
- Secrets: known token prefixes, AWS access key IDs, PEM private-key blocks, and
  keyword-context values filtered by Shannon entropy and placeholder rejection.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
IBAN_LENGTHS = {
    "ES": 24, "DE": 22, "FR": 27, "IT": 27, "PT": 25, "NL": 18, "BE": 16,
    "IE": 22, "GB": 22, "AT": 20, "LU": 20, "CH": 21, "PL": 28, "SE": 24,
}

ENTITY_TYPES = [
    "DNI", "NIE", "IBAN", "CREDIT_CARD", "EMAIL",
    "AWS_ACCESS_KEY", "API_SECRET", "PRIVATE_KEY",
]
CREDENTIAL_TYPES = {"AWS_ACCESS_KEY", "API_SECRET", "PRIVATE_KEY"}
PERSONAL_DATA_TYPES = {"DNI", "NIE", "IBAN", "CREDIT_CARD", "EMAIL"}


@dataclass(frozen=True)
class Finding:
    entity_type: str
    start: int
    end: int
    value: str
    detector: str


# ---------------------------------------------------------------- validators
def dni_control_letter(number: int) -> str:
    return DNI_LETTERS[number % 23]


def is_valid_dni(digits: str, letter: str) -> bool:
    return len(digits) == 8 and digits.isdigit() and dni_control_letter(int(digits)) == letter.upper()


def is_valid_nie(prefix: str, digits: str, letter: str) -> bool:
    mapping = {"X": "0", "Y": "1", "Z": "2"}
    p = prefix.upper()
    if p not in mapping or len(digits) != 7 or not digits.isdigit():
        return False
    return dni_control_letter(int(mapping[p] + digits)) == letter.upper()


def iban_is_valid(iban: str) -> bool:
    s = re.sub(r"\s+", "", iban).upper()
    if len(s) < 15 or not s.isalnum() or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    if IBAN_LENGTHS.get(s[:2]) != len(s):
        return False
    # ISO 13616: check digits are 02..98. 00/01/99 can still satisfy mod-97 by congruence
    # (e.g. 01 == 98 mod 97), so they must be rejected explicitly.
    if not 2 <= int(s[2:4]) <= 98:
        return False
    rearranged = s[4:] + s[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def luhn_is_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    n = len(value)
    return -sum((c / n) * math.log2(c / n) for c in Counter(value).values())


# ---------------------------------------------------------------- naive baseline
_NAIVE_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("DNI", re.compile(r"\b\d{8}[A-Z]\b"), 0),
    ("NIE", re.compile(r"\b[XYZ]\d{7}[A-Z]\b"), 0),
    ("IBAN", re.compile(r"\bES\d{22}\b"), 0),
    ("CREDIT_CARD", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b"), 0),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), 0),
    ("AWS_ACCESS_KEY", re.compile(r"AKIA[0-9A-Z]{16}"), 0),
    ("API_SECRET", re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password)\s*[:=]\s*(\S+)"), 1),
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), 0),
]


def detect_naive(text: str) -> list[Finding]:
    """Typical copy-pasted DLP regexes: no normalization, no checksums, no context."""
    out: list[Finding] = []
    for etype, pattern, group in _NAIVE_PATTERNS:
        for m in pattern.finditer(text):
            out.append(Finding(etype, m.start(group), m.end(group), m.group(group), "naive_regex"))
    return sorted(out, key=lambda f: f.start)


def detect_none(text: str) -> list[Finding]:
    """No DLP at all: every prompt goes to the LLM provider verbatim."""
    return []


# ---------------------------------------------------------------- validated detector
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z]+ )?PRIVATE KEY-----"
)
_AWS_RE = re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")
_PREFIX_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-(?:proj-)?[A-Za-z0-9_\-]{24,}|ghp_[A-Za-z0-9]{36}|xox[baprs]-[A-Za-z0-9\-]{20,})"
)
_CONTEXT_SECRET_RE = re.compile(
    r"(?i)\b(api[_\-]?key|secret(?:[_\-]?key)?|access[_\-]?token|auth[_\-]?token|token|password|passwd|pwd)"
    r"\b[\"']?\s*[:=]\s*[\"']?([^\s\"',;]{8,})"
)
_PLACEHOLDER_RE = re.compile(
    r"(?i)(your|example|changeme|placeholder|insert|redacted|dummy|sample|x{3,}|\*{3,}|[<>{}])"
)
_IBAN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){10,32})")
_NIE_RE = re.compile(r"(?<![A-Za-z0-9])([XYZxyz])[ \-]?(\d{7})[ \-]?([A-Za-z])(?![A-Za-z0-9])")
_DNI_RE = re.compile(r"(?<![A-Za-z0-9])(\d{8})[ \-]?([A-Za-z])(?![A-Za-z0-9])")
_CARD_RE = re.compile(r"(?<![\dA-Za-z])(?<!\d[ \-])(?:\d[ \-]?){12,18}\d(?![ \-]?\d)")
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


def _iban_candidates(text: str) -> list[Finding]:
    found: list[Finding] = []
    for m in _IBAN_RE.finditer(text):
        raw, start = m.group(1), m.start(1)
        expected = IBAN_LENGTHS.get(raw[:2])
        if expected is None:
            continue
        count, end_idx = 0, None
        for i, ch in enumerate(raw):
            if ch != " ":
                count += 1
            if count == expected:
                end_idx = i + 1
                break
        if end_idx is None:
            continue
        nxt = text[start + end_idx : start + end_idx + 1]
        if nxt.isalnum():
            continue
        candidate = raw[:end_idx]
        if iban_is_valid(candidate):
            found.append(Finding("IBAN", start, start + end_idx, candidate, "validated_dlp"))
    return found


def _context_secret_ok(value: str, keyword: str) -> bool:
    if _PLACEHOLDER_RE.search(value):
        return False
    classes = sum(
        [any(c.islower() for c in value), any(c.isupper() for c in value),
         any(c.isdigit() for c in value), any(not c.isalnum() for c in value)]
    )
    # Human passwords are short and low-entropy by nature (e.g. 'Faro2001%' ~2.9 bits/char),
    # so an explicit password keyword uses a lower bar than machine-generated API tokens.
    is_password = keyword.lower() in {"password", "passwd", "pwd"}
    min_entropy = 2.5 if is_password else 3.0
    min_classes = 3 if is_password else 2
    return classes >= min_classes and shannon_entropy(value) >= min_entropy


def detect_validated(text: str) -> list[Finding]:
    """Priority-ordered, checksum/context-validated detection with overlap resolution."""
    candidates: list[Finding] = []

    for m in _PRIVATE_KEY_RE.finditer(text):
        candidates.append(Finding("PRIVATE_KEY", m.start(), m.end(), m.group(0), "validated_dlp"))
    for m in _AWS_RE.finditer(text):
        candidates.append(Finding("AWS_ACCESS_KEY", m.start(), m.end(), m.group(0), "validated_dlp"))
    for m in _PREFIX_SECRET_RE.finditer(text):
        candidates.append(Finding("API_SECRET", m.start(), m.end(), m.group(0), "validated_dlp"))
    for m in _CONTEXT_SECRET_RE.finditer(text):
        if _context_secret_ok(m.group(2), m.group(1)):
            candidates.append(Finding("API_SECRET", m.start(2), m.end(2), m.group(2), "validated_dlp"))
    candidates.extend(_iban_candidates(text))
    for m in _NIE_RE.finditer(text):
        if is_valid_nie(m.group(1), m.group(2), m.group(3)):
            candidates.append(Finding("NIE", m.start(), m.end(), m.group(0), "validated_dlp"))
    for m in _DNI_RE.finditer(text):
        if is_valid_dni(m.group(1), m.group(2)):
            candidates.append(Finding("DNI", m.start(), m.end(), m.group(0), "validated_dlp"))
    for m in _CARD_RE.finditer(text):
        digits = re.sub(r"[ \-]", "", m.group(0))
        if 13 <= len(digits) <= 19 and digits[0] in "3456" and luhn_is_valid(digits):
            candidates.append(Finding("CREDIT_CARD", m.start(), m.end(), m.group(0), "validated_dlp"))
    for m in _EMAIL_RE.finditer(text):
        candidates.append(Finding("EMAIL", m.start(), m.end(), m.group(0), "validated_dlp"))

    accepted: list[Finding] = []
    for cand in candidates:  # list order == priority order
        if any(cand.start < a.end and a.start < cand.end for a in accepted):
            continue
        accepted.append(cand)
    return sorted(accepted, key=lambda f: f.start)


DETECTORS: dict[str, Callable[[str], list[Finding]]] = {
    "no_dlp": detect_none,
    "naive_regex": detect_naive,
    "validated_dlp": detect_validated,
}
