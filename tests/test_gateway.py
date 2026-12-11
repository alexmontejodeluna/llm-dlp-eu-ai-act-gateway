"""Tests for validators, detectors, gateway API and the reproducible benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from llm_dlp_gateway.cli import main as cli_main
from llm_dlp_gateway.detectors import (
    detect_naive,
    detect_validated,
    iban_is_valid,
    is_valid_dni,
    is_valid_nie,
    luhn_is_valid,
)
from llm_dlp_gateway.gateway import EchoUpstream, create_app

# Build credential-shaped strings at runtime so no secret-like literal lives in the repo.
FAKE_AWS = "AKIA" + "Z3XQ7P2M8K4N6R1T"
FAKE_SK = "sk-proj-" + "Ab3dE6gH9jK2mN5pQ8sT1vW4yZ7bC0eF3hJ6"


def test_checksum_validators() -> None:
    assert is_valid_dni("12345678", "Z") and not is_valid_dni("12345678", "A")
    assert is_valid_nie("X", "1234567", "L") and not is_valid_nie("X", "1234567", "M")
    assert iban_is_valid("ES91 2100 0418 4502 0005 1332") and not iban_is_valid("ES00 2100 0418 4502 0005 1332")
    assert luhn_is_valid("4111111111111111") and not luhn_is_valid("4111111111111112")


def test_validated_vs_naive_on_formats_and_lookalikes() -> None:
    text = (
        "Empleado 12345678-z, NIE X-1234567-L, cuenta ES91 2100 0418 4502 0005 1332, "
        f"tarjeta 4111-1111-1111-1111, clave {FAKE_SK}. "
        "Ref. pedido 87654321A, seguimiento 4521 8834 1290 7766, api_key = YOUR_API_KEY_HERE"
    )
    got = {f.entity_type for f in detect_validated(text)}
    assert got == {"DNI", "NIE", "IBAN", "CREDIT_CARD", "API_SECRET"}
    assert all("87654321A" not in f.value and "YOUR_API_KEY" not in f.value for f in detect_validated(text))

    naive = detect_naive(text)
    naive_values = {f.value for f in naive}
    # Naive misses the formatted real identifiers but flags the look-alikes.
    assert "87654321A" in naive_values and "YOUR_API_KEY_HERE" in naive_values
    assert not any(f.entity_type == "IBAN" for f in naive)
    assert not any(f.entity_type == "DNI" and "12345678" in f.value for f in naive)


def test_gateway_redact_roundtrip_block_and_ai_act(tmp_path: Path) -> None:
    upstream = EchoUpstream()
    audit_file = tmp_path / "audit.jsonl"
    client = TestClient(create_app(upstream=upstream, audit_path=audit_file))

    r = client.post(
        "/v1/chat",
        json={"messages": [{"role": "user", "content": "Carta para DNI 12345678Z con IBAN ES9121000418450200051332"}]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"] == "REDACT" and body["entities_pseudonymised"] == 2
    sent = upstream.received[-1][0]["content"]
    assert "12345678Z" not in sent and "ES9121000418450200051332" not in sent
    assert "<DNI_1>" in sent and "<IBAN_1>" in sent
    assert "12345678Z" in body["response"] and "ES9121000418450200051332" in body["response"]

    blocked = client.post("/v1/chat", json={"messages": [{"role": "user", "content": f"aws_access_key_id = {FAKE_AWS}"}]})
    assert blocked.status_code == 403
    assert len(upstream.received) == 1  # nothing forwarded

    prohibited = client.post(
        "/v1/inspect", json={"text": "Puntúa a los ciudadanos por su conducta social", "use_case": "social_scoring"}
    )
    assert prohibited.json()["decision"] == "BLOCK"
    assert any("Art. 5(1)(c)" in ref for ref in prohibited.json()["regulatory_refs"])

    hr = client.post("/v1/inspect", json={"text": "Ordena estos CV por experiencia", "use_case": "cv_screening"}).json()
    assert hr["decision"] == "ALLOW" and hr["human_oversight_required"] is True
    assert "EU AI Act Art. 14 Human oversight" in hr["regulatory_refs"]

    summary = client.get("/v1/audit/summary").json()
    assert summary["total_requests"] == 4 and summary["decisions"]["BLOCK"] == 2
    raw_log = audit_file.read_text(encoding="utf-8")
    for secret in ("12345678Z", "ES9121000418450200051332", FAKE_AWS):
        assert secret not in raw_log


def test_benchmark_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    chart = tmp_path / "chart.png"
    assert cli_main(["benchmark", "--out-dir", str(out_dir), "--chart", str(chart)]) == 0
    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    det = report["detectors"]
    assert report["n_prompts"] == 504
    assert det["no_dlp"]["leak_rate_pct"] == 100.0
    assert det["validated_dlp"]["entity_f1"] > det["naive_regex"]["entity_f1"]
    assert det["validated_dlp"]["leak_rate_pct"] < det["naive_regex"]["leak_rate_pct"]
    assert det["validated_dlp"]["false_intervention_rate_pct"] < det["naive_regex"]["false_intervention_rate_pct"]
    assert det["validated_dlp"]["roundtrip_exact"] == det["validated_dlp"]["roundtrip_checked"] > 0
    assert chart.exists() and chart.stat().st_size > 50_000
