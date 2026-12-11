# LLM DLP & EU AI Act Gateway (`llm-dlp-eu-ai-act-gateway`)

![LLM DLP Gateway Benchmark](assets/dlp_gateway_overview.png)

Employees paste payroll IBANs, customer DNIs, card numbers and API keys into ChatGPT-style tools every day ("Shadow AI"). Most quick DLP filters are copy-pasted regexes that **miss formatted identifiers** (`12345678-z`, grouped IBANs, `sk-proj-…` keys) and **fire on look-alikes** (order references, tracking numbers, `api_key=YOUR_API_KEY_HERE`), so they leak data *and* annoy users.

This project is a small, dependency-light **FastAPI gateway that sits between users/apps and any LLM provider**:

1. **Validated detection** (Spanish/EU focus)
   - DNI / NIE with the official **mod-23 control letter** (compact, hyphen, space, lowercase).
   - IBAN with **ISO 13616 country length + ISO 7064 mod-97**, plus the 02–98 check-digit rule.
   - Payment cards with **Luhn**, IIN first digit and maximal digit-run boundaries.
   - Emails, AWS access key IDs, PEM private keys, known token prefixes (`sk-`, `ghp_`, `xox*-`) and keyword-context secrets filtered by **Shannon entropy + placeholder rejection**.
2. **Policy engine: ALLOW / REDACT / BLOCK**
   - Personal data → **reversible pseudonymisation** (`<DNI_1>`, `<IBAN_1>`) before egress, restored in the model's answer (GDPR Art. 25 / Art. 32, ISO 27001 A.8.11).
   - Credentials → **blocked**, never forwarded (ISO 27001 A.5.17 / A.8.12).
   - **EU AI Act routing** by declared use case: Art. 5 prohibited practices (social scoring, workplace emotion recognition, untargeted face scraping) are blocked; Annex III high-risk uses (CV screening, credit scoring, student assessment, insurance pricing) are flagged for **human oversight (Art. 14) and record-keeping (Art. 12)**.
3. **Audit trail without PII**: JSONL with HMAC-SHA256 prompt fingerprints, decisions and entity counts only.

> [!IMPORTANT]
> This is an engineering reference, not legal advice. The AI Act mapping is a routing aid based on the use case the caller declares; it does not certify compliance.

---

## Benchmark (reproducible, synthetic)

`python -m llm_dlp_gateway.cli benchmark` builds **504 span-labelled prompts** (seed `2026`): 264 sensitive prompts across 11 business scenarios (HR payroll, refunds, KYC, supplier onboarding, DevOps, etc.), **120 look-alike traps** and 120 benign prompts, with **408 gold entities**. All identifiers are randomly generated with valid (or deliberately invalid) checksums; emails use the reserved `example.com/.org` domains.

| Detector | Entity P | Entity R | Entity F1 | Prompt leak rate | False interventions on benign prompts | Policy decision accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| No DLP (direct to provider) | — | 0.000 | 0.000 | **100.0%** (264/264) | 0.0% | 45.6% |
| Naive regex | 0.659 | 0.738 | 0.696 | **26.1%** (69/264) | **50.4%** (116/230) | 71.0% |
| **Validated DLP** | **1.000** | **1.000** | **1.000** | **0.0%** (0/264) | **0.0%** (0/230) | **100.0%** |

- **Look-alike traps (30 each):** naive regex flagged **30/30** wrong-letter DNIs, **30/30** Luhn-failing tracking numbers, **30/30** mod-97-failing IBANs and **30/30** secret placeholders; validated detection flagged **0** in every category.
- **Where naive DLP leaks:** prefixed API keys (`sk-proj-…`, 96% of those prompts), hyphen/lowercase DNIs (HR payroll 54%, KYC 62%), hyphenated NIEs (supplier onboarding 46%, tenant contracts 29%).
- **Reversible tokenization:** 133/133 redacted prompts restored exactly after an echo round-trip.
- **Latency:** median ≈ 0.03 ms per prompt for detection + policy on a laptop (pure Python, measured in-process).
- **Different random values (seed `7`, same templates):** validated DLP again F1 1.000 / 0 leaks / 0 false interventions; naive regex F1 0.712, 24.2% leaks, 48.7% false interventions.

### What the evaluation caught (and how it was fixed)

The first run of the validated detector was *not* perfect (F1 0.995, 3 leaks, 1 false positive). Two real bugs:

1. **Human passwords are low-entropy.** `password: Faro2001%` scores ~2.9 bits/char and was rejected by a 3.0 threshold designed for machine tokens. Fix: explicit password keywords use a 2.5 bits/char floor but require 3 character classes.
2. **mod-97 alone accepts impossible IBANs.** Check digits `01`, `00`, `99` can satisfy mod-97 by congruence (`01 ≡ 98 mod 97`). Fix: enforce the ISO 13616 `02–98` range.

### Honest limitations

- The perfect validated scores reflect a **synthetic benchmark whose templates I wrote**; real prompts will contain formats and context not covered here. Treat these numbers as regression tests, not field accuracy.
- **No NER:** personal names, postal addresses, health data and free-text special-category data (GDPR Art. 9) are **not** detected. Production use should add an NER model (e.g. spaCy / Presidio) behind the same policy interface.
- Phone numbers, Spanish CIF/NSS and non-EU national IDs are not implemented.
- The leak metric counts a prompt as leaked when a **gold value appears verbatim** in the outgoing payload; partially masked values are not counted.

---

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"      # Windows (use .venv/bin/python on Linux/macOS)
.venv\Scripts\python.exe -m llm_dlp_gateway.cli benchmark --out-dir outputs --chart assets/dlp_gateway_overview.png
.venv\Scripts\python.exe -m pytest -v
```

### Run the gateway

```bash
python -m llm_dlp_gateway.cli serve --port 8088          # offline echo model by default
```

Optional real provider (any OpenAI-compatible `/chat/completions` endpoint; not exercised by the benchmark):

```bash
set DLP_UPSTREAM_URL=https://your-provider/v1
set DLP_UPSTREAM_API_KEY=...
set DLP_UPSTREAM_MODEL=your-model
python -m llm_dlp_gateway.cli serve
```

```bash
curl -X POST http://127.0.0.1:8088/v1/inspect -H "Content-Type: application/json" \
  -d "{\"text\": \"Nómina de 12345678Z a ES9121000418450200051332\", \"use_case\": \"general_assistant\"}"
```

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/inspect` | Findings (masked previews only), decision, reasons, regulatory references, sanitized text |
| `POST /v1/chat` | Sanitize → forward to provider → restore tokens in the answer; `403` on BLOCK |
| `GET /v1/audit/summary` | Decision and entity counts, human-oversight flags |
| `GET /healthz` | Liveness |

### Docker

```bash
docker build -t llm-dlp-gateway .
docker run --rm -p 8088:8088 llm-dlp-gateway
```

---

## Repository structure

```text
src/llm_dlp_gateway/
├── detectors.py   # naive baseline vs. checksum/context-validated detectors
├── policy.py      # ALLOW/REDACT/BLOCK, TokenVault, EU AI Act & GDPR routing, masking
├── gateway.py     # FastAPI app, echo/OpenAI-compatible upstreams, PII-free audit log
├── dataset.py     # reproducible span-labelled synthetic benchmark with look-alike traps
├── benchmark.py   # entity P/R/F1, leak rate, false interventions, round-trip, latency
├── plotting.py    # 4-panel dashboard
└── cli.py         # `benchmark` and `serve` commands
tests/test_gateway.py
```

## Author

**Alejandro Montejo de Luna** — AI Specialist | Data Analytics | Cybersecurity
MIT License — see [LICENSE](LICENSE).
