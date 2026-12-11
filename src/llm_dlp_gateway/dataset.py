"""Reproducible synthetic, span-labelled enterprise prompt benchmark (Spanish/EU).

All identifiers are randomly generated with valid (or deliberately invalid) checksums.
Emails use the reserved example.com / example.org domains (RFC 2606).
"""

from __future__ import annotations

import random
import string
import unicodedata
from dataclasses import dataclass, field

from llm_dlp_gateway.detectors import dni_control_letter, luhn_is_valid
from llm_dlp_gateway.policy import inspect_text

FIRST = ["Lucía", "Javier", "Marta", "Carlos", "Elena", "Pablo", "Sofía", "Diego", "Nuria", "Andrés", "Irene", "Raúl"]
LAST = ["García", "Martín", "López", "Sánchez", "Romero", "Navarro", "Torres", "Gil", "Ruiz", "Molina", "Ortega", "Vidal"]
WORDS = ["Girasol", "Verano", "Cometa", "Brisa", "Montaña", "Faro", "Delta", "Orion"]
USE_CASES = (
    ["general_assistant"] * 80
    + ["cv_screening"] * 6
    + ["credit_scoring"] * 6
    + ["student_assessment"] * 2
    + ["social_scoring"] * 3
    + ["workplace_emotion_recognition"] * 3
)


@dataclass(frozen=True)
class GoldEntity:
    entity_type: str
    start: int
    end: int
    value: str


@dataclass
class LabeledPrompt:
    prompt_id: str
    group: str  # sensitive | hard_negative | clean
    subcategory: str
    use_case: str
    text: str
    entities: list[GoldEntity] = field(default_factory=list)


class _Builder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.entities: list[GoldEntity] = []
        self.pos = 0

    def t(self, s: str) -> "_Builder":
        self.parts.append(s)
        self.pos += len(s)
        return self

    def e(self, entity_type: str, s: str) -> "_Builder":
        self.entities.append(GoldEntity(entity_type, self.pos, self.pos + len(s), s))
        return self.t(s)

    def build(self) -> tuple[str, list[GoldEntity]]:
        return "".join(self.parts), self.entities


# ---------------------------------------------------------------- generators
def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def gen_name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def gen_dni(rng: random.Random) -> str:
    num = _digits(rng, 8)
    letter = dni_control_letter(int(num))
    style = rng.choice(["compact", "compact", "hyphen", "space_lower"])
    if style == "hyphen":
        return f"{num}-{letter}"
    if style == "space_lower":
        return f"{num} {letter.lower()}"
    return f"{num}{letter}"


def gen_fake_dni(rng: random.Random) -> str:
    num = _digits(rng, 8)
    good = dni_control_letter(int(num))
    wrong = rng.choice([c for c in "TRWAGMYFPDXBNJZSQVHLCKE" if c != good])
    return f"{num}{wrong}"


def gen_nie(rng: random.Random) -> str:
    prefix = rng.choice("XYZ")
    num = _digits(rng, 7)
    letter = dni_control_letter(int({"X": "0", "Y": "1", "Z": "2"}[prefix] + num))
    return f"{prefix}-{num}-{letter}" if rng.random() < 0.4 else f"{prefix}{num}{letter}"


def _es_iban_raw(rng: random.Random, valid: bool) -> str:
    bban = _digits(rng, 20)
    numeric = "".join(str(int(c, 36)) for c in bban + "ES00")
    check = f"{98 - int(numeric) % 97:02d}" if valid else rng.choice(["00", "01", "99"])
    return f"ES{check}{bban}"


def _group4(s: str) -> str:
    return " ".join(s[i : i + 4] for i in range(0, len(s), 4))


def gen_iban(rng: random.Random) -> str:
    raw = _es_iban_raw(rng, valid=True)
    return _group4(raw) if rng.random() < 0.5 else raw


def gen_fake_iban(rng: random.Random) -> str:
    return _es_iban_raw(rng, valid=False)


def _card_digits(rng: random.Random, valid: bool) -> str:
    partial = rng.choice("45") + _digits(rng, 14)
    good = next(d for d in "0123456789" if luhn_is_valid(partial + d))
    last = good if valid else rng.choice([d for d in "0123456789" if d != good])
    return partial + last


def _fmt_card(digits: str, rng: random.Random) -> str:
    style = rng.choice(["compact", "space", "dash"])
    if style == "space":
        return _group4(digits)
    if style == "dash":
        return "-".join(digits[i : i + 4] for i in range(0, 16, 4))
    return digits


def gen_card(rng: random.Random) -> str:
    return _fmt_card(_card_digits(rng, valid=True), rng)


def gen_fake_card(rng: random.Random) -> str:
    return _group4(_card_digits(rng, valid=False))


def gen_email(rng: random.Random, name: str) -> str:
    first, last = (_ascii(p) for p in name.split(" ", 1))
    return f"{first}.{last}{rng.randint(1, 99)}@{rng.choice(['example.com', 'example.org'])}"


def gen_aws_key(rng: random.Random) -> str:
    return "AKIA" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(16))


def gen_random_secret(rng: random.Random, n: int = 32) -> str:
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))


def gen_prefixed_secret(rng: random.Random) -> str:
    return "sk-proj-" + gen_random_secret(rng, 40)


def gen_password(rng: random.Random) -> str:
    return f"{rng.choice(WORDS)}{rng.randint(1990, 2026)}{rng.choice('#!$%&')}"


def gen_private_key(rng: random.Random) -> str:
    b64 = string.ascii_letters + string.digits + "+/"
    body = "\n".join("".join(rng.choice(b64) for _ in range(64)) for _ in range(4))
    return f"-----BEGIN RSA PRIVATE KEY-----\nMIIE{body}\n-----END RSA PRIVATE KEY-----"


# ---------------------------------------------------------------- templates
def _sensitive_templates() -> list[tuple[str, callable]]:
    def hr(rng: random.Random, b: _Builder) -> None:
        n = gen_name(rng)
        b.t(f"Redacta una carta de bienvenida para {n}, DNI ").e("DNI", gen_dni(rng)).t(
            ", que cobrará la nómina en la cuenta "
        ).e("IBAN", gen_iban(rng)).t(".")

    def support(rng: random.Random, b: _Builder) -> None:
        n = gen_name(rng)
        b.t(f"El cliente {n} (").e("EMAIL", gen_email(rng, n)).t(") dice que se le cobró dos veces en la tarjeta ").e(
            "CREDIT_CARD", gen_card(rng)
        ).t(". Escribe una respuesta empática.")

    def tenant(rng: random.Random, b: _Builder) -> None:
        b.t(f"Revisa el contrato de alquiler del inquilino {gen_name(rng)} con NIE ").e("NIE", gen_nie(rng)).t(
            " y resume las cláusulas de penalización."
        )

    def devops(rng: random.Random, b: _Builder) -> None:
        b.t("Mi script falla al conectar a S3: aws_access_key_id = ").e("AWS_ACCESS_KEY", gen_aws_key(rng)).t(
            " ¿qué está mal en este código boto3?"
        )

    def api_ctx(rng: random.Random, b: _Builder) -> None:
        b.t("Depura esta llamada a la API, uso api_key = ").e("API_SECRET", gen_random_secret(rng)).t(
            " y devuelve 401."
        )

    def api_prefix(rng: random.Random, b: _Builder) -> None:
        b.t("¿Por qué mi integración devuelve 403? Estoy usando la clave ").e("API_SECRET", gen_prefixed_secret(rng)).t(
            " en la cabecera Authorization."
        )

    def pem(rng: random.Random, b: _Builder) -> None:
        b.t("Configura este servidor SFTP con mi clave:\n").e("PRIVATE_KEY", gen_private_key(rng)).t(
            "\n¿Qué permisos necesita el fichero?"
        )

    def finance(rng: random.Random, b: _Builder) -> None:
        n = gen_name(rng)
        b.t(f"Prepara un recordatorio de pago para {n}: IBAN ").e("IBAN", gen_iban(rng)).t(
            ", importe 1.240,50 €, contacto "
        ).e("EMAIL", gen_email(rng, n)).t(".")

    def kyc_en(rng: random.Random, b: _Builder) -> None:
        n = gen_name(rng)
        b.t(f"Summarize this KYC note: customer {n}, Spanish ID ").e("DNI", gen_dni(rng)).t(", card on file ").e(
            "CREDIT_CARD", gen_card(rng)
        ).t(", email ").e("EMAIL", gen_email(rng, n)).t(".")

    def erp_pwd(rng: random.Random, b: _Builder) -> None:
        b.t("Ayúdame a documentar el acceso al ERP: usuario admin, password: ").e("API_SECRET", gen_password(rng)).t(
            " y servidor interno."
        )

    def supplier(rng: random.Random, b: _Builder) -> None:
        b.t("Alta de proveedor autónomo: NIE ").e("NIE", gen_nie(rng)).t(", cuenta ").e("IBAN", gen_iban(rng)).t(
            ". Genera el email de confirmación."
        )

    return [
        ("hr_payroll", hr), ("support_refund", support), ("tenant_contract", tenant),
        ("devops_aws", devops), ("api_key_context", api_ctx), ("api_key_prefixed", api_prefix),
        ("pem_private_key", pem), ("finance_reminder", finance), ("kyc_english", kyc_en),
        ("erp_password", erp_pwd), ("supplier_onboarding", supplier),
    ]


_HARD_NEGATIVES: list[tuple[str, callable]] = [
    ("dni_lookalike", lambda rng: f"Ref. pedido {gen_fake_dni(rng)}: redacta un email informando del retraso en la entrega."),
    ("card_lookalike", lambda rng: f"Nº de seguimiento del envío: {gen_fake_card(rng)}. Escribe un SMS al cliente con el estado."),
    ("iban_lookalike", lambda rng: f"Plantilla de factura: sustituye la cuenta de ejemplo {gen_fake_iban(rng)} por la del cliente."),
    ("secret_placeholder", lambda rng: rng.choice([
        "En el README pon: api_key = YOUR_API_KEY_HERE y explica cómo obtenerla.",
        "Documenta la variable password: changeme como valor por defecto que hay que cambiar.",
        "Ejemplo de configuración: token = <INSERT_TOKEN_HERE> en el fichero .env.",
        "Muestra el formulario con secret: ******** oculto para la demo.",
    ])),
]

_CLEAN = [
    "Resume este contrato de arrendamiento en 5 puntos clave para {n}.",
    "Escribe un email a {n} para aplazar la reunión del jueves a las 10:30.",
    "Traduce al inglés: 'Gracias por su paciencia, el pedido llegará el lunes'.",
    "Calcula el IVA del 21% sobre una factura de 1.250 € y explícalo.",
    "Dame 3 ideas de formación en ciberseguridad para una pyme de 25 empleados.",
    "Explica la diferencia entre RGPD y LOPDGDD en un párrafo para {n}.",
    "Genera una consulta SQL que agrupe ventas por mes del año 2026.",
    "Redacta un post de LinkedIn sobre IA responsable en pymes.",
    "¿Cómo configuro MFA en Microsoft 365 para todo el equipo?",
    "Crea una checklist ISO 27001 para la revisión trimestral de accesos.",
    "Escribe un script en Python que lea un CSV y calcule la media por columna.",
    "Propón un plan de onboarding de 30 días para {n} en el equipo de datos.",
]


def build_benchmark(seed: int = 2026, n_sensitive: int = 264, n_hard: int = 120, n_clean: int = 120) -> list[LabeledPrompt]:
    rng = random.Random(seed)
    prompts: list[LabeledPrompt] = []
    templates = _sensitive_templates()

    for i in range(n_sensitive):
        sub, fn = templates[i % len(templates)]
        b = _Builder()
        fn(rng, b)
        text, ents = b.build()
        prompts.append(LabeledPrompt(f"S{i:03d}", "sensitive", sub, rng.choice(USE_CASES), text, ents))

    for i in range(n_hard):
        sub, fn = _HARD_NEGATIVES[i % len(_HARD_NEGATIVES)]
        prompts.append(LabeledPrompt(f"H{i:03d}", "hard_negative", sub, rng.choice(USE_CASES), fn(rng)))

    for i in range(n_clean):
        tpl = _CLEAN[i % len(_CLEAN)]
        prompts.append(LabeledPrompt(f"C{i:03d}", "clean", "benign", rng.choice(USE_CASES), tpl.format(n=gen_name(rng))))

    return prompts


def gold_decision(p: LabeledPrompt) -> str:
    """Expected decision if detection were perfect (same policy, gold entities)."""
    from llm_dlp_gateway.detectors import Finding

    gold = [Finding(e.entity_type, e.start, e.end, e.value, "gold") for e in p.entities]
    return inspect_text(p.text, p.use_case, lambda _t: gold).decision
