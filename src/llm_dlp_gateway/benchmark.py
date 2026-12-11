"""Benchmark: no DLP vs. naive regex vs. validated DLP on the labelled prompt set."""

from __future__ import annotations

import statistics
import time
from collections import Counter, defaultdict

from pydantic import BaseModel

from llm_dlp_gateway.dataset import LabeledPrompt, gold_decision
from llm_dlp_gateway.detectors import DETECTORS, ENTITY_TYPES
from llm_dlp_gateway.policy import InspectionResult, TokenVault, inspect_text


class TypeMetrics(BaseModel):
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


class DetectorReport(BaseModel):
    detector: str
    entity_precision: float
    entity_recall: float
    entity_f1: float
    per_type: dict[str, TypeMetrics]
    hard_negative_false_positives: dict[str, int]
    sensitive_prompts: int
    leaked_prompts: int
    leak_rate_pct: float
    leaked_values_by_type: dict[str, int]
    benign_prompts: int
    false_interventions: int
    false_intervention_rate_pct: float
    decision_accuracy_pct: float
    decisions: dict[str, int]
    roundtrip_checked: int
    roundtrip_exact: int
    latency_ms_median: float
    latency_ms_p95: float


class BenchmarkReport(BaseModel):
    n_prompts: int
    n_sensitive: int
    n_hard_negative: int
    n_clean: int
    n_gold_entities: int
    gold_entities_by_type: dict[str, int]
    use_case_counts: dict[str, int]
    gold_decisions: dict[str, int]
    detectors: dict[str, DetectorReport]


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def evaluate_detector(name: str, prompts: list[LabeledPrompt]) -> DetectorReport:
    detector = DETECTORS[name]
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    hard_fp: Counter = Counter()
    leaked_by_type: Counter = Counter()
    decisions: Counter = Counter()
    leaked_prompts = sensitive = benign = false_int = correct = 0
    rt_checked = rt_exact = 0
    latencies: list[float] = []

    for p in prompts:
        vault = TokenVault()
        t0 = time.perf_counter()
        if name == "no_dlp":  # no gateway at all: everything is forwarded verbatim
            res = InspectionResult("ALLOW", ["No gateway"], [], p.text, "UNCHECKED", False)
        else:
            res = inspect_text(p.text, p.use_case, detector, vault)
        latencies.append((time.perf_counter() - t0) * 1000)
        decisions[res.decision] += 1
        if res.decision == gold_decision(p):
            correct += 1

        matched_pred: set[int] = set()
        for g in p.entities:
            hit = next(
                (i for i, f in enumerate(res.findings)
                 if i not in matched_pred and f.entity_type == g.entity_type and f.start < g.end and g.start < f.end),
                None,
            )
            if hit is None:
                fn[g.entity_type] += 1
            else:
                matched_pred.add(hit)
                tp[g.entity_type] += 1
        for i, f in enumerate(res.findings):
            if i not in matched_pred:
                fp[f.entity_type] += 1
                if p.group == "hard_negative":
                    hard_fp[p.subcategory] += 1

        if p.entities:
            sensitive += 1
            out = res.outgoing_text
            leaked = [g for g in p.entities if out is not None and g.value in out]
            if leaked:
                leaked_prompts += 1
                leaked_by_type.update(g.entity_type for g in leaked)
        elif p.use_case not in {"social_scoring", "untargeted_face_scraping", "workplace_emotion_recognition"}:
            benign += 1
            if res.decision != "ALLOW" or res.outgoing_text != p.text:
                false_int += 1

        if res.decision == "REDACT" and res.outgoing_text is not None:
            rt_checked += 1
            echoed = f"Resumen: {res.outgoing_text}"
            if vault.detokenize(echoed) == f"Resumen: {p.text}":
                rt_exact += 1

    per_type: dict[str, TypeMetrics] = {}
    for et in ENTITY_TYPES:
        pr, rc, f1 = _prf(tp[et], fp[et], fn[et])
        per_type[et] = TypeMetrics(tp=tp[et], fp=fp[et], fn=fn[et], precision=pr, recall=rc, f1=f1)
    P, R, F = _prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    lat_sorted = sorted(latencies)

    return DetectorReport(
        detector=name,
        entity_precision=P,
        entity_recall=R,
        entity_f1=F,
        per_type=per_type,
        hard_negative_false_positives=dict(hard_fp),
        sensitive_prompts=sensitive,
        leaked_prompts=leaked_prompts,
        leak_rate_pct=round(100 * leaked_prompts / sensitive, 2) if sensitive else 0.0,
        leaked_values_by_type=dict(leaked_by_type),
        benign_prompts=benign,
        false_interventions=false_int,
        false_intervention_rate_pct=round(100 * false_int / benign, 2) if benign else 0.0,
        decision_accuracy_pct=round(100 * correct / len(prompts), 2),
        decisions=dict(decisions),
        roundtrip_checked=rt_checked,
        roundtrip_exact=rt_exact,
        latency_ms_median=round(statistics.median(latencies), 4),
        latency_ms_p95=round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 4),
    )


def run_benchmark(prompts: list[LabeledPrompt]) -> BenchmarkReport:
    gold_types: Counter = Counter(e.entity_type for p in prompts for e in p.entities)
    groups = Counter(p.group for p in prompts)
    return BenchmarkReport(
        n_prompts=len(prompts),
        n_sensitive=groups["sensitive"],
        n_hard_negative=groups["hard_negative"],
        n_clean=groups["clean"],
        n_gold_entities=sum(gold_types.values()),
        gold_entities_by_type={et: gold_types[et] for et in ENTITY_TYPES},
        use_case_counts=dict(Counter(p.use_case for p in prompts)),
        gold_decisions=dict(Counter(gold_decision(p) for p in prompts)),
        detectors={name: evaluate_detector(name, prompts) for name in DETECTORS},
    )


def per_subcategory_leaks(prompts: list[LabeledPrompt], detector_name: str) -> dict[str, int]:
    detector = DETECTORS[detector_name]
    out: dict[str, int] = defaultdict(int)
    for p in prompts:
        if not p.entities:
            continue
        res = inspect_text(p.text, p.use_case, detector)
        if res.outgoing_text is not None and any(g.value in res.outgoing_text for g in p.entities):
            out[p.subcategory] += 1
    return dict(out)
