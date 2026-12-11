"""4-panel dashboard for the LLM DLP gateway benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm_dlp_gateway.benchmark import BenchmarkReport

COLORS = {"no_dlp": "#94A3B8", "naive_regex": "#F59E0B", "validated_dlp": "#059669"}
LABELS = {"no_dlp": "No DLP", "naive_regex": "Naive regex", "validated_dlp": "Validated DLP"}


def render_dashboard(report: BenchmarkReport, scenario_leaks: dict[str, dict[str, int]], scenario_totals: dict[str, int], out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#334155", "grid.color": "#CBD5E1", "grid.linestyle": "--", "grid.alpha": 0.6})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    naive, val, none = (report.detectors[k] for k in ("naive_regex", "validated_dlp", "no_dlp"))

    fig.suptitle("LLM DLP & EU AI Act Gateway: Validated PII/Secret Detection Before Prompts Leave the Perimeter", fontsize=14.5, fontweight="bold", color="#0F172A", y=0.978)
    fig.text(
        0.5, 0.94,
        f"{report.n_prompts} labelled prompts ({report.n_gold_entities} sensitive entities, {report.n_hard_negative} look-alike traps)  |  "
        f"Prompt leak rate: No DLP {none.leak_rate_pct:.1f}% → Naive {naive.leak_rate_pct:.1f}% → Validated {val.leak_rate_pct:.1f}%  |  "
        f"False interventions: Naive {naive.false_intervention_rate_pct:.1f}% → Validated {val.false_intervention_rate_pct:.1f}%",
        ha="center", fontsize=9.6, fontweight="bold", color="#334155",
    )

    # Panel 1: per-type F1
    ax = axes[0, 0]
    types = list(val.per_type.keys())
    y = np.arange(len(types))[::-1]
    h = 0.38
    nf = [naive.per_type[t].f1 for t in types]
    vf = [val.per_type[t].f1 for t in types]
    ax.barh(y + h / 2, nf, h, color=COLORS["naive_regex"], edgecolor="#1E293B", linewidth=0.5, label="Naive regex")
    ax.barh(y - h / 2, vf, h, color=COLORS["validated_dlp"], edgecolor="#1E293B", linewidth=0.5, label="Validated DLP")
    for yi, a, b in zip(y, nf, vf):
        ax.text(a + 0.01, yi + h / 2, f"{a:.2f}", va="center", fontsize=7.6)
        ax.text(b + 0.01, yi - h / 2, f"{b:.2f}", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t} (n={report.gold_entities_by_type[t]})" for t in types], fontsize=8.2, fontweight="bold")
    ax.set_xlim(0, 1.18)
    ax.set_ylim(-0.7, len(types) + 0.5)
    ax.set_xlabel("Entity-level F1 (span overlap + correct type)", fontsize=9)
    ax.set_title("1. Detection Quality per Entity Type", fontsize=11.2, fontweight="bold", pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="upper center", ncol=2, fontsize=8)

    # Panel 2: hard-negative false positives
    ax = axes[0, 1]
    cats = ["dni_lookalike", "card_lookalike", "iban_lookalike", "secret_placeholder"]
    nice = ["DNI wrong\ncontrol letter", "Tracking no.\nfails Luhn", "IBAN fails\nmod-97", "Secret\nplaceholders"]
    x = np.arange(len(cats))
    w = 0.36
    nv = [naive.hard_negative_false_positives.get(c, 0) for c in cats]
    vv = [val.hard_negative_false_positives.get(c, 0) for c in cats]
    b1 = ax.bar(x - w / 2, nv, w, color=COLORS["naive_regex"], edgecolor="#1E293B", linewidth=0.5, label="Naive regex")
    b2 = ax.bar(x + w / 2, vv, w, color=COLORS["validated_dlp"], edgecolor="#1E293B", linewidth=0.5, label="Validated DLP")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{int(bar.get_height())}", ha="center", fontsize=9, fontweight="bold")
    per_cat = report.n_hard_negative // len(cats)
    ax.set_xticks(x)
    ax.set_xticklabels(nice, fontsize=8.6)
    ax.set_ylim(0, per_cat * 1.25)
    ax.set_ylabel(f"False positives (out of {per_cat} trap prompts each)", fontsize=9)
    ax.set_title("2. Look-alike Traps: Checksums & Context Kill False Alarms", fontsize=11.2, fontweight="bold", pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8)

    # Panel 3: prompt-level outcomes
    ax = axes[1, 0]
    metrics = ["Leak rate\n(sensitive prompts)", "False interventions\n(benign prompts)", "Policy decision\naccuracy"]
    x = np.arange(len(metrics))
    w = 0.26
    for i, key in enumerate(["no_dlp", "naive_regex", "validated_dlp"]):
        d = report.detectors[key]
        vals = [d.leak_rate_pct, d.false_intervention_rate_pct, d.decision_accuracy_pct]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[key], edgecolor="#1E293B", linewidth=0.5, label=LABELS[key])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("%", fontsize=9)
    ax.set_title("3. Gateway Outcomes (ALLOW / REDACT / BLOCK policy)", fontsize=11.2, fontweight="bold", pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=3, fontsize=8)

    # Panel 4: leaks by scenario
    ax = axes[1, 1]
    scen = sorted(scenario_totals.keys())
    y = np.arange(len(scen))[::-1]
    h = 0.38
    nl = [100 * scenario_leaks["naive_regex"].get(s, 0) / scenario_totals[s] for s in scen]
    vl = [100 * scenario_leaks["validated_dlp"].get(s, 0) / scenario_totals[s] for s in scen]
    ax.barh(y + h / 2, nl, h, color=COLORS["naive_regex"], edgecolor="#1E293B", linewidth=0.5, label="Naive regex")
    ax.barh(y - h / 2, vl, h, color=COLORS["validated_dlp"], edgecolor="#1E293B", linewidth=0.5, label="Validated DLP")
    for yi, a, b in zip(y, nl, vl):
        ax.text(a + 1, yi + h / 2, f"{a:.0f}%", va="center", fontsize=7.6)
        ax.text(b + 1, yi - h / 2, f"{b:.0f}%", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("_", " ") for s in scen], fontsize=8.2, fontweight="bold")
    ax.set_xlim(0, 118)
    ax.set_xlabel("% of scenario prompts where a raw sensitive value reached the LLM", fontsize=9)
    ax.set_title("4. Where Naive DLP Leaks (by business scenario)", fontsize=11.2, fontweight="bold", pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
