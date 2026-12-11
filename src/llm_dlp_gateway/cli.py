"""CLI: run the reproducible benchmark or serve the gateway."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

from llm_dlp_gateway.benchmark import per_subcategory_leaks, run_benchmark
from llm_dlp_gateway.dataset import build_benchmark
from llm_dlp_gateway.plotting import render_dashboard


def cmd_benchmark(out_dir: Path, chart: Path, seed: int) -> int:
    prompts = build_benchmark(seed=seed)
    report = run_benchmark(prompts)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with (out_dir / "per_type_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["detector", "entity_type", "tp", "fp", "fn", "precision", "recall", "f1"])
        for name, d in report.detectors.items():
            for et, m in d.per_type.items():
                w.writerow([name, et, m.tp, m.fp, m.fn, m.precision, m.recall, m.f1])

    totals = dict(Counter(p.subcategory for p in prompts if p.entities))
    leaks = {k: per_subcategory_leaks(prompts, k) for k in ("naive_regex", "validated_dlp")}
    (out_dir / "scenario_leaks.json").write_text(json.dumps({"totals": totals, "leaks": leaks}, indent=2), encoding="utf-8")
    render_dashboard(report, leaks, totals, chart)

    print(f"LLM DLP Gateway Benchmark | {report.n_prompts} prompts | {report.n_gold_entities} gold entities | seed={seed}")
    for name, d in report.detectors.items():
        print(
            f"  {name:<14} P={d.entity_precision:.3f} R={d.entity_recall:.3f} F1={d.entity_f1:.3f} | "
            f"leak={d.leak_rate_pct:.2f}% ({d.leaked_prompts}/{d.sensitive_prompts}) | "
            f"false_interv={d.false_intervention_rate_pct:.2f}% ({d.false_interventions}/{d.benign_prompts}) | "
            f"decision_acc={d.decision_accuracy_pct:.2f}% | roundtrip={d.roundtrip_exact}/{d.roundtrip_checked} | "
            f"lat_med={d.latency_ms_median:.3f}ms p95={d.latency_ms_p95:.3f}ms"
        )
    print(f"Artifacts written to {out_dir} and {chart}")
    return 0


def cmd_serve(host: str, port: int, audit: Path) -> int:
    import uvicorn

    from llm_dlp_gateway.gateway import OpenAICompatibleUpstream, create_app

    upstream = None
    if os.environ.get("DLP_UPSTREAM_URL"):
        upstream = OpenAICompatibleUpstream(
            os.environ["DLP_UPSTREAM_URL"], os.environ.get("DLP_UPSTREAM_API_KEY", ""), os.environ.get("DLP_UPSTREAM_MODEL", "gpt-4o-mini")
        )
    uvicorn.run(create_app(upstream=upstream, audit_path=audit), host=host, port=port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM DLP & EU AI Act Gateway")
    sub = parser.add_subparsers(dest="cmd")
    b = sub.add_parser("benchmark", help="Run the reproducible labelled benchmark (default).")
    b.add_argument("--out-dir", type=Path, default=Path("outputs"))
    b.add_argument("--chart", type=Path, default=Path("assets/dlp_gateway_overview.png"))
    b.add_argument("--seed", type=int, default=2026)
    s = sub.add_parser("serve", help="Serve the FastAPI gateway.")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8088)
    s.add_argument("--audit", type=Path, default=Path("audit_logs/gateway_audit.jsonl"))
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        return cmd_serve(args.host, args.port, args.audit)
    if args.cmd is None:
        return cmd_benchmark(Path("outputs"), Path("assets/dlp_gateway_overview.png"), 2026)
    return cmd_benchmark(args.out_dir, args.chart, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
