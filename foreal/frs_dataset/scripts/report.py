from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from typing import Dict, Optional


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]


def _write_csv(path: str, rows: list[list[str | int | float]], header: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def compute_metrics(
    clean_path: str,
    orig_path: Optional[str],
    dedup_path: Optional[str],
    conflicts_csv: Optional[str],
    gate_stats_json: Optional[str],
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    clean = _read_jsonl(clean_path)
    orig = _read_jsonl(orig_path) if orig_path else []
    dedup = _read_jsonl(dedup_path) if dedup_path else []

    n = len(clean)
    cov = {
        "actors": sum(1 for r in clean if (r.get("predicted_attributes", {}).get("actors") or [])),
        "locations": sum(1 for r in clean if (r.get("predicted_attributes", {}).get("locations") or [])),
        "conditions": sum(1 for r in clean if (r.get("conditions") or [])),
        "rationale": sum(1 for r in clean if r.get("rationale")),
        "time_when": sum(1 for r in clean if (r.get("predicted_attributes", {}).get("time", {}).get("when"))),
        "time_horizon": sum(1 for r in clean if (r.get("predicted_attributes", {}).get("time", {}).get("horizon"))),
    }
    mod_counts = Counter((r.get("modality", {}) or {}).get("marker", "") for r in clean)
    avg_cred = sum(float(r.get("source_credibility", 0.0) or 0.0) for r in clean) / max(1, n)
    stage_counts = Counter()
    for r in clean:
        tags = r.get("method_tags") or []
        for t in tags:
            if t.startswith("cascade_stage:"):
                try:
                    stage = int(t.split(":")[1])
                    stage_counts[stage] += 1
                except Exception:
                    pass
    prop_time = (cov["time_when"] + cov["time_horizon"]) / max(1, n)
    dup_rate = None
    if orig:
        dup_rate = 1.0 - (len(dedup) / max(1, len(orig))) if dedup else None
    conflict_rate = None
    if conflicts_csv and os.path.exists(conflicts_csv):
        rows = list(csv.DictReader(open(conflicts_csv, "r", encoding="utf-8")))
        total_groups = len(rows)
        conflict_groups = sum(1 for r in rows if (int(r.get("stance_conflict", "0") or 0) > 0 or (r.get("unique_when") or "").count("|") > 0))
        conflict_rate = conflict_groups / max(1, total_groups)
    past_future_drop_rate = None
    if gate_stats_json and os.path.exists(gate_stats_json):
        stats = json.load(open(gate_stats_json, "r", encoding="utf-8"))
        total = int(stats.get("total", 0))
        dropped = int(stats.get("not_future_vs_doc", 0))
        past_future_drop_rate = dropped / max(1, total)

    summary_rows = [
        ["count_clean", n],
        ["avg_credibility", f"{avg_cred:.3f}"],
        ["prop_time", f"{prop_time:.3f}"],
        ["dup_rate", f"{dup_rate:.3f}" if dup_rate is not None else ""],
        ["conflict_rate", f"{conflict_rate:.3f}" if conflict_rate is not None else ""],
        ["past_future_drop_rate", f"{past_future_drop_rate:.3f}" if past_future_drop_rate is not None else ""],
    ]
    _write_csv(os.path.join(out_dir, "summary_metrics.csv"), summary_rows, ["metric", "value"])

    cov_rows = [[k, v, f"{(v / max(1, n)):.3f}"] for k, v in cov.items()]
    _write_csv(os.path.join(out_dir, "component_coverage.csv"), cov_rows, ["component", "count", "proportion"])

    mod_rows = [[k or "", v, f"{(v / max(1, n)):.3f}"] for k, v in mod_counts.items()]
    _write_csv(os.path.join(out_dir, "modality_distribution.csv"), mod_rows, ["marker", "count", "proportion"])

    stage_rows = [[str(k), v, f"{(v / max(1, n)):.3f}"] for k, v in sorted(stage_counts.items())]
    _write_csv(os.path.join(out_dir, "stage_contribution.csv"), stage_rows, ["stage", "count", "proportion"])


def write_data_card(path: str, window_start: str, window_end: str) -> None:
    content = f"""
DATA CARD: FRS Dataset
======================

Overview
- This dataset contains forecast-related statements extracted from web articles using a four-stage cascade (regex time expressions, optional temporal taggers, keyword scoring, optional neural classifier), normalized and assembled into the FRS schema.

Reproducibility
- Code: commit pinned at build time in each record's provenance.code_commit
- Data pipeline:
  1) Pull Metaculus in-window ({window_start} to {window_end})
  2) Fetch linked pages and normalize documents
  3) Cascade to select future-related sentences
  4) Time normalization and validity filters (future vs doc, leakage guard)
  5) Assemble FRS and validate against JSON Schema (Draft 2020-12)
  6) Deduplicate via MinHash LSH, report conflicts (time/stance)
  7) QA gates to produce release

Known Limitations
- Temporal resolution can be ambiguous (e.g., SUTime/HeidelTime not always available; fallback regex/dateparser may over/under-resolve).
- Sentence splitter is regex-based when spaCy not installed; may split poorly in edge cases.
- Credibility heuristics are domain-based and coarse.
- Deduplication via MinHash can over-merge very short or generic statements.
- Leakage guard relies on available resolution/publish times; missing values skip checks.

Date Window
- Target period: {window_start} to {window_end}

Licensing & Use
- Ensure compliance with source site ToS and robots.txt.
- This dataset is provided as-is for research.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute dataset reports and generate a data card")
    p.add_argument("--clean", default="data/release/frs_clean.jsonl")
    p.add_argument("--orig", default="data/processed/frs.jsonl")
    p.add_argument("--dedup", default="data/processed/frs_dedup.jsonl")
    p.add_argument("--conflicts", default="reports/conflicts.csv")
    p.add_argument("--gate-stats", default="reports/gate_stats.json")
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--data-card", default="DATA_CARD.md")
    p.add_argument("--window-start", default="2025-01-20")
    p.add_argument("--window-end", default="2025-09-30")
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    compute_metrics(args.clean, args.orig, args.dedup, args.conflicts, args.gate_stats, args.out_dir)
    write_data_card(args.data_card, args.window_start, args.window_end)
    print(f"Reports written to {args.out_dir} and data card at {args.data_card}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
