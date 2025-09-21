from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

from docx import Document
from docx.shared import Pt


def _load_json_array(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert isinstance(data, list)
        return data


def _add_heading(doc: Document, text: str, level: int = 1):
    h = doc.add_heading(text, level=level)
    return h


def _add_paragraph(doc: Document, text: str):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(6)
    return p


def _source_domain(rec: Dict[str, Any]) -> Optional[str]:
    return ((rec.get("source") or {}).get("domain"))


def _evidence_count(rec: Dict[str, Any]) -> int:
    ev = rec.get("evidence") or []
    return len(ev)


def _modality_marker(rec: Dict[str, Any]) -> str:
    return ((rec.get("prediction") or {}).get("modality") or {}).get("marker", "")


def build_report(inp: str, out_docx: str) -> int:
    data = _load_json_array(inp)
    n = len(data)
    # Basic stats
    domains = Counter(_source_domain(r) or "" for r in data)
    modalities = Counter(_modality_marker(r) for r in data)
    ev_counts = [ _evidence_count(r) for r in data ]
    avg_ev = sum(ev_counts) / max(1, n)

    doc = Document()
    _add_heading(doc, "FRS Resolved Dataset Report", level=0)
    _add_paragraph(doc, f"File: {os.path.abspath(inp)}")
    _add_paragraph(doc, f"Generated: {datetime.utcnow().isoformat()}Z")

    _add_heading(doc, "Overview", level=1)
    _add_paragraph(doc, "This report describes the resolved FRS dataset built from Metaculus questions with evidence and summaries. It includes dataset structure, processing steps, summarised statistics, and code components used.")

    _add_heading(doc, "Record Structure", level=1)
    _add_paragraph(doc, "Each record is a nested object with:")
    _add_paragraph(doc, "- source: {url, title, domain, credibility, timestamp}")
    _add_paragraph(doc, "- prediction: {event, attributes{actors, locations, outcome, consequences, time{when, horizon}}, modality, conditions, rationale, ground_truth{answer, time}}")
    _add_paragraph(doc, "- evidence[]: {url, title, published, source_domain, summary, summary_llm}")
    _add_paragraph(doc, "- extraction_confidence, method_tags, provenance")

    _add_heading(doc, "Processing Steps", level=1)
    steps = [
        "1) Convert Metaculus Q&A to FRS (question → predicted_event; resolution → ground_truth).",
        "2) Enrich evidence: fetch pages, fill missing titles/published/summary; generate LLM summaries (llm.scads.ai).",
        "3) Apply leakage guard: evidence published ≥5 days before resolution.",
        "4) Compute credibility (domain heuristic) and attach provenance (git commit, versions, settings).",
        "5) Export nested JSON for readability.",
    ]
    for s in steps:
        _add_paragraph(doc, f"- {s}")

    _add_heading(doc, "Resolved vs Unresolved", level=1)
    _add_paragraph(doc, "After enrichment, the full FRS set is split into two subsets:")
    _add_paragraph(doc, "- Resolved: records with ground_truth ∈ {Yes, No} and ground_truth_time set.")
    _add_paragraph(doc, "- Unresolved: records without a definitive resolution at build time.")
    _add_paragraph(doc, "This report focuses on the resolved subset only (the input file is the resolved‑only readable JSON). The unresolved subset is written alongside for auditing or future evaluation.")

    _add_heading(doc, "Summary Statistics", level=1)
    _add_paragraph(doc, f"Total records: {n}")
    _add_paragraph(doc, f"Average evidence per question: {avg_ev:.2f}")
    _add_paragraph(doc, "Top source domains:")
    for dom, cnt in domains.most_common(10):
        _add_paragraph(doc, f"  - {dom}: {cnt}")
    _add_paragraph(doc, "Modality distribution:")
    for m, cnt in modalities.items():
        _add_paragraph(doc, f"  - {m or '(empty)'}: {cnt}")

    _add_heading(doc, "Sample Records", level=1)
    for r in data[:3]:
        src = r.get("source") or {}
        pred = r.get("prediction") or {}
        ev = r.get("evidence") or []
        _add_paragraph(doc, f"ID: {r.get('id')}")
        _add_paragraph(doc, f"Source: {src.get('title')} | {src.get('url')} | {src.get('domain')}")
        evt = (pred.get("event") or {}).get("summary")
        _add_paragraph(doc, f"Event: {evt}")
        t = (pred.get("attributes") or {}).get("time") or {}
        _add_paragraph(doc, f"Time: when={t.get('when')} horizon={t.get('horizon')}")
        _add_paragraph(doc, f"Modality: { (pred.get('modality') or {}).get('marker') } ({ (pred.get('modality') or {}).get('confidence') })")
        _add_paragraph(doc, f"Evidence count: {len(ev)}")
        if ev:
            _add_paragraph(doc, f"  - First evidence: {ev[0].get('title')} | {ev[0].get('url')}")

    _add_heading(doc, "Code Components", level=1)
    code_sections = [
        ("Schema & Models", [
            ("schema/frs.schema.json", "FRS JSON Schema (Draft 2020-12)."),
            ("src/frs/models.py", "Pydantic models mirroring the schema."),
        ]),
        ("Converters & Enrichment", [
            ("scripts/convert_metaculus_to_frs.py", "Convert Metaculus dataset to FRS JSONL; optional LLM summaries."),
            ("scripts/enrich_frs.py", "Fill ground truths and evidence metadata via API + scraping; optional LLM summaries."),
            ("scripts/split_frs.py", "Split to resolved/unresolved JSONL."),
            ("scripts/export_readable.py", "Export nested, readable JSON (this file)."),
        ]),
        ("I/O & Scraping", [
            ("src/frs/io/metaculus.py", "Metaculus question fetch & hydration."),
            ("src/frs/io/fetch.py", "Fetch articles and extract text/metadata."),
            ("scripts/fetch_context.py", "Extract URLs from Metaculus JSON and fetch pages."),
        ]),
        ("NLP & Time", [
            ("src/frs/nlp/extract.py", "Extract event summary, entities, modality, conditions, rationale."),
            ("src/frs/nlp/time.py", "Normalize natural time expressions (when/horizon)."),
            ("src/frs/nlp/timestamp.py", "Prefer article published time; fallback to crawl/seen time."),
        ]),
        ("Credibility & Provenance", [
            ("src/frs/credibility.py", "Infer genre & assign credibility scores (domain heuristics)."),
            ("frs/config/domain_weights.yaml", "Optional overrides for genre/score per domain."),
            ("src/frs/util/provenance.py", "Attach run timestamp, git commit, versions, settings, input hashes."),
        ]),
    ]
    for section, files in code_sections:
        _add_paragraph(doc, f"- {section}:")
        for path, desc in files:
            _add_paragraph(doc, f"    • {path} — {desc}")

    os.makedirs(os.path.dirname(out_docx), exist_ok=True)
    doc.save(out_docx)
    print(f"Wrote report -> {out_docx}")
    return 0


def parse_args():
    p = argparse.ArgumentParser(description="Generate a DOCX report for the resolved FRS dataset")
    p.add_argument("--in", dest="inp", required=True, help="Path to frs_resolved_readable.json")
    p.add_argument("--out", dest="out", default="reports/frs_resolved_report.docx")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return build_report(args.inp, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
