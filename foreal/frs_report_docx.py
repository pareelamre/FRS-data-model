#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import seaborn as sns
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from docx.oxml.ns import qn
from collections import Counter, defaultdict
from urllib.parse import urlparse


FIG_DIR = "figs"


def ensure_figdir(path: str = FIG_DIR) -> None:
    os.makedirs(path, exist_ok=True)


def savefig(name: str) -> str:
    p = os.path.join(FIG_DIR, name)
    plt.tight_layout()
    plt.savefig(p, dpi=200, bbox_inches="tight")
    plt.close()
    return p


def domain(url: str | None) -> str:
    if not url:
        return ""
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_dataset_overview(doc: Document, q_path: str) -> Dict[str, Any]:
    data = load_json(q_path)
    n = len(data)
    arts_per_q = [len(q.get("news_articles", [])) for q in data]
    sns.set(style="whitegrid")
    plt.figure(figsize=(6, 3.2))
    sns.histplot(arts_per_q, bins=range(0, max(arts_per_q + [0]) + 2), color="#4C72B0")
    plt.xlabel("Articles per Question")
    plt.ylabel("Count")
    plt.title("Distribution of Articles per Metaculus Question (n={})".format(n))
    fig1 = savefig("articles_per_question.png")

    p = doc.add_paragraph()
    p.add_run("Dataset Overview").bold = True
    doc.add_paragraph(f"Questions: {n}")
    doc.add_paragraph(f"Median articles per question: {int(sorted(arts_per_q)[len(arts_per_q)//2])}")
    doc.add_picture(fig1, width=Inches(5.8))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER

    return {"n_questions": n, "arts_per_q": arts_per_q}


def build_frs_section(doc: Document, frs_path: str) -> Dict[str, Any]:
    frs = load_json(frs_path)
    n = len(frs)
    modalities = Counter((r.get("modality") or "").lower() for r in frs)
    cred = Counter((r.get("credibility") or "Unknown") for r in frs)

    # Modality bar
    plt.figure(figsize=(6, 3.2))
    items = sorted((k or "").strip() or "unknown" for k in modalities.keys())
    vals = [modalities[k] for k in items]
    sns.barplot(x=items, y=vals, color="#55A868")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Count")
    plt.title("FRS Modalities (n={})".format(n))
    fig2 = savefig("frs_modalities.png")

    # Credibility bar
    plt.figure(figsize=(4.5, 3.0))
    c_items = ["High", "Medium", "Unknown"]
    c_vals = [cred.get(k, 0) for k in c_items]
    sns.barplot(x=c_items, y=c_vals, color="#C44E52")
    plt.ylabel("Count")
    plt.title("Source Credibility")
    fig3 = savefig("frs_credibility.png")

    p = doc.add_paragraph()
    p.add_run("FRS Extraction").bold = True
    doc.add_paragraph(
        "We extract future-referencing statements (FRS) from article text using heuristic patterns "
        "for future modality (e.g., 'will', 'likely to'), conditions ('if ...'), rationale ('because ...'), "
        "and date hints ('by/after/in ...')."
    )
    doc.add_paragraph(f"Extracted FRS: {n}")
    doc.add_picture(fig2, width=Inches(5.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(fig3, width=Inches(3.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    return {"n_frs": n, "modalities": modalities, "credibility": cred}


def build_groups_section(doc: Document, groups_path: str) -> Dict[str, Any]:
    groups = load_json(groups_path)
    sizes = [g.get("size", 0) for g in groups]
    ge2 = [s for s in sizes if s >= 2]

    plt.figure(figsize=(6, 3.2))
    sns.histplot(sizes, bins=range(1, max(sizes + [1]) + 2), color="#8172B2")
    plt.xlabel("Group Size")
    plt.ylabel("Count")
    plt.title("Group Size Distribution (prob ≥ 0.60)")
    fig4 = savefig("group_size_hist.png")

    p = doc.add_paragraph()
    p.add_run("Grouping at Probability ≥ 0.60").bold = True
    doc.add_paragraph(
        "We learn a pairwise classifier (L2-regularized logistic regression) to predict if two FRS items "
        "are about the same future event and rationale. Pairs with probability ≥ 0.60 are linked and "
        "merged into clusters via union-find."
    )
    doc.add_paragraph(f"Total groups: {len(groups)}; groups with size ≥ 2: {len(ge2)}; members in size ≥ 2 groups: {sum(ge2)}")
    doc.add_picture(fig4, width=Inches(5.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Top-5 table
    top = sorted(groups, key=lambda g: g.get("size", 0), reverse=True)[:5]
    doc.add_paragraph("Top-5 Groups (Event exemplar, size, credibility mix)")
    table = doc.add_table(rows=1, cols=3)
    hdr = table.rows[0].cells
    hdr[0].text = "Event Exemplar"
    hdr[1].text = "Size"
    hdr[2].text = "Credibility Mix"
    for g in top:
        row = table.add_row().cells
        row[0].text = (g.get("event_exemplar") or "")[:300]
        row[1].text = str(g.get("size", 0))
        cred = Counter(m.get("credibility") for m in g.get("members", []))
        row[2].text = ", ".join(f"{k}:{v}" for k, v in cred.items())

    return {"n_groups": len(groups), "sizes": sizes}


def build_rationale_aggregation(doc: Document, groups_path: str, top_n: int = 10):
    groups = load_json(groups_path)
    # Sort by size then score if present
    groups_sorted = sorted(groups, key=lambda g: (g.get("size", 0), g.get("final_score", 0)), reverse=True)
    top = groups_sorted[:top_n]
    doc.add_paragraph()
    p = doc.add_paragraph("Rationale Aggregation"); p.runs[0].bold = True
    doc.add_paragraph(
        "We examine top clusters for coherence of rationale and present exemplar event+rationale pairs with source credibility mixes."
    )
    table = doc.add_table(rows=1, cols=5)
    hdr = table.rows[0].cells
    hdr[0].text = "Group"
    hdr[1].text = "Size"
    hdr[2].text = "Event Exemplar"
    hdr[3].text = "Rationale Exemplar"
    hdr[4].text = "Credibility Mix"
    for g in top:
        members = g.get("members", [])
        # Credibility mix
        from collections import Counter
        cred = Counter(m.get("credibility", "?") for m in members)
        mix = ", ".join(f"{k}:{v}" for k, v in cred.items()) if cred else ""
        row = table.add_row().cells
        row[0].text = str(g.get("group_id"))
        row[1].text = str(g.get("size", 0))
        row[2].text = (g.get("event_exemplar") or "")[:300]
        row[3].text = (g.get("rationale_exemplar") or "")[:300]
        row[4].text = mix


def build_forecast_results(doc: Document, csv_path: str, summary_path: str, plot_path: str):
    doc.add_paragraph()
    p = doc.add_paragraph("Forecast Results"); p.runs[0].bold = True
    # Summary
    try:
        summary = json.load(open(summary_path, "r", encoding="utf-8"))
        doc.add_paragraph(f"Saved results: {summary.get('count', 0)}; Avg confidence: {summary.get('avg_confidence', 0):.2f}; >=0.8: {summary.get('ge_0.8', 0)}; >=0.9: {summary.get('ge_0.9', 0)}")
    except Exception:
        doc.add_paragraph("Saved results: (summary unavailable)")
    # Plot
    try:
        doc.add_picture(plot_path, width=Inches(5.0))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    except Exception:
        pass
    # Top few rows from CSV
    try:
        import csv
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [next(reader) for _ in range(5)]
        table = doc.add_table(rows=1, cols=3)
        hdr = table.rows[0].cells
        hdr[0].text = "Question"
        hdr[1].text = "Confidence"
        hdr[2].text = "Resolve Date"
        for r in rows:
            row = table.add_row().cells
            row[0].text = r.get("question", "")[:250]
            row[1].text = str(r.get("confidence", ""))
            row[2].text = r.get("resolve_date", "")
    except Exception:
        pass


def add_title(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(18)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(f"Generated: {datetime.utcnow().isoformat()}Z")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_methodology(doc: Document) -> None:
    doc.add_paragraph()
    doc.add_paragraph("Methodology").runs[0].bold = True
    doc.add_paragraph(
        "Scraping: Metaculus questions via public API; GNews for article discovery with Google News RSS fallback; "
        "newspaper3k for article text. Criteria: min 3 articles per question, resolution date ≤ 2025-12-31."
    )
    doc.add_paragraph(
        "FRS Extraction: heuristic pattern matching for future modality, temporal attributes, conditions, and rationale; "
        "credibility approximated by source domain."
    )
    doc.add_paragraph(
        "Grouping: L2-regularized logistic regression on token-based similarities (event and rationale); pairs with probability ≥ 0.60 "
        "are clustered via union-find to reflect consensus."
    )


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Build publication-quality Word report for the FRS dataset")
    ap.add_argument("--questions", default="questions_for_predicting.json")
    ap.add_argument("--frs", default="frs_dataset.json")
    ap.add_argument("--groups", default="frs_groups_model_th60.json")
    ap.add_argument("--out", default="FRS_Report_0_60.docx")
    args = ap.parse_args()

    ensure_figdir()
    doc = Document()
    add_title(doc, "Future-Referencing Statements (FRS): Dataset and Grouping at Probability ≥ 0.60")
    add_methodology(doc)
    # New section: Document genres & datasets (FEP-CW)
    doc.add_paragraph()
    doc.add_paragraph("Document Genres and Datasets (FEP-CW)").runs[0].bold = True
    doc.add_paragraph(
        "We survey document genres and datasets used for Future Event Prediction and Claim/Will (FEP-CW). "
        "Most methods leverage news articles, tweets, and web pages, while dedicated forecasting hubs (e.g., Sigma Scan, Metaculus, Future Timeline) "
        "aggregate predictions from news, research, reports, and community activity. News dominates due to availability and timeliness; prior work showed that nearly one-third "
        "of sentences in news reference the future, making news a practical backbone for forecasting corpora."
    )
    doc.add_paragraph(
        "Representative datasets: FORECASTQA converts English news to <Question, Answer, Timestamp> triples (binary/MCQ) but suffers from ambiguity and limited context due to crowdsourcing; "
        "Autocast/IntervalQA offer clearer task structures (True/False, MCQ, numerical intervals) yet still require grounding to events; curated binary question sets focus LLM evaluation; "
        "event-pair temporal datasets capture ordering (useful for timeline reasoning, not directly forecasting); TimeLlaMA’s ExpTime blends documents, questions, predictions, and explanations; "
        "future vs. non-future sentence datasets benchmark detection. Multilingual datasets broaden coverage but add normalization challenges."
    )
    # Table 1: Common dataset formats (summary)
    table = doc.add_table(rows=1, cols=6)
    hdr = table.rows[0].cells
    hdr[0].text = "Dataset"
    hdr[1].text = "Sources"
    hdr[2].text = "Task Type"
    hdr[3].text = "Unit/Format"
    hdr[4].text = "Strengths"
    hdr[5].text = "Limitations"
    rows = [
        ("FORECASTQA", "News", "QA (binary/MCQ)", "<Q,A,Timestamp>", "Question-centric", "Ambiguity; context gaps"),
        ("Autocast / IntervalQA", "Forecast hubs + news", "T/F/MCQ/Numeric; intervals", "Questions", "Clean tasks", "Needs event grounding"),
        ("Binary Forecasting (2025)", "Curated questions", "Binary", "Questions", "LLM eval focus", "Scope limited"),
        ("Event Pair Temporal (2019)", "Sentences", "Temporal ordering", "<s1,s2,e1,e2,rel>", "Timeline reasoning", "Not directly forecasting"),
        ("TimeLlaMA / ExpTime", "Multi-source", "Explainable prediction", "Docs+Q+pred+explanations", "Explanations present", "Heterogeneous inputs"),
        ("Future vs. Non-Future (2024)", "Sentences", "Detection", "Labeled sentences", "Clear supervision", "Not question-centric"),
        ("Multilingual corpora", "News/Tweets", "Various", "Mixed", "Broader coverage", "Normalization complexity"),
    ]
    for r in rows:
        c = table.add_row().cells
        for i, val in enumerate(r):
            c[i].text = str(val)
    doc.add_paragraph(
        "Preprocessing typically includes sentence splitting, tokenization, POS/shallow parsing (e.g., OpenNLP), TimeML annotation (TARSQI), supersense/NER, and deduplication for Web content. "
        "A key challenge is obsolescence and leakage: models trained on stale data degrade, and LLM evaluation requires careful alignment of training cutoffs with event dates to prevent unfair advantage."
    )
    doc.add_paragraph()
    build_dataset_overview(doc, args.questions)
    doc.add_paragraph()
    build_frs_section(doc, args.frs)
    doc.add_paragraph()
    build_groups_section(doc, args.groups)

    doc.add_paragraph()
    doc.add_paragraph("Limitations & Future Work").runs[0].bold = True
    doc.add_paragraph(
        "Heuristic FRS extraction may miss paraphrases and nuanced futures. Source credibility is domain-level. "
        "Grouping relies on surface similarity; incorporating embeddings and supervised labels can improve grouping fidelity."
    )

    doc.save(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
