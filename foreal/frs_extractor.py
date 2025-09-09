#!/usr/bin/env python3
"""
FRS Extractor
--------------
Reads the scraped dataset (e.g., questions_for_predicting.json) and extracts
structured Future-Referencing Statements in the following schema:

- predicted_future_event: str
- predicted_attribute: dict (e.g., {"date": "After October 2024"})
- genre: str (e.g., "News article")
- credibility: str (High/Medium/Low based on domain heuristics)
- conditions: str | None
- rationale: str | None
- modality: str (e.g., "will", "will try to", "likely", "may")
- timestamp: ISO8601 string (article published_date or fallback)

Plus provenance fields:
- question_id, question
- source_url, source_title

Heuristic, dependency-light approach using regex and date parsing.
"""
from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from dateutil import parser as dtparser
from html import unescape

FUTURE_TRIGGERS = [
    r"will try to",
    r"plans? to",
    r"is set to",
    r"is expected to",
    r"expected to",
    r"likely to",
    r"will",
    r"shall",
    r"may",
    r"might",
    r"could",
]

TRIGGER_RE = re.compile(r"|".join(FUTURE_TRIGGERS), re.IGNORECASE)

CONDITION_PATTERNS = [
    r"if [^\.]+",
    r"depending on [^\.]+",
    r"depend(?:s|ing) on [^\.]+",
    r"unless [^\.]+",
    r"contingent on [^\.]+",
]
CONDITION_RE = re.compile(r"|".join(CONDITION_PATTERNS), re.IGNORECASE)

RATIONALE_PATTERNS = [
    r"because [^\.]+",
    r"since [^\.]+",
    r"due to [^\.]+",
    r"as [^\.]+",
]
RATIONALE_RE = re.compile(r"|".join(RATIONALE_PATTERNS), re.IGNORECASE)

DATE_HINTS = [
    r"by [A-Za-z]+ \d{1,2}, \d{4}",
    r"by \d{4}",
    r"after [A-Za-z]+ \d{4}",
    r"after [A-Za-z]+",
    r"before [A-Za-z]+ \d{4}",
    r"in \d{4}",
    r"on [A-Za-z]+ \d{1,2}, \d{4}",
]
DATE_RE = re.compile(r"|".join(DATE_HINTS), re.IGNORECASE)

HIGH_CRED_SITES = {
    "reuters.com",
    "apnews.com",
    "wsj.com",
    "bloomberg.com",
    "ft.com",
    "nytimes.com",
    "washingtonpost.com",
    "bbc.co.uk",
    "bbc.com",
    "theguardian.com",
    "economist.com",
    "cnbc.com",
    "japantimes.co.jp",
}


def split_sentences(text: str) -> List[str]:
    # Simple sentence splitter; avoids bringing in heavy NLP.
    parts = re.split(r"(?<=[\.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


TAG_RE = re.compile(r"<[^>]+>")


def clean_html_text(s: Optional[str]) -> str:
    if not s:
        return ""
    # Remove HTML tags and decode entities
    s2 = TAG_RE.sub(" ", s)
    s2 = unescape(s2)
    # Collapse whitespace
    s2 = re.sub(r"\s+", " ", s2).strip()
    # Heuristic: Google News RSS summaries often append source after double spaces
    s2 = re.sub(r"\s{2,}[^\s][\w .,&'\-()]+$", "", s2).strip()
    return s2


def guess_modality(snippet: str) -> str:
    s = snippet.lower()
    for trig in [
        "will try to",
        "is expected to",
        "expected to",
        "plans to",
        "plan to",
        "likely to",
        "will",
        "shall",
        "may",
        "might",
        "could",
    ]:
        if trig in s:
            return trig
    return "will"


def extract_attribute(snippet: str) -> Optional[Dict[str, Any]]:
    m = DATE_RE.search(snippet)
    if not m:
        return None
    phrase = m.group(0)
    # Best-effort: parse any date-like content
    try:
        dt = dtparser.parse(phrase, fuzzy=True)
        return {"date": phrase, "parsed": dt.isoformat()}
    except Exception:
        return {"date": phrase}


def extract_conditions(text: str) -> Optional[str]:
    m = CONDITION_RE.search(text)
    return m.group(0) if m else None


def extract_rationale(text: str) -> Optional[str]:
    m = RATIONALE_RE.search(text)
    return m.group(0) if m else None


def credibility_from_url(url: Optional[str]) -> str:
    if not url:
        return "Unknown"
    try:
        host = urlparse(url).netloc.lower()
        # Strip subdomain
        parts = host.split('.')
        base = ".".join(parts[-2:]) if len(parts) >= 2 else host
        if base in HIGH_CRED_SITES:
            return "High"
        return "Medium"
    except Exception:
        return "Unknown"


def first_future_sentence(text: str) -> Optional[str]:
    for s in split_sentences(text):
        if TRIGGER_RE.search(s):
            return s
    return None


def build_frs_for_article(article: Dict[str, Any], question: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    raw_text = (article.get("text") or article.get("summary") or "")
    text = clean_html_text(raw_text)
    if not text:
        return None

    sent = first_future_sentence(text)
    if not sent:
        return None

    modality = guess_modality(sent)
    predicted_attr = extract_attribute(sent)
    conditions = extract_conditions(text)
    rationale = extract_rationale(text)

    frs = {
        "predicted_future_event": clean_html_text(sent),
        "predicted_attribute": predicted_attr,
        "genre": "News article",
        "credibility": credibility_from_url(article.get("url")),
        "conditions": conditions,
        "rationale": rationale,
        "modality": modality,
        "timestamp": article.get("publish_date") or question.get("publish_time") or question.get("created_time"),
        # provenance
        "question_id": question.get("id"),
        "question": question.get("question"),
        "source_url": article.get("url"),
        "source_title": article.get("title"),
    }
    return frs


def process_dataset(path: str, per_article: int = 1, min_articles: int = 0) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: List[Dict[str, Any]] = []
    for q in data:
        articles = q.get("news_articles", [])
        if min_articles and len(articles) < min_articles:
            continue
        taken = 0
        for art in articles:
            frs = build_frs_for_article(art, q)
            if frs:
                out.append(frs)
                taken += 1
                if taken >= per_article:
                    break
    return out


def main():
    p = argparse.ArgumentParser(description="Extract FRS entries from scraped dataset")
    p.add_argument("--input", type=str, default="questions_for_predicting.json", help="Input JSON (from new_scraper.py)")
    p.add_argument("--out", type=str, default="frs_dataset.json", help="Output JSON path")
    p.add_argument("--per-article", type=int, default=1, help="Max FRS entries to extract per article")
    p.add_argument("--min-articles", type=int, default=0, help="Only consider questions with at least this many articles")
    args = p.parse_args()

    frs_list = process_dataset(args.input, per_article=args.per_article, min_articles=args.min_articles)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(frs_list, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
