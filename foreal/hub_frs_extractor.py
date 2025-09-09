#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from html import unescape
from typing import Any, Dict, List, Optional
from dateutil import parser as dtparser


FUTURE_TRIGGERS = [r"will try to", r"plans? to", r"is set to", r"is expected to", r"expected to", r"likely to", r"will", r"shall", r"may", r"might", r"could"]
TRIGGER_RE = re.compile(r"|".join(FUTURE_TRIGGERS), re.IGNORECASE)
CONDITION_RE = re.compile(r"if [^\.]+|depending on [^\.]+|depend(?:s|ing) on [^\.]+|unless [^\.]+|contingent on [^\.]+", re.IGNORECASE)
RATIONALE_RE = re.compile(r"because [^\.]+|since [^\.]+|due to [^\.]+|as [^\.]+", re.IGNORECASE)
DATE_RE = re.compile(r"by [A-Za-z]+ \d{1,2}, \d{4}|by \d{4}|after [A-Za-z]+ \d{4}|after [A-Za-z]+|before [A-Za-z]+ \d{4}|in \d{4}|on [A-Za-z]+ \d{1,2}, \d{4}", re.IGNORECASE)


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[\.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def clean_html_text(s: Optional[str]) -> str:
    if not s:
        return ""
    s2 = re.sub(r"<[^>]+>", " ", s)
    s2 = unescape(s2)
    s2 = re.sub(r"\s+", " ", s2).strip()
    return s2


def first_future_sentence(text: str) -> Optional[str]:
    for s in split_sentences(text):
        if TRIGGER_RE.search(s):
            return s
    return None


def extract_attribute(snippet: str) -> Optional[Dict[str, Any]]:
    m = DATE_RE.search(snippet)
    if not m:
        return None
    phrase = m.group(0)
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


def guess_modality(snippet: str) -> str:
    s = snippet.lower()
    for trig in ["will try to", "is expected to", "expected to", "plans to", "plan to", "likely to", "will", "shall", "may", "might", "could"]:
        if trig in s:
            return trig
    return "will"


def frs_from_item(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    text = clean_html_text(item.get("text") or item.get("summary") or "")
    if not text:
        return None
    sent = first_future_sentence(text)
    if not sent:
        return None
    return {
        "predicted_future_event": clean_html_text(sent),
        "predicted_attribute": extract_attribute(sent),
        "genre": "Forecasting hub",
        "credibility": "Medium",  # site-level; can refine per domain later
        "conditions": extract_conditions(text),
        "rationale": extract_rationale(text),
        "modality": guess_modality(sent),
        "timestamp": item.get("publish_date") or item.get("publishedAt"),
        "source_url": item.get("url"),
        "source_title": item.get("title"),
        "source_domain": item.get("source_domain"),
        "source_type": item.get("source_type"),
    }


def main():
    ap = argparse.ArgumentParser(description="Extract FRS from hub items JSON (Sigma Scan / Future Timeline)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = json.load(open(args.input, "r", encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    for it in data:
        frs = frs_from_item(it)
        if frs:
            out.append(frs)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({"input": args.input, "items": len(data), "frs": len(out)}))


if __name__ == "__main__":
    main()

