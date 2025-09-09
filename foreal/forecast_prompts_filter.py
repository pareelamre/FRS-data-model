#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone
import dateutil.parser as dtp

TEMPLATE = (
    "You are a forecaster. Consider the question below and produce a brief, crisp rationale "
    "for your forecast. Then provide a prediction and a confidence score in [0,1].\n\n"
    "Question: {question}\n"
    "Resolve date (UTC): {resolve_date}\n"
    "Published at (UTC): {timestamp}\n\n"
    "Instructions:\n"
    "- Provide a 2-4 sentence rationale that cites key drivers, scenarios, and constraints.\n"
    "- Then output a single JSON object with keys 'prediction', 'rationale' and 'confidence'.\n"
    "- 'prediction' must be either 'yes' or 'no'.\n"
    "- 'confidence' must be a number in [0,1].\n"
    "- Do not include any other fields or text."
)


def in_window(date_str: Optional[str], start: Optional[str], end: Optional[str]) -> bool:
    if not date_str:
        return False
    try:
        dt = dtp.parse(date_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if start:
            sd = dtp.parse(start, dayfirst=True)
            if sd.tzinfo is None:
                sd = sd.replace(tzinfo=timezone.utc)
            if dt < sd:
                return False
        if end:
            ed = dtp.parse(end, dayfirst=True)
            if ed.tzinfo is None:
                ed = ed.replace(tzinfo=timezone.utc)
            if dt > ed:
                return False
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description="Filter FRS by resolve date window and build prompts")
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--out-prompts", type=str, required=True)
    ap.add_argument("--out-skeleton", type=str, required=True)
    ap.add_argument("--start-date", type=str, default=None)
    ap.add_argument("--end-date", type=str, default=None)
    args = ap.parse_args()

    data: List[Dict[str, Any]] = json.load(open(args.input, "r", encoding="utf-8"))
    written = 0
    with open(args.out_prompts, "w", encoding="utf-8") as fp, open(args.out_skeleton, "w", encoding="utf-8") as fs:
        for item in data:
            q = (item.get("predicted_future_event") or "").strip()
            rd = (item.get("predicted_attribute", {}) or {}).get("date") or ""
            ts = item.get("timestamp") or ""
            if not q or not rd:
                continue
            if not in_window(rd, args.start_date, args.end_date):
                continue
            prompt = TEMPLATE.format(question=q, resolve_date=rd, timestamp=ts)
            rec = {
                "source_url": item.get("source_url"),
                "question": q,
                "resolve_date": rd,
                "timestamp": ts,
                "prompt": prompt,
            }
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fs.write(json.dumps({
                "source_url": rec["source_url"],
                "question": rec["question"],
                "resolve_date": rec["resolve_date"],
                "timestamp": rec["timestamp"],
                "prediction": None,
                "rationale": None,
                "confidence": None,
            }, ensure_ascii=False) + "\n")
            written += 1
    print(json.dumps({"written": written, "out": args.out_prompts}))


if __name__ == "__main__":
    main()

