#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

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


def build_prompt(item: Dict[str, Any], min_conf: float) -> Dict[str, Any]:
    q = (item.get("predicted_future_event") or "").strip()
    rd = (item.get("predicted_attribute", {}) or {}).get("date") or ""
    ts = item.get("timestamp") or ""
    prompt = TEMPLATE.format(question=q, resolve_date=rd, timestamp=ts)
    return {
        "source_url": item.get("source_url"),
        "question": q,
        "resolve_date": rd,
        "timestamp": ts,
        "min_confidence": min_conf,
        "prompt": prompt,
    }


def main():
    ap = argparse.ArgumentParser(description="Build forecasting prompts from FRS with batching (start, limit)")
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--out-prompts", type=str, required=True)
    ap.add_argument("--out-skeleton", type=str, required=True)
    ap.add_argument("--min-confidence", type=float, default=0.6)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=1000)
    args = ap.parse_args()

    data: List[Dict[str, Any]] = json.load(open(args.input, "r", encoding="utf-8"))
    end = args.start + args.limit
    batch = data[args.start:end]

    with open(args.out_prompts, "w", encoding="utf-8") as fp, open(args.out_skeleton, "w", encoding="utf-8") as fs:
        for item in batch:
            p = build_prompt(item, args.min_confidence)
            # Skip if required fields missing
            if not p["question"] or not p["resolve_date"]:
                continue
            fp.write(json.dumps(p, ensure_ascii=False) + "\n")
            fs.write(json.dumps({
                "source_url": p["source_url"],
                "question": p["question"],
                "resolve_date": p["resolve_date"],
                "timestamp": p["timestamp"],
                "rationale": None,
                "confidence": None,
                "min_confidence": args.min_confidence,
            }, ensure_ascii=False) + "\n")

    print(json.dumps({"start": args.start, "limit": args.limit, "written": len(batch), "out": args.out_prompts}))


if __name__ == "__main__":
    main()
