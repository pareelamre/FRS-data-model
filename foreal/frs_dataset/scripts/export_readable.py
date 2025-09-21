from __future__ import annotations

import argparse
import json
import os
from typing import Optional
from urllib.parse import urlparse


def to_readable(rec: dict) -> dict:
    url = rec.get("source_url")
    readable = {
        "id": rec.get("id") or rec.get("_id"),
        "source": {
            "url": url,
            "title": rec.get("source_title"),
            "domain": urlparse(url).netloc if url else None,
            "credibility": rec.get("source_credibility"),
            "timestamp": rec.get("statement_timestamp"),
        },
        "prediction": {
            "event": rec.get("predicted_event"),
            "attributes": rec.get("predicted_attributes"),
            "modality": rec.get("modality"),
            "conditions": rec.get("conditions"),
            "rationale": rec.get("rationale"),
            "ground_truth": {
                "answer": rec.get("ground_truth"),
                "time": rec.get("ground_truth_time"),
            },
        },
        "extraction_confidence": rec.get("extraction_confidence"),
        "method_tags": rec.get("method_tags"),
        "provenance": rec.get("provenance"),
    }
    # Carry duplicate_of if present
    if rec.get("duplicate_of"):
        readable["duplicate_of"] = rec.get("duplicate_of")
    return readable


def export_readable(inp: str, out: str) -> int:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    data = []
    with open(inp, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            data.append(to_readable(rec))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Wrote readable nested JSON -> {out} (records={len(data)})")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export nested, readable JSON from FRS JSONL")
    p.add_argument("--in", dest="inp", default="data/release/frs_clean.jsonl")
    p.add_argument("--out", dest="out", default="data/release/frs_clean_readable.json")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return export_readable(args.inp, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

