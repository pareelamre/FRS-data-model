from __future__ import annotations

import argparse
import json
import os
from typing import Optional
from urllib.parse import urlparse


def export_readable(inp: str, out: str) -> int:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    data = []
    for line in open(inp, "r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        src_url = r.get("source_url")
        src = {
            "url": src_url,
            "title": r.get("source_title"),
            "domain": urlparse(src_url).netloc if src_url else None,
            "credibility": r.get("source_credibility"),
            "timestamp": r.get("statement_timestamp"),
        }
        pred = {
            "event": r.get("predicted_event"),
            "attributes": r.get("predicted_attributes"),
            "modality": r.get("modality"),
            "conditions": r.get("conditions"),
            "rationale": r.get("rationale"),
            "ground_truth": {
                "answer": r.get("ground_truth"),
                "time": r.get("ground_truth_time"),
            },
        }
        item = {
            "id": r.get("id"),
            "source": src,
            "prediction": pred,
            "evidence": r.get("evidence", []),
            "provenance": r.get("provenance"),
            "extraction_confidence": r.get("extraction_confidence"),
        }
        data.append(item)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Wrote readable JSON -> {out} (records={len(data)})")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    import argparse

    p = argparse.ArgumentParser(description="Export nested, readable JSON from FRS JSONL")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", default="data/processed/frs_readable.json")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return export_readable(args.inp, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

