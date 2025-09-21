from __future__ import annotations

import argparse
import json
import os
from typing import Optional


NEWS_HIGH = {"reuters.com", "apnews.com", "bbc.com", "nytimes.com"}
SOCIAL_LOW = {"twitter.com", "x.com"}


def to_text_label(domain: Optional[str]) -> str:
    d = (domain or "").lower()
    if not d:
        return "medium"
    if any(d.endswith(".gov") or d == "gov" or ".gov" in d for _ in [0]):
        return "very high"
    if d in NEWS_HIGH:
        return "high"
    if d == "metaculus.com" or d.endswith(".metaculus.com"):
        return "medium"
    if d in SOCIAL_LOW or d.endswith(".twitter.com"):
        return "low"
    return "medium"


def convert(inp: str, out: str) -> int:
    data = json.loads(open(inp, "r", encoding="utf-8").read())
    for item in data:
        src = item.get("source") or {}
        domain = src.get("domain")
        src["credibility"] = to_text_label(domain)
        item["source"] = src
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Updated credibility to text labels -> {out} (records={len(data)})")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replace numeric credibility with text labels using heuristics")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", required=True)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return convert(args.inp, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

