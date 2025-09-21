from __future__ import annotations

import argparse
import json
import os
from typing import Optional
from urllib.parse import urlparse


NEWS = {
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "nytimes.com",
    "wsj.com",
    "ft.com",
    "bloomberg.com",
    "economist.com",
    "theguardian.com",
    "washingtonpost.com",
    "axios.com",
    "npr.org",
}
SOCIAL = {"twitter.com", "x.com", "facebook.com", "reddit.com", "tiktok.com"}


def to_genre_label(domain: Optional[str]) -> str:
    d = (domain or "").lower()
    if not d:
        return "General web"
    if d.endswith(".gov") or ".gov" in d or d.endswith(".mil") or "un.org" in d or d.endswith(".eu"):
        return "Government/official report"
    if d == "metaculus.com" or d.endswith(".metaculus.com"):
        return "Forecasting platform"
    if d in NEWS:
        return "News media"
    if d in SOCIAL or d.endswith(".twitter.com"):
        return "Social media"
    return "General web"


def convert(inp: str, out: str) -> int:
    data = json.loads(open(inp, "r", encoding="utf-8").read())
    for item in data:
        src = item.get("source") or {}
        domain = src.get("domain")
        src["genre"] = to_genre_label(domain)
        item["source"] = src
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Updated genre to natural language -> {out} (records={len(data)})")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Write natural-language genre labels into readable JSON")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", required=True)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return convert(args.inp, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

