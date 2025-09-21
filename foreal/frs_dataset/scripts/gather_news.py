from __future__ import annotations

import argparse
import json
import os
from typing import Optional

from frs.io.news import gather_articles_for_question


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gather related news articles for Metaculus questions")
    p.add_argument("--in", dest="inp", default="data/raw/metaculus.jsonl")
    p.add_argument("--articles-dir", default="data/raw/articles")
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    os.makedirs(args.articles_dir, exist_ok=True)
    total_q = 0
    kept_q = 0
    for line in open(args.inp, "r", encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row.get("id")
        question = row.get("title") or row.get("question")
        resolve_time = row.get("resolve_time")
        if not (qid and question and resolve_time):
            continue
        total_q += 1
        arts = gather_articles_for_question(qid, question, resolve_time, out_dir=args.articles_dir)
        if arts:
            kept_q += 1
    print(f"Processed {total_q} questions; gathered articles for {kept_q} -> {args.articles_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
