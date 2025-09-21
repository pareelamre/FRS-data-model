from __future__ import annotations

import argparse
import sys
from typing import Optional

import yaml

from .collect_metaculus import collect as collect_cli
from .augment_news import augment as augment_cli
from .summarize_news import summarize as summarize_cli


def run(config_path: str) -> int:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    start = cfg.get("start")
    end = cfg.get("end")
    in_from_file = cfg.get("input_from_file")
    outs = cfg.get("outputs", {})
    out_collect = outs.get("collected", "data/outputs/metaculus_2025Q1Q3.jsonl")
    out_news = outs.get("news", "data/outputs/metaculus_2025Q1Q3_news.jsonl")
    out_final = outs.get("final", "data/outputs/metaculus_2025Q1Q3_final.jsonl")

    news_cfg = cfg.get("news", {})
    min_days_before = int(news_cfg.get("min_days_before", 5))
    min_articles = int(news_cfg.get("min_articles", 3))

    if not start or not end:
        print("Config must include 'start' and 'end'", file=sys.stderr)
        return 1

    # Step 1: collect (from file if provided)
    rc = collect_cli(start, end, out_collect, from_file=in_from_file)
    if rc != 0:
        return rc

    # Step 2: augment with news (scrape)
    rc = augment_cli(out_collect, out_news, min_days_before=min_days_before, min_articles=min_articles)
    if rc != 0:
        return rc

    # Step 3: local summarization
    rc = summarize_cli(out_news, out_final)
    return rc


def parse_args(argv: Optional[list[str]] = None):
    p = argparse.ArgumentParser(description="Run end-to-end pipeline from YAML config")
    p.add_argument("--config", required=True, help="Path to YAML config")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return run(args.config)


if __name__ == "__main__":
    sys.exit(main())

