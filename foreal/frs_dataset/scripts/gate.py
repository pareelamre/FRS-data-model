from __future__ import annotations

import argparse
import json
import os
from typing import Optional

from frs.qa.gates import filter_file


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply hard QA gates to FRS records")
    p.add_argument("--in", dest="inp", default="data/processed/frs_dedup.jsonl")
    p.add_argument("--out", dest="out", default="data/release/frs_clean.jsonl")
    p.add_argument("--stats", dest="stats", default="reports/gate_stats.json")
    p.add_argument("--keep-training-negatives", action="store_true")
    p.add_argument("--allow_low_cred", action="store_true")
    p.add_argument("--allow-missing-time", action="store_true")
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.stats), exist_ok=True)
    counters = filter_file(
        args.inp,
        args.out,
        keep_training_negatives=args.keep_training_negatives,
        allow_low_cred=args.allow_low_cred,
        allow_missing_time=args.allow_missing_time,
    )
    with open(args.stats, "w", encoding="utf-8") as f:
        json.dump(counters, f, ensure_ascii=False, indent=2)
    print(f"Gated -> {args.out}; stats -> {args.stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
