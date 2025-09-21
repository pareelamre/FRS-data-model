from __future__ import annotations

import argparse
from typing import Optional

from frs.qa.cluster import dedup_and_conflicts


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dedup FRS and report conflicts via MinHash LSH")
    p.add_argument("--in", dest="inp", default="data/processed/frs.jsonl")
    p.add_argument("--out", dest="out", default="data/processed/frs_dedup.jsonl")
    p.add_argument("--report", dest="report", default="reports/conflicts.csv")
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    kept, dup = dedup_and_conflicts(args.inp, args.out, args.report, threshold=args.threshold)
    print(f"Wrote deduped -> {args.out} (kept={kept}, marked_duplicates~{dup}) and report -> {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
