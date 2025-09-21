from __future__ import annotations

import argparse
from typing import Optional

from frs.extract.cascade import run_cascade


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 4-stage sentence candidate cascade")
    p.add_argument("--docs", default="data/normalized/docs.jsonl")
    p.add_argument("--out", default="data/interim/candidates.jsonl")
    p.add_argument("--tau-keywords", type=float, default=1.0)
    p.add_argument("--tau-clf", type=float, default=0.6)
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    counts = run_cascade(args.docs, args.out, tau_keywords=args.tau_keywords, tau_clf=args.tau_clf)
    total = sum(counts.values())
    print(f"Wrote {total} candidates -> {args.out}")
    for k, v in counts.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
