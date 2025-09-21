from __future__ import annotations

import argparse
from typing import Optional

from frs.io.metaculus import iter_resolved_questions, save_jsonl


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pull resolved binary Metaculus questions in a window")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--out", default="data/raw/metaculus.jsonl")
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    rows = list(iter_resolved_questions(args.start, args.end))
    save_jsonl(rows, args.out)
    print(f"Wrote {len(rows)} records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
