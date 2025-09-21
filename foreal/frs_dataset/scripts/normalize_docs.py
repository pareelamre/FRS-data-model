from __future__ import annotations

import argparse
from typing import Optional

from frs.parse.doc_loader import normalize_dir


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Normalize raw article JSON into clean docs.jsonl")
    p.add_argument("--in", dest="inp", default="data/raw/articles")
    p.add_argument("--out", dest="out", default="data/normalized/docs.jsonl")
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    n = normalize_dir(args.inp, args.out)
    print(f"Wrote {n} docs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
