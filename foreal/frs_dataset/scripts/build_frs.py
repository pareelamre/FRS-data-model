from __future__ import annotations

import argparse
import os
from typing import Optional

from frs.assemble.build import build


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Assemble FRS records from candidates + docs")
    p.add_argument("--in", dest="inp", default="data/interim/candidates_time.jsonl")
    p.add_argument("--docs", dest="docs", default="data/normalized/docs.jsonl")
    p.add_argument("--out", dest="out", default="data/processed/frs.jsonl")
    p.add_argument("--schema", dest="schema", default="schema/frs.schema.json")
    p.add_argument("--provenance", dest="prov", help="Path to JSON file with pipeline settings to embed into provenance")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    settings = None
    if args.prov and os.path.exists(args.prov):
        try:
            settings = json.load(open(args.prov, "r", encoding="utf-8"))
        except Exception:
            settings = None
    kept, total = build(args.inp, args.docs, args.out, args.schema, settings=settings, seed=args.seed)
    print(f"Assembled {kept}/{total} schema-valid FRS records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
