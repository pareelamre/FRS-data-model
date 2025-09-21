from __future__ import annotations

import argparse
from typing import Optional

from frs.io.metaculus import iter_questions, save_raw


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pull Metaculus questions in a date range")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--out-dir", default="data/raw/metaculus")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    count = 0
    for obj in iter_questions(args.start, args.end):
        save_raw(obj, args.out_dir)
        count += 1
    print(f"Saved {count} Metaculus JSON files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

