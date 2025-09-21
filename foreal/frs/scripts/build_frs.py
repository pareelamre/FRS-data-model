from __future__ import annotations

import argparse
from typing import Optional

from frs.pipeline.assemble import assemble_stream


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build FRS JSONL from extracted future sentences")
    p.add_argument("--in", dest="inp", default="data/interim/future_sentences.jsonl", help="Input JSONL path")
    p.add_argument("--out", dest="out", default="data/processed/frs.jsonl", help="Output FRS JSONL path")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return assemble_stream(args.inp, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

