from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, Optional

from frs.nlp.future_filter import is_future_sentence, split_sentences


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter future-related sentences from raw pages")
    p.add_argument("--in", dest="inp", default="data/raw/pages")
    p.add_argument("--out", dest="out", default="data/interim/future_sentences.jsonl")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out_f = open(args.out, "w", encoding="utf-8")
    files = glob.glob(os.path.join(args.inp, "*.json"))
    total = 0
    kept = 0
    for fp in files:
        obj = json.loads(open(fp, "r", encoding="utf-8").read())
        url = obj.get("url")
        text = obj.get("text") or ""
        for sent in split_sentences(text):
            total += 1
            keep, score = is_future_sentence(sent)
            if keep:
                out_f.write(json.dumps({"source_url": url, "sentence": sent, "score": score}, ensure_ascii=False) + "\n")
                kept += 1
    out_f.close()
    print(f"Wrote {kept} future sentences from {total} sentences -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

