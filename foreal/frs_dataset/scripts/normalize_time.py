from __future__ import annotations

import argparse
import json
from typing import Dict, Optional

from frs.time.normalize import is_future_wrt_doc, normalize_time


def _load_doc_published(docs_path: str) -> Dict[str, Optional[str]]:
    # Map doc_id -> publish_date
    m: Dict[str, Optional[str]] = {}
    for line in open(docs_path, "r", encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        did = obj.get("doc_id")
        pub = obj.get("publish_date")
        if did:
            m[did] = pub
    return m


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Normalize time fields for candidate sentences")
    p.add_argument("--in", dest="inp", default="data/interim/candidates.jsonl")
    p.add_argument("--docs", dest="docs", default="data/normalized/docs.jsonl")
    p.add_argument("--out", dest="out", default="data/interim/candidates_time.jsonl")
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    doc_map = _load_doc_published(args.docs)
    written = 0
    with open(args.out, "w", encoding="utf-8") as outf:
        for line in open(args.inp, "r", encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            doc_id = rec.get("doc_id")
            sentence = rec.get("sentence") or ""
            doc_pub = doc_map.get(doc_id)
            when, horizon = normalize_time(sentence, doc_pub)
            rec["when"] = when
            rec["horizon"] = horizon
            rec["is_future_wrt_doc"] = is_future_wrt_doc(when, horizon, doc_pub)
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    print(f"Wrote {written} records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
