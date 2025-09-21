from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional

from frs.filters.validity import already_passed_future, leakage_risk, still_future_now


def _load_doc_publish_map(docs_path: str) -> Dict[str, Optional[str]]:
    m: Dict[str, Optional[str]] = {}
    if not os.path.exists(docs_path):
        return m
    for line in open(docs_path, "r", encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        did = obj.get("doc_id")
        pub = obj.get("publish_date")
        if did:
            m[did] = pub
    return m


def _load_resolve_map(path: Optional[str]) -> Dict[str, Optional[str]]:
    """Load mapping from source_url -> resolve_time (ISO).

    Accepts a JSONL file with keys {source_url, resolve_time} (additional fields ignored).
    """
    m: Dict[str, Optional[str]] = {}
    if not path or not os.path.exists(path):
        return m
    for line in open(path, "r", encoding="utf-8"):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        url = obj.get("source_url") or obj.get("url")
        rt = obj.get("resolve_time")
        if url and rt:
            m[url] = rt
    return m


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Post-filter candidate sentences for validity and leakage risk")
    p.add_argument("--in", dest="inp", default="data/interim/candidates_time.jsonl")
    p.add_argument("--docs", dest="docs", default="data/normalized/docs.jsonl")
    p.add_argument("--resolve-map", dest="resolve_map")
    p.add_argument("--out", dest="out", default="data/interim/candidates_filtered.jsonl")
    p.add_argument("--keep-training-negatives", action="store_true")
    p.add_argument("--provenance", help="Path to JSON settings (unused here; for consistency)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    doc_pub_map = _load_doc_publish_map(args.docs)
    resolve_map = _load_resolve_map(args.resolve_map)
    counters = {
        "total": 0,
        "kept": 0,
        "no_time": 0,
        "not_future_vs_doc": 0,
        "not_future_now": 0,
        "leakage": 0,
    }
    with open(args.out, "w", encoding="utf-8") as outf:
        for line in open(args.inp, "r", encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            counters["total"] += 1
            when = rec.get("when")
            horizon = rec.get("horizon")
            url = rec.get("source_url")
            doc_id = rec.get("doc_id")
            doc_pub = doc_pub_map.get(doc_id)

            # no normalized time at all
            if not when and not horizon:
                counters["no_time"] += 1
                if args.keep_training_negatives:
                    rec["label"] = "negative"
                    outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counters["kept"] += 1
                continue

            # not future relative to document
            af = already_passed_future(when, doc_pub)
            if af is True:
                counters["not_future_vs_doc"] += 1
                if args.keep_training_negatives:
                    rec["label"] = "negative"
                    outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counters["kept"] += 1
                continue

            # not future relative to now
            sf = still_future_now(when)
            if sf is False:
                counters["not_future_now"] += 1
                if args.keep_training_negatives:
                    rec["label"] = "negative"
                    outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counters["kept"] += 1
                continue

            # leakage risk if resolve map available
            if url and url in resolve_map:
                if leakage_risk(doc_pub, resolve_map[url]) is True:
                    counters["leakage"] += 1
                    if args.keep_training_negatives:
                        rec["label"] = "negative"
                        outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        counters["kept"] += 1
                    continue

            # Passed filters
            rec["label"] = rec.get("label") or "positive"
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counters["kept"] += 1
    print(
        "Postfilter counters: "
        f"total={counters['total']}, kept={counters['kept']}, no_time={counters['no_time']}, "
        f"not_future_vs_doc={counters['not_future_vs_doc']}, not_future_now={counters['not_future_now']}, "
        f"leakage={counters['leakage']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
