from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from typing import Dict, List, Optional

from datasketch import MinHash, MinHashLSH


def _tokenize(s: str) -> List[str]:
    import re

    return re.findall(r"\w+", s.lower())


def qa_metrics(inp: str, out_csv: str, stale_days: int = 180) -> int:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows: List[Dict] = [json.loads(l) for l in open(inp, "r", encoding="utf-8") if l.strip()]

    # Modality distribution
    modalities = Counter(r.get("modality", {}).get("marker", "") for r in rows)
    with_time = sum(1 for r in rows if r.get("predicted_attributes", {}).get("time", {}).get("when"))
    avg_cred = sum(float(r.get("source_credibility", 0)) for r in rows) / max(1, len(rows))

    # Dedupe via MinHash on summaries
    lsh = MinHashLSH(threshold=0.85, num_perm=64)
    seen = 0
    dup = 0
    for idx, r in enumerate(rows):
        text = r.get("predicted_event", {}).get("summary", "")
        mh = MinHash(num_perm=64)
        for t in set(_tokenize(text)):
            mh.update(t.encode("utf-8"))
        key = f"r{idx}"
        # Query existing clusters; if any, count duplicate
        candidates = lsh.query(mh)
        if candidates:
            dup += 1
        else:
            lsh.insert(key, mh)
        seen += 1

    import datetime as dt

    now = dt.datetime.utcnow()
    stale = 0
    for r in rows:
        ts = r.get("statement_timestamp")
        try:
            ts_dt = dt.datetime.fromisoformat(ts.replace("Z", "+00:00")) if isinstance(ts, str) else now
            if (now - ts_dt).days > stale_days:
                stale += 1
        except Exception:
            pass

    # Conflicts: naive check for same summary, different when
    summary_map: Dict[str, set] = {}
    for r in rows:
        s = r.get("predicted_event", {}).get("summary", "")
        when = r.get("predicted_attributes", {}).get("time", {}).get("when")
        summary_map.setdefault(s, set()).add(when)
    conflicting = sum(1 for v in summary_map.values() if len({x for x in v if x}) > 1)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["count", len(rows)])
        for k, v in modalities.items():
            w.writerow([f"modality_{k}", v])
        w.writerow(["with_time", with_time])
        w.writerow(["avg_credibility", f"{avg_cred:.3f}"])
        w.writerow(["dup_estimate", dup])
        w.writerow(["stale_count", stale])
        w.writerow(["conflicting_events", conflicting])
    print(f"Wrote QA report -> {out_csv}")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    import argparse

    p = argparse.ArgumentParser(description="Compute QA metrics for FRS dataset")
    p.add_argument("--in", dest="inp", default="data/processed/frs.jsonl")
    p.add_argument("--out", dest="out", default="reports/qa_summary.csv")
    p.add_argument("--stale-days", type=int, default=180)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return qa_metrics(args.inp, args.out, stale_days=args.stale_days)


if __name__ == "__main__":
    raise SystemExit(main())

