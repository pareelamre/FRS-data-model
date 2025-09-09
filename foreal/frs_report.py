#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List
from urllib.parse import urlparse


def domain(url: str | None) -> str:
    if not url:
        return ""
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def summarize_groups(groups_path: str, frs_path: str) -> Dict[str, Any]:
    with open(groups_path, "r", encoding="utf-8") as f:
        groups = json.load(f)
    with open(frs_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    out_groups: List[Dict[str, Any]] = []
    for g in groups:
        members = g.get("members", [])
        size = len(members)
        cred_cnt = Counter(m.get("credibility") for m in members)
        dom_cnt = Counter(domain(m.get("source_url")) for m in members if m.get("source_url"))
        timestamps = [m.get("timestamp") for m in members if m.get("timestamp")]
        ts_min = min(timestamps) if timestamps else None
        ts_max = max(timestamps) if timestamps else None

        out_groups.append({
            "group_id": g.get("group_id"),
            "size": size,
            "event_exemplar": g.get("event_exemplar"),
            "rationale_exemplar": g.get("rationale_exemplar"),
            "credibility_mix": dict(cred_cnt),
            "top_domains": dom_cnt.most_common(5),
            "time_span": {"start": ts_min, "end": ts_max},
        })

    # Sort by size desc
    out_groups.sort(key=lambda x: x["size"], reverse=True)
    return {"groups": out_groups}


def write_csv(groups_summary: Dict[str, Any], csv_path: str) -> None:
    fields = [
        "group_id",
        "size",
        "event_exemplar",
        "rationale_exemplar",
        "credibility_mix",
        "top_domains",
        "time_start",
        "time_end",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for g in groups_summary["groups"]:
            w.writerow({
                "group_id": g["group_id"],
                "size": g["size"],
                "event_exemplar": g.get("event_exemplar") or "",
                "rationale_exemplar": g.get("rationale_exemplar") or "",
                "credibility_mix": json.dumps(g.get("credibility_mix") or {}, ensure_ascii=False),
                "top_domains": json.dumps(g.get("top_domains") or [], ensure_ascii=False),
                "time_start": (g.get("time_span") or {}).get("start") or "",
                "time_end": (g.get("time_span") or {}).get("end") or "",
            })


def main():
    ap = argparse.ArgumentParser(description="Summarize FRS groups and export CSV + JSON report")
    ap.add_argument("--groups", type=str, default="frs_groups_model_th60.json", help="Groups JSON path")
    ap.add_argument("--frs", type=str, default="frs_dataset.json", help="FRS dataset path")
    ap.add_argument("--out-json", type=str, default="frs_groups_0_60_report.json", help="Output JSON report path")
    ap.add_argument("--out-csv", type=str, default="frs_groups_0_60.csv", help="Output CSV path")
    args = ap.parse_args()

    summary = summarize_groups(args.groups, args.frs)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_csv(summary, args.out_csv)


if __name__ == "__main__":
    main()

