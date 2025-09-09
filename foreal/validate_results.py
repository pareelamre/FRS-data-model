#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from typing import Any, Dict, List

import requests


API_Q = "https://www.metaculus.com/api2/questions/{id}/"


def s_get(url: str, timeout: int = 20) -> requests.Response:
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    r.raise_for_status()
    return r


def extract_qid(url: str) -> str | None:
    m = re.search(r"/questions/(\d+)/", url)
    return m.group(1) if m else None


def load_results(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def normalize_outcome(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "yes" if val else "no"
    s = str(val).strip().lower()
    if s in ("yes", "true", "1"):
        return "yes"
    if s in ("no", "false", "0"):
        return "no"
    return None


def main():
    ap = argparse.ArgumentParser(description="Validate forecasting results vs Metaculus resolved questions where possible")
    ap.add_argument("--results-csv", type=str, default="forecasting_results.csv")
    ap.add_argument("--out-csv", type=str, default="forecasting_results_validated.csv")
    args = ap.parse_args()

    rows = load_results(args.results_csv)
    out_rows: List[Dict[str, Any]] = []

    for r in rows:
        url = r.get("source_url") or ""
        qid = extract_qid(url)
        resolved_flag = "unknown"
        true_outcome = None
        correct = "NA"
        if qid:
            try:
                data = s_get(API_Q.format(id=qid)).json()
                resolved = data.get("resolved")
                # resolution value may be boolean/numeric/string depending on question type
                resolution = data.get("resolution")
                resolved_flag = str(resolved)
                true_outcome = normalize_outcome(resolution)
                # If binary type is detectable via possibilities/type, prefer mapping
                poss = data.get("possibilities") or {}
                qtype = (poss.get("type") or data.get("type") or "").lower()
                if true_outcome is None and qtype in ("binary", "true_or_false", "yesno"):
                    # Some binary questions encode resolution as 0/1 or strings
                    true_outcome = normalize_outcome(resolution)
                pred = (r.get("prediction") or "").strip().lower()
                if resolved is True and true_outcome in ("yes", "no") and pred in ("yes", "no"):
                    correct = "1" if pred == true_outcome else "0"
                else:
                    correct = "NA"
            except Exception:
                pass
        out = dict(r)
        out.update({
            "resolved": resolved_flag,
            "true_outcome": true_outcome if true_outcome else "unknown",
            "correct": correct,
        })
        out_rows.append(out)

    # Write validated CSV
    fields = list(out_rows[0].keys()) if out_rows else []
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in out_rows:
            w.writerow(row)
    print(json.dumps({"validated": len(out_rows), "out": args.out_csv}))


if __name__ == "__main__":
    main()
