#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup


DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
API_Q = "https://www.metaculus.com/api2/questions/{id}/"


def s_get(url: str, timeout: int = 20) -> requests.Response:
    r = requests.get(url, headers={"User-Agent": DESKTOP_UA}, timeout=timeout)
    r.raise_for_status()
    return r


def strip_html(html: Optional[str]) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(" ", strip=True)


def extract_rationale_conditions(text: str) -> Dict[str, Optional[str]]:
    # Heuristic extraction of rationale/conditions from free text
    import re as _re
    if not text:
        return {"rationale": None, "conditions": None}
    t = text
    rat = None
    con = None
    m = _re.search(r"\b(because|since|due to|as)\b[^.\n]{5,200}", t, flags=_re.IGNORECASE)
    if m:
        rat = m.group(0)
    m2 = _re.search(r"\b(if|depending on|contingent on|unless)\b[^.\n]{5,200}", t, flags=_re.IGNORECASE)
    if m2:
        con = m2.group(0)
    return {"rationale": rat, "conditions": con}


def enrich_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    url = rec.get("source_url") or ""
    m = re.search(r"/questions/(\d+)/", url)
    if not m:
        return rec
    qid = m.group(1)
    try:
        data = s_get(API_Q.format(id=qid)).json()
    except Exception:
        return rec
    # Only fill missing fields; do not overwrite existing
    if not rec.get("timestamp"):
        rec["timestamp"] = data.get("published_at") or data.get("published_time")
    if not rec.get("predicted_attribute") or not rec.get("predicted_attribute", {}).get("date"):
        date_attr = (
            data.get("scheduled_resolve_time")
            or data.get("actual_resolve_time")
            or data.get("resolve_time")
        )
        if date_attr:
            rec["predicted_attribute"] = {"date": date_attr}
    # Derive rationale/conditions from resolution_criteria if missing
    need_rat = not rec.get("rationale")
    need_con = not rec.get("conditions")
    if need_rat or need_con:
        rc_text = strip_html(data.get("resolution_criteria"))
        ex = extract_rationale_conditions(rc_text)
        if need_rat and ex.get("rationale"):
            rec["rationale"] = ex["rationale"]
        if need_con and ex.get("conditions"):
            rec["conditions"] = ex["conditions"]
    return rec


def main():
    ap = argparse.ArgumentParser(description="Enrich Metaculus FRS with resolution criteria via API and fill missing fields")
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    data: List[Dict[str, Any]] = json.load(open(args.input, "r", encoding="utf-8"))
    if args.limit is not None:
        data = data[: args.limit]
    out: List[Dict[str, Any]] = []
    for rec in data:
        out.append(enrich_record(rec))
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({"input": args.input, "out": args.out, "count": len(out)}))


if __name__ == "__main__":
    main()

