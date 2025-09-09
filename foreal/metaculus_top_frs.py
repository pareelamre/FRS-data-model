#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from html import unescape
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone
import dateutil.parser as dtparser

import requests
from bs4 import BeautifulSoup


DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

API_Q = "https://www.metaculus.com/api2/questions/{id}/"
API_LIST = "https://www.metaculus.com/api2/questions/"
TOP50_URL = "https://www.metaculus.com/questions/?topic=top-50&for_main_feed=false"


def s_get(url: str, timeout: int = 20) -> requests.Response:
    r = requests.get(url, headers={"User-Agent": DESKTOP_UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=timeout)
    r.raise_for_status()
    return r


def parse_top50_ids(html: str) -> List[int]:
    soup = BeautifulSoup(html, "html.parser")
    ids: List[int] = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        m = re.search(r"/questions/(\d+)/", href)
        if m:
            ids.append(int(m.group(1)))
    # de-duplicate preserving order
    seen = set()
    out: List[int] = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def clean_event_from_title(title: str) -> str:
    # Remove leading UI word "Question " if present after scraping
    return re.sub(r"^\s*Question\s+", "", title).strip()


def extract_rationale_conditions(text: str) -> Dict[str, Optional[str]]:
    # Simple heuristic from resolution criteria text
    rationale = None
    conditions = None
    if not text:
        return {"rationale": None, "conditions": None}
    t = unescape(text)
    m = re.search(r"\b(because|since|due to|as)\b[^.\n]{5,200}", t, flags=re.IGNORECASE)
    if m:
        rationale = m.group(0)
    m2 = re.search(r"\b(if|depending on|contingent on|unless)\b[^.\n]{5,200}", t, flags=re.IGNORECASE)
    if m2:
        conditions = m2.group(0)
    return {"rationale": rationale, "conditions": conditions}


def build_frs_from_api(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    title = item.get("title")
    published_at = item.get("published_at") or item.get("published_time")
    # predicted_attribute date - prefer scheduled_resolve_time or actual_resolve_time
    date_attr = (
        item.get("scheduled_resolve_time")
        or item.get("actual_resolve_time")
        or item.get("resolve_time")
    )
    if not title or not published_at or not date_attr:
        return None

    rc = item.get("resolution_criteria") or ""
    rc_text = BeautifulSoup(rc, "html.parser").get_text(" ", strip=True) if rc else ""
    extras = extract_rationale_conditions(rc_text)

    frs: Dict[str, Any] = {
        "predicted_future_event": clean_event_from_title(title),
        "predicted_attribute": {"date": date_attr},
        "genre": "Forecasting hub",
        "credibility": "Medium",
        "modality": "will",
        "timestamp": published_at,
        "source_url": f"https://www.metaculus.com/questions/{item.get('id')}/{item.get('slug','')}/",
        "source_title": title,
        "source_domain": "www.metaculus.com",
        "source_type": "forecasting_hub",
    }
    # Only include optional fields if present (avoid nulls)
    if extras.get("rationale"):
        frs["rationale"] = extras["rationale"]
    if extras.get("conditions"):
        frs["conditions"] = extras["conditions"]
    return frs


def main():
    ap = argparse.ArgumentParser(description="Extract FRS from Metaculus using API enrichment; drop entries with any missing required field")
    ap.add_argument("--out", type=str, default="metaculus_frs_clean.json")
    ap.add_argument("--mode", choices=["top50", "latest"], default="top50")
    ap.add_argument("--limit", type=int, default=200, help="Max items to fetch in the chosen mode")
    ap.add_argument("--status", type=str, default=None, help="Optional status filter for latest (e.g., open,resolved)")
    ap.add_argument("--tags", type=str, default=None, help="Comma-separated tags for latest search")
    ap.add_argument("--start-date", type=str, default=None, help="Keep only entries with resolve date >= this (e.g., 2025-01-01 or 01-01-2025)")
    ap.add_argument("--end-date", type=str, default=None, help="Keep only entries with resolve date <= this (e.g., 2025-09-30)")
    args = ap.parse_args()

    out: List[Dict[str, Any]] = []
    ids: List[int] = []

    if args.mode == "top50":
        top_html = s_get(TOP50_URL).text
        ids = parse_top50_ids(top_html)[: args.limit]
    else:
        # latest mode via list API with pagination
        got = 0
        offset = 0
        page = 100
        while got < args.limit:
            params = {"limit": page, "offset": offset, "order_by": "-publish_time", "format": "json"}
            if args.status:
                params["status"] = args.status
            if args.tags:
                params["search"] = args.tags
            try:
                r = requests.get(API_LIST, params=params, headers={"User-Agent": DESKTOP_UA})
                r.raise_for_status()
                data = r.json()
                results = data.get("results", [])
                if not results:
                    break
                for q in results:
                    ids.append(int(q.get("id")))
                    got += 1
                    if got >= args.limit:
                        break
                offset += page
            except Exception:
                break

    for qid in ids:
        try:
            data = s_get(API_Q.format(id=qid)).json()
            frs = build_frs_from_api(data)
            if frs is None:
                continue
            # Ensure no nulls
            if any(v is None for v in frs.values()):
                continue
            # Optional resolve date window filter (uses predicted_attribute.date)
            if args.start_date or args.end_date:
                try:
                    res_date_str = frs.get("predicted_attribute", {}).get("date")
                    if not res_date_str:
                        continue
                    res_dt = dtparser.parse(res_date_str)
                    if res_dt.tzinfo is None:
                        res_dt = res_dt.replace(tzinfo=timezone.utc)
                    if args.start_date:
                        sd = dtparser.parse(args.start_date, dayfirst=True)
                        if sd.tzinfo is None:
                            sd = sd.replace(tzinfo=timezone.utc)
                        if res_dt < sd:
                            continue
                    if args.end_date:
                        ed = dtparser.parse(args.end_date, dayfirst=True)
                        if ed.tzinfo is None:
                            ed = ed.replace(tzinfo=timezone.utc)
                        if res_dt > ed:
                            continue
                except Exception:
                    continue
            out.append(frs)
        except Exception:
            continue

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"count": len(out), "out": args.out}))


if __name__ == "__main__":
    main()
