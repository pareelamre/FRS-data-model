#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
from urllib.parse import urljoin


def read_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(rows: List[Dict[str, Any]], path: str):
    fields = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def extract_canonical(html: str) -> Optional[str]:
    # Simple regex-based extraction for <link rel="canonical" href="..."> (case-insensitive)
    try:
        # Find link tags with rel=canonical and capture href
        for m in re.finditer(r"<link[^>]*?rel=[\"']?canonical[\"']?[^>]*?>", html, flags=re.IGNORECASE):
            tag = m.group(0)
            href_m = re.search(r"href=[\"']([^\"'>]+)[\"']", tag, flags=re.IGNORECASE)
            if href_m:
                return href_m.group(1).strip()
    except Exception:
        pass
    return None


def basic_url_check(url: str, timeout: int = 15, user_agent: str = "Mozilla/5.0") -> Dict[str, Any]:
    headers = {"User-Agent": user_agent}
    try:
        r = requests.get(url, timeout=timeout, allow_redirects=True, headers=headers)
        ok = (200 <= r.status_code < 400)
        ctype = r.headers.get("content-type", "")
        size = len(r.content or b"")
        final_url = r.url
        html = r.text if ("html" in ctype.lower() and isinstance(r.text, str)) else ""
        canonical = extract_canonical(html) or ""
        try:
            robots = requests.get(urljoin(final_url, "/robots.txt"), timeout=10, headers=headers)
            disallow = re.findall(r"(?im)^Disallow:\s*(.*)$", robots.text or "") if robots.ok else []
        except Exception:
            disallow = []
        return {
            "ok": ok,
            "status": r.status_code,
            "content_type": ctype,
            "bytes": size,
            "final_url": final_url,
            "canonical_url": canonical,
            "robots_disallow": "; ".join([d.strip() for d in disallow if d.strip()])
        }
    except Exception:
        return {
            "ok": False,
            "status": None,
            "content_type": "",
            "bytes": 0,
            "final_url": "",
            "canonical_url": "",
            "robots_disallow": "",
        }


def safebrowsing_check(url: str, api_key: Optional[str]) -> Dict[str, Any]:
    if not api_key:
        return {"safe": "unknown", "threats": ""}
    body = {
        "client": {"clientId": "foreal-app", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE"],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    try:
        r = requests.post(
            f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={api_key}",
            json=body,
            timeout=15,
        )
        data = r.json() if r.status_code == 200 else {}
        matches = data.get("matches", [])
        if not matches:
            return {"safe": "yes", "threats": ""}
        threats = sorted(set(m.get("threatType", "") for m in matches if m.get("threatType")))
        return {"safe": "no", "threats": "; ".join(threats)}
    except Exception:
        return {"safe": "unknown", "threats": ""}


def process_csv(input_csv: str, out_csv: str, limit: Optional[int], timeout: int, user_agent: str, gsb_key: Optional[str]) -> Dict[str, Any]:
    rows = read_csv(input_csv)
    out: List[Dict[str, Any]] = []
    n = 0
    for i, r in enumerate(rows):
        if limit is not None and i >= limit:
            break
        url = (r.get("source_url") or r.get("url") or "").strip()
        if not url:
            out.append(r)
            continue
        chk = basic_url_check(url, timeout=timeout, user_agent=user_agent)
        gsb = safebrowsing_check(chk.get("final_url") or url, gsb_key)
        rec = dict(r)
        rec.update({
            "web_src_ok": "1" if chk.get("ok") else "0",
            "web_src_status": str(chk.get("status")),
            "web_src_content_type": chk.get("content_type", ""),
            "web_src_bytes": str(chk.get("bytes", "")),
            "web_src_final_url": chk.get("final_url", ""),
            "web_src_canonical": chk.get("canonical_url", ""),
            "web_src_robots_disallow": chk.get("robots_disallow", ""),
            "web_src_safe_browsing": gsb.get("safe", "unknown"),
            "web_src_threats": gsb.get("threats", ""),
        })
        out.append(rec)
        n += 1
    if out:
        write_csv(out, out_csv)
    return {"processed": n, "out": out_csv}


def main():
    ap = argparse.ArgumentParser(description="Validate source URLs: reachability + canonical + Safe Browsing")
    ap.add_argument("--results-csv", type=str, default="forecasting_results_preSep.csv")
    ap.add_argument("--out-csv", type=str, default="forecasting_results_preSep_full_web_validated.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=15)
    ap.add_argument("--user-agent", type=str, default="Mozilla/5.0")
    ap.add_argument("--gsb-key", type=str, default=os.getenv("GOOGLE_SAFEBROWSING_KEY", ""))
    args = ap.parse_args()

    res = process_csv(
        input_csv=args.results_csv,
        out_csv=args.out_csv,
        limit=args.limit,
        timeout=args.timeout,
        user_agent=args.user_agent,
        gsb_key=args.gsb_key or None,
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()

