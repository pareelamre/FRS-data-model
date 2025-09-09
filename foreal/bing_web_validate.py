#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from typing import Any, Dict, List, Tuple

import requests
from urllib.parse import urljoin


BING_ENDPOINT = os.getenv("BING_SEARCH_ENDPOINT", "https://api.bing.microsoft.com/v7.0/search")
GSB_KEY = os.getenv("GOOGLE_SAFEBROWSING_KEY")


def load_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_csv(rows: List[Dict[str, Any]], path: str):
    fields = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def cred_from_domain(url: str, cred_map: Dict[str, float]) -> float:
    try:
        from urllib.parse import urlparse
        dom = urlparse(url).netloc.lower()
        return cred_map.get(dom, cred_map.get("unknown", 0.6))
    except Exception:
        return cred_map.get("unknown", 0.6)


def bing_search(api_key: str, query: str, count: int = 10) -> List[Dict[str, Any]]:
    headers = {"Ocp-Apim-Subscription-Key": api_key}
    params = {"q": query, "count": count, "mkt": "en-US"}
    r = requests.get(BING_ENDPOINT, headers=headers, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    return data.get("webPages", {}).get("value", [])


def decide_outcome(question: str, results: List[Dict[str, Any]], cred_map: Dict[str, float]) -> Tuple[str, float, List[str]]:
    # Heuristic: look for patterns indicating occurrence or non-occurrence; weigh by domain credibility.
    # This is conservative and will often return unknown.
    yes_score = 0.0
    no_score = 0.0
    urls: List[str] = []
    q_keywords = re.findall(r"[A-Za-z0-9]+", question.lower())
    for item in results:
        title = (item.get("name") or "").lower()
        snippet = (item.get("snippet") or "").lower()
        url = item.get("url") or ""
        urls.append(url)
        cred = cred_from_domain(url, cred_map)
        text = f"{title}. {snippet}"
        # crude signals
        if any(x in text for x in ["confirmed", "officially announced", "took place", "occurred", "approved", "passed"]):
            yes_score += cred
        if any(x in text for x in ["cancelled", "called off", "did not happen", "rejected", "failed to", "denied"]):
            no_score += cred
    if yes_score > no_score and yes_score >= 1.5:
        return ("yes", min(1.0, yes_score / 5.0), urls[:3])
    if no_score > yes_score and no_score >= 1.5:
        return ("no", min(1.0, no_score / 5.0), urls[:3])
    return ("unknown", 0.0, urls[:3])


def basic_url_check(url: str) -> Dict[str, Any]:
    try:
        r = requests.get(url, timeout=15, allow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        ok = (200 <= r.status_code < 400)
        ctype = r.headers.get("content-type", "")
        size = len(r.content)
        try:
            robots = requests.get(urljoin(url, "/robots.txt"), timeout=10).text
            disallow = re.findall(r"Disallow:\s*(.*)", robots)
        except Exception:
            disallow = []
        return {"ok": ok, "status": r.status_code, "content_type": ctype, "bytes": size, "robots_disallow": disallow}
    except Exception:
        return {"ok": False, "status": None, "content_type": "", "bytes": 0, "robots_disallow": []}


def safebrowsing_check(url: str) -> Dict[str, Any]:
    if not GSB_KEY:
        return {"safe": "unknown", "threats": []}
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
            f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={GSB_KEY}",
            json=body,
            timeout=15,
        )
        data = r.json() if r.status_code == 200 else {}
        matches = data.get("matches", [])
        if not matches:
            return {"safe": "yes", "threats": []}
        threats = list({m.get("threatType") for m in matches if m.get("threatType")})
        return {"safe": "no", "threats": threats}
    except Exception:
        return {"safe": "unknown", "threats": []}


def main():
    ap = argparse.ArgumentParser(description="Validate results via Bing Web Search (requires BING_SEARCH_KEY). Optionally vets URLs (reachability + Safe Browsing)")
    ap.add_argument("--results-csv", type=str, default="forecasting_results_preSep.csv")
    ap.add_argument("--out-csv", type=str, default="forecasting_results_preSep_web_validated.csv")
    ap.add_argument("--cred-map", type=str, default="domains_credibility.json")
    ap.add_argument("--max-items", type=int, default=10)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--vet-top-k", type=int, default=3, help="Vet top-K URLs per question (reachability + Safe Browsing)")
    args = ap.parse_args()

    api_key = os.getenv("BING_SEARCH_KEY")
    if not api_key:
        raise SystemExit("Set BING_SEARCH_KEY environment variable.")
    cred_map = json.load(open(args.cred_map, "r", encoding="utf-8")) if os.path.exists(args.cred_map) else {"unknown": 0.6}
    rows = load_csv(args.results_csv)

    out: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        if args.limit is not None and i >= args.limit:
            break
        q = r.get("question") or ""
        if not q:
            continue
        try:
            hits = bing_search(api_key, q, count=args.max_items)
            web_outcome, web_conf, urls = decide_outcome(q, hits, cred_map)
        except Exception:
            web_outcome, web_conf, urls = ("unknown", 0.0, [])

        # Vet top-K urls
        vet_infos: List[Dict[str, Any]] = []
        for u in urls[: args.vet_top_k]:
            chk = basic_url_check(u)
            gsb = safebrowsing_check(u)
            vet_infos.append({"url": u, **chk, **gsb})
        rec = dict(r)
        rec.update({
            "web_true_outcome": web_outcome,
            "web_decision_confidence": f"{web_conf:.2f}",
            "web_sources": "; ".join(urls),
            "web_sources_ok": f"{sum(1 for v in vet_infos if v.get('ok'))}/{len(vet_infos)}" if vet_infos else "0/0",
            "web_sources_statuses": ",".join(str(v.get("status")) for v in vet_infos),
            "web_sources_safe": ",".join(str(v.get("safe")) for v in vet_infos),
        })
        out.append(rec)
    save_csv(out, args.out_csv)
    print(json.dumps({"validated": len(out), "out": args.out_csv}))


if __name__ == "__main__":
    main()
