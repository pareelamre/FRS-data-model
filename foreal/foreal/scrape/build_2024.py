#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from collections import Counter
def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def awareness_probe():
    print("== AWARENESS PROBE: first page, no filters ==")
    d = fetch_page(0, 100)
    items = d.get("results") or d.get("data") or []
    print("Items fetched:", len(items))
    if not items:
        print("🚨 API returned zero items.")
        print("Raw top-level keys:", list(d.keys()))
        return

    # Save a raw page and a single raw item so you can share back
    save_json("data/debug/debug_page_0.json", d)
    save_json("data/debug/debug_item_0.json", items[0])

    # Field distributions we need to tune filters
    statuses = Counter()
    has_resolve_time = 0
    final_res_vals = Counter()
    poss_type = Counter()
    poss_scale_kind = Counter()
    choices_len = Counter()
    num_opts = Counter()

    for q in items:
        statuses[(q.get("status") or "None").lower()] += 1
        if q.get("resolve_time") is not None:
            has_resolve_time += 1

        res = q.get("resolution") or q.get("resolved_value") or q.get("resolution_text")
        if isinstance(res, (int,float)): final_res_vals[f"num:{int(res)}"] += 1
        elif isinstance(res, bool):      final_res_vals[f"bool:{res}"] += 1
        elif isinstance(res, str):       final_res_vals[f"str:{res.strip().lower()}"] += 1
        else:                            final_res_vals["None"] += 1

        poss = q.get("possibilities")
        if isinstance(poss, dict):
            poss_type[(poss.get("type") or "None").lower()] += 1
            scale = poss.get("scale") or {}
            poss_scale_kind[(scale.get("kind") or "None").lower()] += 1
            ch = poss.get("choices")
            if isinstance(ch, list):
                choices_len[len(ch)] += 1
            no = poss.get("num_options") or poss.get("num_outcomes")
            if no is not None:
                num_opts[no] += 1

    print("status counts:", statuses)
    print("resolve_time present:", has_resolve_time, "of", len(items))
    print("resolution value shapes:", final_res_vals)
    print("possibilities.type:", poss_type)
    print("possibilities.scale.kind:", poss_scale_kind)
    print("choices_len:", choices_len, "  num_options/outcomes:", num_opts)

    # Show key names we can anchor on
    print("Sample keys:", list(items[0].keys()))
    print("Sample possibilities:", items[0].get("possibilities"))
import os
import json
import time
import re
from datetime import datetime, timezone, timedelta
import requests
from newspaper import Article
from typing import List, Dict, Any

WINDOW_START = datetime(2024,1,1,tzinfo=timezone.utc)
WINDOW_END   = datetime(2025,1,1,tzinfo=timezone.utc)
AMBIG_STRINGS = {"ambiguous","annulled","ambig","n/a","na","null"}

API_BASE = "https://www.metaculus.com/api2/questions/"
HEADERS = {"User-Agent": "foreal-metaculus-2024/1.0"}

CACHE_DIR = ".cache/news/"

os.makedirs(CACHE_DIR, exist_ok=True)

def _iso(s):
    if not s: return None
    try:
        return datetime.fromisoformat(str(s).replace("Z","+00:00")).astimezone(timezone.utc)
    except Exception:
        return None

def _final_label(q):
    res = q.get("resolution") or q.get("resolved_value") or q.get("resolution_text")
    if isinstance(res, (int,float)): return "yes" if int(res)==1 else ("no" if int(res)==0 else None)
    if isinstance(res, bool):        return "yes" if res else "no"
    if isinstance(res, str):
        s = res.strip().lower()
        if s in {"yes","no"}: return s
        if s in AMBIG_STRINGS: return None
    return None

def is_final_resolved_binary_2024(q):
    rt = _iso(q.get("resolve_time"))
    if not rt or not (WINDOW_START <= rt < WINDOW_END): return False
    lbl = _final_label(q)
    return lbl in {"yes","no"}

def extract_resolution_criteria(q):
    rc = q.get("resolution_criteria")
    if rc: return rc
    qu = q.get("question") or {}
    rc = qu.get("resolution_criteria") or qu.get("fine_print")
    if rc: return rc
    desc = q.get("description") or q.get("body") or ""
    if desc:
        m = re.search(r"(?:^|\n)#+\s*Resolution\s+Criteria\s*(.+?)(?=\n#+\s*[A-Z]|$)", desc, flags=re.IGNORECASE|re.DOTALL)
        if m: return m.group(1).strip()
    return ""

def md_to_text(md:str)->str:
    if not md: return ""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)
    s = re.sub(r"`{1,3}.*?`{1,3}", "", s, flags=re.S)
    s = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", s)
    s = re.sub(r"^>+.*$", "", s, flags=re.M)
    s = re.sub(r"#{1,6}\s*", "", s)
    s = re.sub(r"\*\*|\*", "", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()

def build_gnews_query(q):
    # Simple: take title/question, remove dates, keep 6-10 salient words
    txt = q.get("title") or q.get("question") or ""
    txt = re.sub(r"\b(20\d{2}|january|february|march|april|may|june|july|august|september|october|november|december|\d{1,2})\b", "", txt, flags=re.I)
    words = [w for w in re.findall(r"\w+", txt.lower()) if len(w)>2 and w not in {"will","the","and","for","are","has","was","who","how","why","can","but","all","any","not","out","his","her","its","our","their","with","from","that","this","which","have","had","you","your","about","after","before","into","over","more","than","when","where","what","does","did","get","got","let","let's","make","made","just","now","new","old","one","two","three","four","five","six","seven","eight","nine","ten"}]
    return " ".join(words[:10])

def fetch_page(offset: int, limit: int) -> dict:
    params = {"limit": limit, "offset": offset}
    resp = requests.get(API_BASE, params=params, headers=HEADERS, timeout=30)
    if resp.status_code >= 400:
        try:
            print("Server said:", resp.text[:500])
        except Exception:
            pass
    resp.raise_for_status()
    return resp.json()

def fetch_news_articles(query, until, max_articles=5, min_articles=3, leakage_days=5, domains_allow=None, domains_block=None):
    # Use Google News RSS (or similar) for demo; in production, use a paid API
    import feedparser
    from urllib.parse import quote
    articles = []
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    seen_urls = set()
    for entry in feed.entries:
        link = entry.get("link")
        if not link or link in seen_urls:
            continue
        seen_urls.add(link)
        # Domain allow/block
        if domains_allow and not any(d in link for d in domains_allow):
            continue
        if domains_block and any(d in link for d in domains_block):
            continue
        # Parse article
        cache_path = os.path.join(CACHE_DIR, re.sub(r'[^a-zA-Z0-9]', '_', link)[:80] + ".json")
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                art = json.load(f)
        else:
            try:
                art = parse_article(link)
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(art, f, ensure_ascii=False)
            except Exception as e:
                continue
        # Leakage check
        pubdate = art.get("publish_date")
        if not pubdate:
            continue
        try:
            pub_dt = datetime.fromisoformat(pubdate)
        except Exception:
            continue
        if pub_dt > until - timedelta(days=leakage_days):
            continue
        articles.append(art)
        if len(articles) >= max_articles:
            break
    return articles if len(articles) >= min_articles else []

def parse_article(url):
    art = Article(url)
    art.download()
    art.parse()
    art.nlp()
    return {
        "url": url,
        "title": art.title,
        "text": art.text,
        "authors": art.authors,
        "publish_date": art.publish_date.isoformat() if art.publish_date else None,
        "summary": art.summary,
        "keywords": art.keywords,
        "summary_llm": None
    }

def main(out_path, max_articles=5, min_articles=3, leakage_days=5, domains_allow=None, domains_block=None):
    results = []
    enrich_missing = []
    offset = 0
    seen_ids = set()
    kept = 0
    filtered = 0
    while True:
        data = fetch_page(offset, 100)
        items = data.get("results") or data.get("data") or []
        print(f"[offset={offset}] fetched={len(items)}", end="")
        if not items:
            print(" → empty page; break")
            break
        rejects = 0
        for q in items:
            keep_r = is_final_resolved_binary_2024(q)
            keep_b = True  # binary check is in is_final_resolved_binary_2024
            if not (keep_r and keep_b) and rejects < 5:
                print("Reject example →",
                      "status:", q.get("status"),
                      "resolve_time:", q.get("resolve_time"),
                      "resolution:", q.get("resolution"),
                      "resolved_value:", q.get("resolved_value"),
                      "possibilities.type:", (q.get("possibilities") or {}).get("type"))
                rejects += 1
            if not is_final_resolved_binary_2024(q):
                filtered += 1
                continue
            rec = {
                "id": q.get("id"),
                "question": q.get("title") or q.get("name") or q.get("question"),
                "answer": _final_label(q),
                "description": q.get("description") or q.get("body") or "",
                "description_text": md_to_text(q.get("description") or q.get("body") or ""),
                "resolution_criteria": extract_resolution_criteria(q),
                "resolution_criteria_text": md_to_text(extract_resolution_criteria(q)),
                "categories": q.get("categories") or [],
                "gnews_query": build_gnews_query(q),
                "news_articles": [],
                "created_time": q.get("created_time"),
                "publish_time": q.get("publish_time"),
                "open_time": q.get("open_time"),
                "close_time": q.get("close_time"),
                "resolve_time": q.get("resolve_time"),
            }
            if rec["id"] in seen_ids:
                continue
            # Enrich with news
            until = _iso(q.get("resolve_time"))
            news = fetch_news_articles(rec["gnews_query"], until, max_articles=max_articles, min_articles=min_articles, leakage_days=leakage_days, domains_allow=domains_allow, domains_block=domains_block)
            if not news:
                results = []
                enrich_missing = []
                offset = 0
                seen_ids = set()
                kept = 0
                filtered = 0
                while True:
                    data = fetch_page(offset, 100)
                    items = data.get("results") or data.get("data") or []
                    print(f"[offset={offset}] fetched={len(items)}", end="")
                    if not items:
                        print(" → empty page; break")
                        break
                    rejects = 0
                    for q in items:
                        keep_r = is_final_resolved_binary_2024(q)
                        keep_b = True  # binary check is in is_final_resolved_binary_2024
                        if not (keep_r and keep_b) and rejects < 5:
                            print("Reject example →",
                                  "status:", q.get("status"),
                                  "resolve_time:", q.get("resolve_time"),
                                  "resolution:", q.get("resolution"),
                                  "resolved_value:", q.get("resolved_value"),
                                  "possibilities.type:", (q.get("possibilities") or {}).get("type"))
                            rejects += 1
                        if not is_final_resolved_binary_2024(q):
                            filtered += 1
                            continue
                        rec = {
                            "id": q.get("id"),
                            "question": q.get("title") or q.get("name") or q.get("question"),
                            "answer": _final_label(q),
                            "description": q.get("description") or q.get("body") or "",
                            "description_text": md_to_text(q.get("description") or q.get("body") or ""),
                            "resolution_criteria": extract_resolution_criteria(q),
                            "resolution_criteria_text": md_to_text(extract_resolution_criteria(q)),
                            "categories": q.get("categories") or [],
                            "gnews_query": build_gnews_query(q),
                            "news_articles": [],
                            "created_time": q.get("created_time"),
                            "publish_time": q.get("publish_time"),
                            "open_time": q.get("open_time"),
                            "close_time": q.get("close_time"),
                            "resolve_time": q.get("resolve_time"),
                        }
                        if rec["id"] in seen_ids:
                            continue
                        # Enrich with news
                        until = _iso(q.get("resolve_time"))
                        news = fetch_news_articles(rec["gnews_query"], until, max_articles=max_articles, min_articles=min_articles, leakage_days=leakage_days, domains_allow=domains_allow, domains_block=domains_block)
                        if not news:
                            enrich_missing.append(rec["id"])
                            continue
                        rec["news_articles"] = news
                        results.append(rec)
                        seen_ids.add(rec["id"])
                        kept += 1
                        print(f" kept={kept}", end="")
                        if kept % 10 == 0:
                            print(f" total={kept}", end="")
                        if kept >= 200 and offset > 1000:
                            break
                    print()
                    offset += 100
                    time.sleep(0.5)
                    if kept >= 200 and offset > 1000:
                        break
                    if len(items) < 100:
                        break

                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                jsonl_path = out_path[:-5] + ".jsonl" if out_path.endswith(".json") else out_path + ".jsonl"
                print(f"Writing {len(results)} records")
                with open(jsonl_path, "w", encoding="utf-8") as f:
                    for r in results:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                if enrich_missing:
                    os.makedirs("logs", exist_ok=True)
                    with open("logs/enrich_missing.csv", "w", encoding="utf-8") as f:
                        for rid in enrich_missing:
                            f.write(f"{rid}\n")
                print("✅ Done:", os.path.abspath(out_path))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    jsonl_path = out_path[:-5] + ".jsonl" if out_path.endswith(".json") else out_path + ".jsonl"
    print(f"Writing {len(results)} records")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    if enrich_missing:
        os.makedirs("logs", exist_ok=True)
        with open("logs/enrich_missing.csv", "w", encoding="utf-8") as f:
            for rid in enrich_missing:
                f.write(f"{rid}\n")
    print("✅ Done:", os.path.abspath(out_path))
