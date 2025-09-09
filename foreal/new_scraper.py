#!/usr/bin/env python3
"""
Forecast & News Scraper
-----------------------
- Pulls question details from Metaculus
- Fetches related news articles from GNews
- Scrapes article content with newspaper3k
- Outputs JSON aligned with reference schema

CLI usage examples:
  python new_scraper.py --questions questions.json --out forecasting_qa_news.json \
      --gnews-key %GNEWS_API_KEY% --max-articles 5

Where questions.json is a list of objects: [{"id": 22050, "query": "..."}, ...]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import re
from html import unescape
from typing import Any, Dict, List, Optional, Iterable
from datetime import datetime, timezone, timedelta
import dateutil.parser as dtparser

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import feedparser

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:
    load_dotenv = None  # optional

try:
    from newspaper import Article  # type: ignore
except Exception:
    Article = None  # newspaper3k optional; handle gracefully at runtime


METACULUS_URL = "https://www.metaculus.com/api2/questions/{id}/"
METACULUS_LIST_URL = "https://www.metaculus.com/api2/questions/"
GNEWS_URL = "https://gnews.io/api/v4/search"


def _requests_session(total_retries: int = 3, backoff: float = 0.5, timeout: int = 15) -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=total_retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    # Stash a default timeout on the session
    session.request = _with_timeout(session.request, timeout)
    # Set a browser-like User-Agent to improve redirects (e.g., Google News)
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/html, */*",
    })
    return session


def _with_timeout(request_func, timeout):
    def wrapped(method, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = timeout
        return request_func(method, url, **kwargs)

    return wrapped


def strip_html(text: str | None) -> str | None:
    if not text:
        return text
    # crude but dependency-free HTML tag stripper
    no_tags = re.sub(r"<[^>]+>", "", text)
    return unescape(no_tags)


# very small stopword list to tame queries
STOPWORDS = set(
    "a an and are as at be before by can do does for from had has have if in into is it its may more not of on or should than that the their them then there these they this to until what when where which who will with without would".split()
)


def build_gnews_queries(raw: str, max_words_primary: int = 8) -> List[str]:
    # basic clean: remove punctuation except spaces and alphanumerics
    s = re.sub(r"[^\w\s]", " ", raw)
    tokens = [t for t in s.split() if t]
    # filter stopwords (case-insensitive) but preserve capitalization
    filtered = [t for t in tokens if t.lower() not in STOPWORDS]
    primary = " ".join(filtered[:max_words_primary]) or " ".join(tokens[:6])
    # secondary shorter variant
    secondary = " ".join(filtered[:5]) or " ".join(tokens[:4])
    # tertiary: pick longest 3 tokens as keywords
    longest = sorted(filtered or tokens, key=len, reverse=True)[:3]
    tertiary = " ".join(longest)
    # unique, non-empty
    seen = set()
    out: List[str] = []
    for q in [primary, secondary, tertiary]:
        q = q.strip()
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out or [raw]


def fetch_question(session: requests.Session, qid: int) -> Dict[str, Any]:
    resp = session.get(
        METACULUS_URL.format(id=qid),
        headers={"User-Agent": "foreal-requests/0.1"},
    )
    resp.raise_for_status()
    q = resp.json()
    description = q.get("description")
    resolution_criteria = q.get("resolution_criteria")
    # Normalize key names observed in API responses
    created_time = q.get("created_time") or q.get("created_at")
    publish_time = q.get("publish_time") or q.get("published_at")
    resolve_time = (
        q.get("resolve_time")
        or q.get("scheduled_resolve_time")
        or q.get("actual_resolve_time")
        or q.get("scheduled_close_time")
        or q.get("actual_close_time")
        or q.get("close_date")
    )
    return {
        "id": q.get("id", qid),
        "question": q.get("title"),
        # Keep both rich and plain text variants to match reference
        "description": description,
        "description_text": strip_html(description),
        "resolution_criteria": resolution_criteria,
        "resolution_criteria_text": strip_html(resolution_criteria),
        # Categories/tags
        "categories": q.get("tags", []),
        # Answer is unknown for future tasks; keep None placeholder
        "answer": None,
        # Keep original timestamps if needed by downstream
        "created_time": created_time,
        "publish_time": publish_time,
        "resolve_time": resolve_time,
    }


def search_news(session: requests.Session, query: str, api_key: str, max_articles: int | None = None, page_pause: float = 0.3) -> List[Dict[str, Any]]:
    """Fetch GNews articles for a query.

    If max_articles is None, paginate through all available pages.
    """
    collected: List[Dict[str, Any]] = []
    page = 1
    # Per-page size: if user requested a cap, try to use it; otherwise a high page size
    # GNews free tier typically allows up to 10 per page
    per_page = 10 if (max_articles is None or max_articles <= 0) else max(1, min(int(max_articles), 10))

    while True:
        params = {"q": query, "lang": "en", "apikey": api_key, "max": per_page, "page": page}
        resp = session.get(GNEWS_URL, params=params)
        if resp.status_code == 429:
            wait = 60
            try:
                wait = min(int(resp.headers.get("Retry-After", "60")), 180)
            except Exception:
                pass
            time.sleep(wait)
            continue
        if resp.status_code >= 400:
            # bubble up with minimal message to avoid logging secrets
            try:
                msg = resp.json().get("message")
            except Exception:
                msg = resp.text[:200]
            raise requests.HTTPError(f"GNews {resp.status_code}: {msg}", response=resp)
        # OK
        data = resp.json()
        items = data.get("articles", [])
        if not items:
            break
        collected.extend(items)
        # If caller asked for a cap, stop when reached
        if max_articles and len(collected) >= max_articles:
            collected = collected[:max_articles]
            break
        # Stop if last page was shorter than full page size
        if len(items) < per_page:
            break
        page += 1
        if page_pause:
            time.sleep(page_pause)
    return collected


def search_news_rss(query: str, max_articles: int | None = None) -> List[Dict[str, Any]]:
    """Fallback: use Google News RSS search without API key.

    Returns items with at least 'url' and 'title' fields.
    """
    q = requests.utils.quote(query)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    parsed = feedparser.parse(url)
    items: List[Dict[str, Any]] = []
    for e in parsed.entries:
        link = getattr(e, "link", None)
        title = getattr(e, "title", None)
        if not link:
            continue
        items.append({
            "url": link,
            "title": title,
            "description": getattr(e, "summary", None),
            "publishedAt": getattr(e, "published", None),
        })
        if max_articles and len(items) >= max_articles:
            break
    return items


def _resolve_google_news_url(session: requests.Session, url: str) -> str:
    try:
        if "news.google.com/rss/articles" in url:
            resp = session.get(url, allow_redirects=True)
            if resp.history and resp.url:
                return resp.url
    except Exception:
        pass
    return url


def scrape_article(session: requests.Session, url: str) -> Dict[str, Any]:
    if Article is None:
        return {"url": url, "title": None, "text": None, "authors": [], "publish_date": None}
    final_url = _resolve_google_news_url(session, url)
    art = Article(final_url)
    art.download()
    art.parse()
    return {
        "url": final_url,
        "title": art.title,
        "text": art.text,
        "authors": art.authors,
        "publish_date": (art.publish_date.isoformat() if art.publish_date else None),
    }


def build_entry(session: requests.Session, qid: int, query: str, api_key: str, delay: float = 0.5, max_articles: int | None = None, pre_question: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    question = pre_question or fetch_question(session, qid)
    question["gnews_query"] = query
    question["news_articles"] = []

    # Try multiple query variants to avoid 400s / empty results
    candidates = [query] + build_gnews_queries(query)
    items: List[Dict[str, Any]] = []
    for qtry in candidates:
        try:
            items = search_news(session, qtry, api_key, max_articles=max_articles)
            if items:
                question["gnews_query"] = qtry
                break
        except requests.HTTPError as e:
            # For 400, try next variant; for 429, it is handled inside search_news; others re-raise
            if e.response is not None and e.response.status_code in (400, 401, 403):
                # Attempt RSS fallback
                items = search_news_rss(qtry, max_articles=max_articles)
                if items:
                    question["gnews_query"] = qtry + " [rss]"
                    break
                continue
            else:
                raise
    for item in items:
        url = item.get("url")
        if not url:
            continue
        try:
            article = scrape_article(session, url)
        except Exception:
            # Fall back to metadata from GNews if scrape fails
            article = {"url": url, "title": item.get("title"), "text": None, "authors": [], "publish_date": item.get("publishedAt")}

        article.update(
            summary=item.get("description"),
            # Prepare a placeholder for downstream LLM summarization
            summary_llm=None,
            keywords=item.get("keywords") or [],
        )
        question["news_articles"].append(article)
        if delay:
            time.sleep(delay)

    return question


def parse_max_resolve_date(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    s = s.strip()
    try:
        # Accept both YYYY-MM-DD and DD-MM-YYYY styles; favor day-first
        dt = dtparser.parse(s, dayfirst=True)
        # If no time provided, set to end of day
        if dt.time() == datetime.min.time():
            dt = dt.replace(hour=23, minute=59, second=59)
        # Ensure timezone-aware (assume UTC if none)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def parse_question_resolve_time(q: Dict[str, Any]) -> Optional[datetime]:
    # Accept multiple possible keys from both list and detail payloads
    rt = (
        q.get("scheduled_resolve_time")
        or q.get("actual_resolve_time")
        or q.get("resolve_time")
        or q.get("scheduled_close_time")
        or q.get("actual_close_time")
        or q.get("close_date")
        or q.get("close_time")
    )
    if not rt:
        return None
    try:
        dt = dtparser.parse(rt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def load_questions(path: str | None) -> List[Dict[str, Any]]:
    if not path:
        # Default example; encourage providing a file
        return [{"id": 22050, "query": "Will the cherry blossoms reach full bloom in Tokyo?"}]
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Support either list of dicts or list of pairs
    normalized: List[Dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict) and "id" in item and "query" in item:
            normalized.append({"id": item["id"], "query": item["query"]})
        elif isinstance(item, list) and len(item) == 2:
            normalized.append({"id": item[0], "query": item[1]})
        else:
            raise ValueError("Unsupported questions format; expected objects with id and query")
    return normalized


def fetch_latest_questions(
    session: requests.Session,
    total: int,
    status: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Fetch latest Metaculus questions (id + title) using the list endpoint.

    Note: This uses public API2 list endpoint with pagination via limit/offset.
    """
    collected: List[Dict[str, Any]] = []
    limit = 100
    offset = 0
    params: Dict[str, Any] = {
        "limit": limit,
        "offset": offset,
        "order_by": "-publish_time",
        "format": "json",
    }
    if status:
        params["status"] = status
    if tags:
        params["search"] = ",".join(tags)

    while len(collected) < total:
        params["offset"] = offset
        resp = session.get(
            METACULUS_LIST_URL,
            params=params,
            headers={"User-Agent": "foreal-requests/0.1"},
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            break
        for q in results:
            collected.append({
                "id": q.get("id"),
                "query": q.get("title"),
                # carry resolve/close times so we can pre-filter without a detail call
                "scheduled_resolve_time": q.get("scheduled_resolve_time"),
                "actual_resolve_time": q.get("actual_resolve_time"),
                "scheduled_close_time": q.get("scheduled_close_time"),
                "actual_close_time": q.get("actual_close_time"),
            })
            if len(collected) >= total:
                break
        offset += limit
    return collected


def main():
    if load_dotenv:
        try:
            load_dotenv()
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Scrape Metaculus questions and related news articles (GNews + newspaper3k)")
    parser.add_argument("--questions", type=str, default=None, help="Path to JSON file with a list of {id, query} objects")
    parser.add_argument("--out", type=str, default="questions_for_predicting.json", help="Output JSON path")
    parser.add_argument("--gnews-key", type=str, default=os.getenv("GNEWS_API_KEY"), help="GNews API key (or set env GNEWS_API_KEY)")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between article scrapes (seconds)")
    parser.add_argument("--max-articles", type=int, default=None, help="Optional cap for articles per query from GNews (omit for no cap)")
    parser.add_argument("--min-articles", type=int, default=0, help="Minimum articles required to include a question")
    parser.add_argument("--target-count", type=int, default=None, help="Target number of questions in the output (used with --metaculus-latest)")
    parser.add_argument("--metaculus-latest", type=int, default=None, help="If set, fetch this many latest Metaculus questions to use as input")
    parser.add_argument("--metaculus-tags", type=str, default=None, help="Comma-separated tags to filter Metaculus questions")
    parser.add_argument("--metaculus-status", type=str, default=None, help="Optional Metaculus status filter (e.g., open, resolved)")
    parser.add_argument("--metaculus-id-range", type=str, default=None, help="Optional ID range 'start:end' to scan details without using the list API")
    parser.add_argument("--retries", type=int, default=3, help="HTTP retry attempts for requests")
    parser.add_argument("--timeout", type=int, default=15, help="HTTP request timeout in seconds")
    parser.add_argument("--max-resolve-date", type=str, default=None, help="Include only questions resolving on or before this date (e.g., 2025-01-01 or 01-01-2025)")
    args = parser.parse_args()

    if not args.gnews_key:
        raise SystemExit("GNews API key not provided. Set --gnews-key or env GNEWS_API_KEY.")

    session = _requests_session(total_retries=args.retries, timeout=args.timeout)

    # Determine questions source
    questions: List[Dict[str, Any]]
    if args.questions:
        questions = load_questions(args.questions)
    elif args.metaculus_id_range:
        # Build a synthetic list of IDs to visit; titles will be fetched per-id
        try:
            parts = [int(p.strip()) for p in args.metaculus_id_range.split(":", 1)]
            if len(parts) != 2:
                raise ValueError
            start, end = parts
            step = 1 if end >= start else -1
            ids = list(range(start, end + step, step))
        except Exception:
            raise SystemExit("Invalid --metaculus-id-range. Use 'start:end', e.g., 15000:30000")
        questions = [{"id": i, "query": ""} for i in ids]
    elif args.metaculus_latest:
        tags = [t.strip() for t in args.metaculus_tags.split(",") if t.strip()] if args.metaculus_tags else None
        # Start with a pool larger than target to satisfy min-articles filter later
        pool_size = args.metaculus_latest
        if args.target_count and args.target_count > pool_size:
            pool_size = args.target_count * 2
        questions = fetch_latest_questions(session, pool_size, status=args.metaculus_status, tags=tags)
    else:
        questions = load_questions(None)
    dataset: List[Dict[str, Any]] = []
    included = 0
    target = args.target_count or len(questions)
    max_resolve_dt = parse_max_resolve_date(args.max_resolve_date)
    for q in questions:
        qid = int(q["id"])  # type: ignore
        query_hint = str(q.get("query") or "")  # type: ignore
        try:
            pre_q: Optional[Dict[str, Any]] = None
            if max_resolve_dt is not None:
                # Try using list-provided close_date first
                rt = parse_question_resolve_time(q)
                if rt is None or rt > max_resolve_dt:
                    # If unknown or after limit, double-check with detail call once
                    pre_q = fetch_question(session, qid)
                    rt2 = parse_question_resolve_time(pre_q)
                    if rt2 is None or rt2 > max_resolve_dt:
                        continue
            if pre_q is None:
                # fetch details only when needed for building
                pre_q = fetch_question(session, qid)
            # Use the fetched title as the search query if not provided
            search_query = query_hint or pre_q.get("question") or ""
            entry = build_entry(session, qid, search_query, args.gnews_key, delay=args.delay, max_articles=args.max_articles, pre_question=pre_q)
            # Enforce min-articles threshold if requested
            if args.min_articles and len(entry.get("news_articles", [])) < args.min_articles:
                continue
            dataset.append(entry)
            included += 1
            # Incremental save to avoid losing long-run progress
            try:
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(dataset, f, indent=2, ensure_ascii=False)
            except Exception:
                pass
            if included >= target:
                break
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "HTTP"
            print(f"Failed to process question {qid}: status={code}")
        except Exception as e:
            print(f"Unexpected error for question {qid}: {e}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
