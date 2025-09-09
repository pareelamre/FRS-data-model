#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from html import unescape
from bs4 import BeautifulSoup, UnicodeDammit
from urllib.parse import urlparse
import urllib.robotparser as robotparser
import requests
try:
    from deep_translator import GoogleTranslator  # type: ignore
except Exception:
    GoogleTranslator = None  # optional

try:
    from newspaper import Article  # type: ignore
except Exception:
    Article = None


DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def allowed_by_robots(url: str, ua: str = DESKTOP_UA) -> bool:
    try:
        p = urlparse(url)
        robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
        rp = robotparser.RobotFileParser()
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(ua, url)
    except Exception:
        return True


def scrape(url: str) -> dict:
    if Article is None:
        # Fallback: fetch HTML and parse with BeautifulSoup directly
        try:
            resp = requests.get(url, headers={"User-Agent": DESKTOP_UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=20)
            resp.raise_for_status()
            return parse_html_with_bs(resp.content, url)
        except Exception:
            return {"url": url, "title": None, "text": None, "authors": [], "publish_date": None}
    art = Article(url)
    art.download()
    art.parse()
    result = {
        "url": url,
        "title": art.title,
        "text": art.text,
        "authors": art.authors,
        "publish_date": art.publish_date.isoformat() if art.publish_date else None,
    }
    # Fallback to BeautifulSoup if newspaper3k failed to extract meaningful content
    if not (result["title"] and result["text"]):
        try:
            resp = requests.get(url, headers={"User-Agent": DESKTOP_UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=20)
            resp.raise_for_status()
            bs_meta = parse_html_with_bs(resp.content, url)
            # Merge: only fill missing fields
            for k in ["title", "text", "publish_date"]:
                if not result.get(k) and bs_meta.get(k):
                    result[k] = bs_meta[k]
        except Exception:
            pass
    return result


def parse_html_with_bs(html_data, url: str) -> dict:
    # Robust decode for non-UTF pages (e.g., Shift_JIS/EUC-JP)
    if isinstance(html_data, (bytes, bytearray)):
        dammit = UnicodeDammit(html_data, is_html=True)
        html_text = dammit.unicode_markup or html_data.decode("utf-8", errors="ignore")
    else:
        html_text = html_data
    soup = BeautifulSoup(html_text, "html.parser")
    # Title candidates
    title = None
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    # Publish date candidates
    publish_date = None
    for sel in [
        ("meta", {"property": "article:published_time"}),
        ("meta", {"name": "pubdate"}),
        ("meta", {"name": "date"}),
        ("time", {}),
    ]:
        tag = soup.find(*sel)
        if tag:
            val = tag.get("content") or tag.get("datetime") or tag.text
            if val and len(val.strip()) >= 6:
                publish_date = val.strip()
                break
    # Main content candidates
    content_selectors = [
        "article",
        "main",
        "div.entry-content",
        "div.post-content",
        "div#content",
        "section.article",
    ]
    texts = []
    for sel in content_selectors:
        node = soup.select_one(sel)
        if node:
            texts.append(node.get_text(separator=" ", strip=True))
    # Fallback: all paragraphs
    if not texts:
        texts = [" ".join(p.get_text(strip=True) for p in soup.find_all("p"))]
    text = max(texts, key=len) if texts else ""
    return {
        "url": url,
        "title": title,
        "text": text,
        "authors": [],
        "publish_date": publish_date,
    }


FUTURE_TRIGGERS = [r"will try to", r"plans? to", r"is set to", r"is expected to", r"expected to", r"likely to", r"will", r"shall", r"may", r"might", r"could"]
TRIGGER_RE = re.compile(r"|".join(FUTURE_TRIGGERS), re.IGNORECASE)
CONDITION_RE = re.compile(r"if [^\.]+|depending on [^\.]+|depend(?:s|ing) on [^\.]+|unless [^\.]+|contingent on [^\.]+", re.IGNORECASE)
RATIONALE_RE = re.compile(r"because [^\.]+|since [^\.]+|due to [^\.]+|as [^\.]+", re.IGNORECASE)
DATE_RE = re.compile(r"by [A-Za-z]+ \d{1,2}, \d{4}|by \d{4}|after [A-Za-z]+ \d{4}|after [A-Za-z]+|before [A-Za-z]+ \d{4}|in \d{4}|on [A-Za-z]+ \d{1,2}, \d{4}", re.IGNORECASE)


def split_sentences(text: str):
    parts = re.split(r"(?<=[\.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def clean_html_text(s: str | None) -> str:
    if not s:
        return ""
    s2 = re.sub(r"<[^>]+>", " ", s)
    s2 = unescape(s2)
    s2 = re.sub(r"\s+", " ", s2).strip()
    return s2


def first_future_sentence(text: str) -> str | None:
    for s in split_sentences(text):
        if TRIGGER_RE.search(s):
            return s
    return None


def extract_attribute(snippet: str):
    m = DATE_RE.search(snippet)
    if not m:
        return None
    return {"date": m.group(0)}


def extract_conditions(text: str):
    m = CONDITION_RE.search(text)
    return m.group(0) if m else None


def extract_rationale(text: str):
    m = RATIONALE_RE.search(text)
    return m.group(0) if m else None


def guess_modality(snippet: str) -> str:
    s = snippet.lower()
    for trig in ["will try to", "is expected to", "expected to", "plans to", "plan to", "likely to", "will", "shall", "may", "might", "could"]:
        if trig in s:
            return trig
    return "will"


def frs_from_text(text: str):
    text = clean_html_text(text)
    if not text:
        return None
    sent = first_future_sentence(text)
    if not sent:
        return None
    return {
        "predicted_future_event": clean_html_text(sent),
        "predicted_attribute": extract_attribute(sent),
        "genre": "Forecasting hub",
        "credibility": "Medium",
        "conditions": extract_conditions(text),
        "rationale": extract_rationale(text),
        "modality": guess_modality(sent),
    }


def main():
    ap = argparse.ArgumentParser(description="Scrape a single URL and extract FRS if present")
    ap.add_argument("--url", required=False, help="URL to fetch (respects robots.txt unless --ignore-robots)")
    ap.add_argument("--html-file", required=False, help="Path to a saved HTML file to parse locally")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-frs", required=True)
    ap.add_argument("--ignore-robots", action="store_true")
    ap.add_argument("--translate-ja", action="store_true", help="Translate Japanese text to English before FRS extraction")
    args = ap.parse_args()

    meta = None
    if args.html_file:
        with open(args.html_file, "rb") as f:
            html = f.read()
        meta = parse_html_with_bs(html, args.url or "")
    elif args.url:
        if not args.ignore_robots and not allowed_by_robots(args.url):
            json.dump({"error": "blocked by robots.txt", "url": args.url}, open(args.out_json, "w", encoding="utf-8"), indent=2)
            json.dump([], open(args.out_frs, "w", encoding="utf-8"), indent=2)
            return
        meta = scrape(args.url)
    else:
        raise SystemExit("Provide either --html-file or --url")
    # Optional translation: detect Japanese characters and translate to English
    text = meta.get("text") or ""
    translated_text = None
    def looks_japanese(s: str) -> bool:
        jp = sum(1 for ch in s if (0x3040 <= ord(ch) <= 0x30FF) or (0x4E00 <= ord(ch) <= 0x9FFF))
        return jp > 20 and jp > len(s) * 0.05
    if args.translate_ja and text and looks_japanese(text) and GoogleTranslator is not None:
        try:
            translated_text = GoogleTranslator(source='ja', target='en').translate(text)
            if translated_text:
                meta["text_en"] = translated_text
        except Exception:
            translated_text = None
    json.dump(meta, open(args.out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    frs = frs_from_text(translated_text or text)
    out = []
    if frs:
        frs.update({
            "timestamp": meta.get("publish_date"),
            "source_url": meta.get("url"),
            "source_title": meta.get("title"),
            "source_domain": urlparse(meta.get("url") or "").netloc,
            "source_type": "forecasting_hub",
        })
        out.append(frs)
    json.dump(out, open(args.out_frs, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
