from __future__ import annotations

import json
import os
import re
import hashlib
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from dateutil import parser as dateparser


ISO_Z = "%Y-%m-%dT%H:%M:%SZ"


def _to_utc_iso(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    try:
        dt = dateparser.parse(s)
        if dt is None:
            return None
        if dt.tzinfo is None:
            # assume UTC if timezone missing
            from datetime import timezone

            dt = dt.replace(tzinfo=timezone.utc)
        iso = dt.astimezone(dateparser.tz.UTC).isoformat()
        if iso.endswith("+00:00"):
            iso = iso[:-6] + "Z"
        return iso
    except Exception:
        return None


def _domain(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        return urlparse(url).netloc or None
    except Exception:
        return None


_BOILER_PATTERNS = [
    re.compile(r"^\s*Subscribe to .*", re.I),
    re.compile(r"^\s*Sign up .*", re.I),
    re.compile(r"^\s*Advertisement\s*$", re.I),
    re.compile(r"^\s*View comments\s*$", re.I),
]


def _strip_boilerplate(text: str) -> str:
    # Remove common boilerplate lines and excessive whitespace
    lines = [ln.strip() for ln in text.splitlines()]
    kept = []
    for ln in lines:
        if not ln:
            continue
        if any(pat.search(ln) for pat in _BOILER_PATTERNS):
            continue
        kept.append(ln)
    out = "\n".join(kept)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


def _sha256_url(url: Optional[str]) -> str:
    u = (url or "").encode("utf-8")
    return hashlib.sha256(u).hexdigest()


@dataclass
class DocRecord:
    doc_id: str
    url: Optional[str]
    title: Optional[str]
    byline: Optional[str]
    html: Optional[str]
    text: Optional[str]
    publish_date: Optional[str]
    domain: Optional[str]


def normalize_article(obj: Dict[str, Any]) -> DocRecord:
    url = obj.get("url")
    title = obj.get("title")
    byline = obj.get("byline")
    html = obj.get("html")
    text = obj.get("text") or obj.get("content") or obj.get("summary")
    pub = obj.get("publish_date") or obj.get("published")
    domain = obj.get("domain") or _domain(url)

    pub_iso = _to_utc_iso(pub)
    clean_text = _strip_boilerplate(text) if isinstance(text, str) else None
    return DocRecord(
        doc_id=_sha256_url(url),
        url=url,
        title=title,
        byline=byline,
        html=html,
        text=clean_text,
        publish_date=pub_iso,
        domain=domain,
    )


def iter_article_files(in_dir: str):
    for root, _dirs, files in os.walk(in_dir):
        for fn in files:
            if not fn.lower().endswith(".json"):
                continue
            yield os.path.join(root, fn)


def normalize_dir(in_dir: str, out_path: str) -> int:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    written = 0
    with open(out_path, "w", encoding="utf-8") as outf:
        for fp in iter_article_files(in_dir):
            try:
                obj = json.loads(open(fp, "r", encoding="utf-8").read())
            except Exception:
                continue
            rec = normalize_article(obj)
            outf.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            written += 1
    return written

