from __future__ import annotations

import os
from typing import Optional, Tuple
from urllib.parse import urlparse

import yaml


DEFAULT_TOP_TIER_NEWS = {
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "nytimes.com",
    "ft.com",
    "wsj.com",
    "bloomberg.com",
    "theguardian.com",
    "washingtonpost.com",
    "axios.com",
    "npr.org",
    "economist.com",
}

DEFAULT_SOCIAL = {"twitter.com", "x.com", "facebook.com", "reddit.com", "tiktok.com"}
DEFAULT_COMPANY_PR = {"prnewswire.com", "businesswire.com", "globenewswire.com"}


def _load_yaml(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def infer_genre(domain: Optional[str], referrer: Optional[str] = None, cfg_path: str = "config/domain_weights.yaml") -> str:
    """Infer a coarse genre from a domain and optional referrer.

    Returns one of: news, web, social, forecast_platform, report.
    """
    d = (domain or "").lower()
    cfg = _load_yaml(cfg_path)
    # Config override
    if d in cfg and isinstance(cfg[d], dict) and cfg[d].get("genre"):
        return str(cfg[d]["genre"]).strip()
    # Heuristics
    if d.endswith(".gov") or ".gov" in d or d.endswith(".mil") or "un.org" in d or d.endswith(".eu"):
        return "report"
    if d in DEFAULT_TOP_TIER_NEWS:
        return "news"
    if any(d.endswith("." + s) or d == s for s in DEFAULT_SOCIAL):
        return "social"
    if any(s in d for s in DEFAULT_COMPANY_PR) or any(p in d for p in ("press", "ir.", "investor")):
        return "report"
    if "metaculus.com" in d:
        return "forecast_platform"
    return "web"


def score_source(url: str, byline: Optional[str] = None, cfg_path: str = "config/domain_weights.yaml") -> Tuple[str, float]:
    """Return (genre, credibility_score) using YAML config and fallbacks.

    Defaults: top-tier news ~0.85; gov/official 0.9; company PR 0.7; blogs 0.4; social 0.3; unknown 0.5.
    """
    domain = _domain_of(url)
    cfg = _load_yaml(cfg_path)
    # Config override
    if domain in cfg:
        entry = cfg[domain] or {}
        genre = entry.get("genre") or infer_genre(domain, None, cfg_path)
        score = float(entry.get("score", 0.5))
        return genre, max(0.0, min(1.0, score))

    genre = infer_genre(domain, None, cfg_path)
    # Default scores by genre/domain class
    if genre == "report" and (domain.endswith(".gov") or ".gov" in domain or domain.endswith(".mil") or "un.org" in domain or domain.endswith(".eu")):
        score = 0.9
    elif genre == "news" and domain in DEFAULT_TOP_TIER_NEWS:
        score = 0.85
    elif genre == "report":  # company PR
        score = 0.7
    elif genre == "social":
        score = 0.3
    elif genre == "web":
        # Blogs and misc web
        score = 0.4 if any(p in domain for p in ("blog", "medium.com", "substack.com", "blogspot.")) else 0.5
    else:
        score = 0.5
    return genre, score

