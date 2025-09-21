from __future__ import annotations

import os
from typing import Optional, Tuple

import yaml
from urllib.parse import urlparse


DEFAULT_WEIGHTS = {
    "reuters.com": ("news", 0.8),
    "apnews.com": ("news", 0.8),
    "bbc.com": ("news", 0.8),
    "nytimes.com": ("news", 0.8),
    "metaculus.com": ("forecast_platform", 0.7),
    "gov": ("report", 0.9),
    ".gov": ("report", 0.9),
    "twitter.com": ("social", 0.3),
    "x.com": ("social", 0.3),
}


def _load_yaml(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def score_source(url: str, byline: Optional[str] = None, cfg_path: str = "config/domain_weights.yaml") -> Tuple[str, float]:
    data = _load_yaml(cfg_path)
    domain = urlparse(url).netloc
    genre = "web"
    score = 0.5
    # Exact mapping
    if domain in data:
        g = data[domain].get("genre")
        s = data[domain].get("score")
        if g:
            genre = g
        if isinstance(s, (int, float)):
            score = float(s)
    else:
        # Fallback rules
        for key, (g, s) in DEFAULT_WEIGHTS.items():
            if key.startswith("."):
                if domain.endswith(key):
                    genre, score = g, s
                    break
            elif key in domain:
                genre, score = g, s
                break
    return genre, max(0.0, min(1.0, float(score)))

