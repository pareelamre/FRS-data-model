from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Optional heavy deps are guarded
try:
    import spacy
    _NLP = spacy.load("en_core_web_trf")  # type: ignore
except Exception:
    _NLP = None

try:
    import syntok.segmenter as segmenter  # type: ignore
except Exception:
    segmenter = None  # type: ignore

_MODAL_RE = re.compile(
    r"\b(will|likely|probably|might|may|could|expect|expects|forecast|forecasts|projection|project|projects|plan|plans|aim|aims)\b",
    re.IGNORECASE,
)
_TIME_HINT_RE = re.compile(r"\bby\s+\d{4}|in\s+\d+\s+(years?|months?)\b", re.IGNORECASE)


def split_sentences(text: str) -> List[str]:
    if _NLP is not None:
        doc = _NLP(text)
        return [s.text.strip() for s in doc.sents if s.text.strip()]
    if segmenter is not None:
        sents: List[str] = []
        for paragraph in segmenter.process(text):
            sent = "".join(token.spacing + token.value for token in paragraph)
            sent = sent.strip()
            if sent:
                sents.append(sent)
        return sents
    # Fallback regex
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def rule_score(text: str) -> float:
    score = 0.0
    if _MODAL_RE.search(text):
        score += 0.5
    if _TIME_HINT_RE.search(text):
        score += 0.3
    # Clamp
    return min(1.0, score)


def ml_score(text: str) -> Optional[float]:
    # Optional DistilRoBERTa classifier by HF path in env FUTURE_CLS_PATH
    path = os.environ.get("FUTURE_CLS_PATH")
    if not path:
        return None
    try:
        from transformers import pipeline  # type: ignore

        pipe = pipeline("text-classification", model=path, tokenizer=path)
        out = pipe(text, truncation=True, max_length=256)
        if out and isinstance(out, list):
            item = out[0]
            label = (item.get("label") or "").lower()
            score = float(item.get("score") or 0.0)
            return score if "future" in label or label.startswith("yes") else 1.0 - score
    except Exception:
        return None
    return None


def is_future_sentence(text: str, threshold: float = 0.6) -> Tuple[bool, float]:
    s_rule = rule_score(text)
    s_ml = ml_score(text)
    s = s_ml if s_ml is not None else s_rule
    return (s >= threshold, s)

