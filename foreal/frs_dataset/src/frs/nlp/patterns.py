from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# Optional spaCy for NER
try:
    import spacy

    try:
        _NLP = spacy.load("en_core_web_sm")
    except Exception:  # model not downloaded
        _NLP = spacy.blank("en")
except Exception:  # spaCy not installed
    _NLP = None  # type: ignore


MODAL_MAP = [
    (re.compile(r"\bwill\b", re.I), ("will", 0.8)),
    (re.compile(r"\blikely|probably\b", re.I), ("likely", 0.7)),
    (re.compile(r"\b(plan|plans|aim|aims|expect|expects)\b", re.I), ("plans_to", 0.6)),
    (re.compile(r"\bmay|might\b", re.I), ("may", 0.5)),
]

PCT_RE = re.compile(r"(\d{1,3})\s*%")


COND_KWS = [
    ("if", re.compile(r"\bif\b\s+(.+)", re.I)),
    ("unless", re.compile(r"\bunless\b\s+(.+)", re.I)),
    ("provided that", re.compile(r"\bprovided that\b\s+(.+)", re.I)),
    ("contingent on", re.compile(r"\bcontingent on\b\s+(.+)", re.I)),
]

LIKELY_HINTS = {
    "strongly": 0.8,
    "highly": 0.75,
    "possibly": 0.45,
    "maybe": 0.4,
    "unlikely": 0.3,
}


RATIONALE_RE = re.compile(
    r"\b(?:because|due to|as|over|thanks to|so that)\b\s*([^.,;:]+)", re.I
)

CAUSAL_VERBS_RE = re.compile(
    r"\b(cause|lead to|result in|drive|trigger|enable|due to)\b", re.I
)


def _modality(sentence: str) -> Dict[str, Any]:
    marker = None
    conf = None
    for rx, (m, c) in MODAL_MAP:
        if rx.search(sentence):
            marker = m
            conf = c
            break
    # percentage override if present and greater than baseline
    m = PCT_RE.search(sentence)
    if m:
        pct = int(m.group(1))
        pct_conf = max(0.0, min(1.0, pct / 100.0))
        if conf is None or pct_conf > conf:
            conf = pct_conf
            if marker is None:
                marker = "likely" if pct_conf >= 0.7 else ("may" if pct_conf >= 0.5 else "might")
    if marker is None:
        marker = "will"
        conf = 0.6
    return {"marker": marker, "confidence": conf}


def _conditions(sentence: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for name, rx in COND_KWS:
        m = rx.search(sentence)
        if m:
            text = m.group(1).strip()
            # simple likelihood heuristic
            lik = None
            for word, val in LIKELY_HINTS.items():
                if re.search(rf"\b{word}\b", sentence, re.I):
                    lik = val
                    break
            out.append({"text": text, "likelihood": lik})
    return out


def _rationale(sentence: str) -> Optional[str]:
    m = RATIONALE_RE.search(sentence)
    if m:
        return m.group(1).strip()
    # Preceding clause with causal verbs: take up to the comma before causal verb
    if CAUSAL_VERBS_RE.search(sentence):
        parts = re.split(r",\s*", sentence)
        if len(parts) > 1:
            # heuristic: last comma-separated segment often contains the cause
            return parts[-1].strip()
    return None


def _ner(sentence: str, doc: Optional[str]) -> Tuple[List[str], List[str]]:
    if _NLP is None:
        return [], []
    try:
        nlp = _NLP
        # If blank nlp, add simple sentencizer to avoid errors
        doc_sp = nlp(sentence)
        actors = [e.text for e in getattr(doc_sp, "ents", []) if e.label_ in ("PERSON", "ORG")]
        locs = [e.text for e in getattr(doc_sp, "ents", []) if e.label_ in ("GPE", "LOC")]
        return actors, locs
    except Exception:
        return [], []


def extract_components(sentence: str, doc: str | None = None) -> Dict[str, Any]:
    mod = _modality(sentence)
    conds = _conditions(sentence)
    rat = _rationale(sentence)
    actors, locs = _ner(sentence, doc)
    return {
        "modality": mod,
        "conditions": conds,
        "rationale": rat,
        "actors": actors,
        "locations": locs,
    }

