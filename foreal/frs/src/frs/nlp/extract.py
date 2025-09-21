from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    import spacy
    _NLP = spacy.load("en_core_web_trf")  # type: ignore
except Exception:
    _NLP = None


def _concise_rewrite(sentence: str) -> str:
    s = sentence.strip()
    s = re.sub(r"\s+", " ", s)
    # Remove leading reporting phrases
    s = re.sub(r"^(according to|report(?:s|ed) that|analysts (?:say|expect) that)\s+", "", s, flags=re.I)
    return s


def _entities(sentence: str) -> Tuple[List[str], List[str]]:
    if _NLP is None:
        return [], []
    doc = _NLP(sentence)
    actors = [e.text for e in doc.ents if e.label_ in ("PERSON", "ORG")]
    locs = [e.text for e in doc.ents if e.label_ in ("GPE", "LOC")]
    return actors, locs


def _modality(sentence: str) -> Tuple[str, float]:
    t = sentence.lower()
    if re.search(r"\bwill\b", t):
        return "will", 0.8
    if re.search(r"\blikely|probably\b", t):
        return "likely", 0.7
    if re.search(r"\bplan|aim\b", t):
        return "plan", 0.6
    if re.search(r"\bmay|might|could\b", t):
        return "might", 0.5
    return "will", 0.6


def _percent_override(sentence: str, base_conf: float) -> float:
    m = re.search(r"(\d{1,3})\s*%", sentence)
    if m:
        pct = int(m.group(1))
        if 0 <= pct <= 100:
            return max(base_conf, pct / 100.0)
    return base_conf


def _outcome_consequence(sentence: str) -> Tuple[Optional[str], List[str]]:
    outcome = None
    cons: List[str] = []
    m = re.search(r"result in ([^.]+)", sentence, flags=re.I)
    if m:
        cons.append(m.group(1).strip())
    m = re.search(r"leading to ([^.]+)", sentence, flags=re.I)
    if m:
        cons.append(m.group(1).strip())
    return outcome, cons


def _rationale(sentence: str) -> Optional[str]:
    m = re.search(r"(?:because|due to|as|over) (.+)$", sentence, flags=re.I)
    return m.group(1).strip() if m else None


def _conditions(sentence: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for kw in ["if", "unless", "provided that", "contingent on"]:
        m = re.search(rf"\b{kw}\b (.+)$", sentence, flags=re.I)
        if m:
            out.append({"text": m.group(1).strip(), "likelihood": None})
    return out


def extract_frs_components(sentence: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    meta = meta or {}
    summary = _concise_rewrite(sentence)
    actors, locs = _entities(sentence)
    outcome, cons = _outcome_consequence(sentence)
    marker, conf = _modality(sentence)
    conf = _percent_override(sentence, conf)
    rationale = _rationale(sentence)
    conditions = _conditions(sentence)
    return {
        "predicted_event": {"summary": summary, "type": "forecast", "canonical_event": None},
        "predicted_attributes": {
            "actors": actors,
            "locations": locs,
            "outcome": outcome,
            "consequences": cons,
        },
        "modality": {"marker": marker, "confidence": conf},
        "rationale": rationale,
        "conditions": conditions,
    }

