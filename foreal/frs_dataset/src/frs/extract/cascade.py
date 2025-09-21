from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from ..parse.doc_loader import normalize_dir  # for types only
from .time_taggers import tag_with_time_taggers


SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Stage 1: explicit time expressions
MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
)
STAGE1_RE = re.compile(
    rf"\b(20\d{{2}}|{MONTHS}|q[1-4]\s*20\d{{2}}|by\s+\d+\s+(days?|weeks?|months?|years?)|within\s+\d+\s+(days?|weeks?|months?|years?)|over the next\s+\d+\s+(days?|weeks?|months?|years?)|by\s+q[1-4]\s*20\d{{2}}|by\s+(?:end|mid)\s+of\s+20\d{{2}}|in\s+20\d{{2}})\b",
    re.IGNORECASE,
)

# Stage 3 bootstrapping seed (negative/past hints)
PAST_HINT_RE = re.compile(r"\b(was|were|had|did|last\s+(year|month|week)|in\s+\d{4}\b(?<!20\d{2}))", re.IGNORECASE)


def sent_split(text: str) -> List[str]:
    parts = SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p and len(p.strip()) > 3]


def stage1_rule(sentence: str) -> bool:
    return bool(STAGE1_RE.search(sentence))


def stage2_tagger(sentence: str) -> bool:
    try:
        tags = tag_with_time_taggers(sentence)
        return bool(tags)
    except Exception:
        return False


def build_keyword_lexicons(positives: List[str], negatives: List[str], top_k: int = 30) -> Tuple[set, set]:
    def tokens(s: str) -> List[str]:
        return re.findall(r"[a-zA-Z]{3,}", s.lower())

    cf = Counter()
    cp = Counter()
    for s in positives:
        cf.update(tokens(s))
    for s in negatives:
        cp.update(tokens(s))
    # Compute simple ratio scores and take top tokens
    scores_f = {t: (cf[t] + 1) / (cp[t] + 1) for t in set(cf) | set(cp)}
    scores_p = {t: (cp[t] + 1) / (cf[t] + 1) for t in set(cf) | set(cp)}
    future_terms = {t for t, _ in sorted(scores_f.items(), key=lambda x: x[1], reverse=True)[:top_k]}
    past_terms = {t for t, _ in sorted(scores_p.items(), key=lambda x: x[1], reverse=True)[:top_k]}
    return future_terms, past_terms


def keyword_scores(sentence: str, future_terms: set, past_terms: set) -> Tuple[float, float, float]:
    toks = set(re.findall(r"[a-zA-Z]{3,}", sentence.lower()))
    s_f = sum(1.0 for t in toks if t in future_terms)
    s_p = sum(1.0 for t in toks if t in past_terms)
    return s_f, s_p, s_f - s_p


def neural_score(sentence: str) -> Optional[float]:
    import os

    model_path = os.environ.get("FUTURE_CLS_PATH")
    if not model_path:
        return None
    try:
        from transformers import pipeline  # type: ignore

        pipe = pipeline("text-classification", model=model_path, tokenizer=model_path)
        out = pipe(sentence, truncation=True, max_length=256)
        if out and isinstance(out, list):
            item = out[0]
            label = (item.get("label") or "").lower()
            score = float(item.get("score") or 0.0)
            return score if "future" in label or label.startswith("yes") else 1.0 - score
    except Exception:
        return None
    return None


def run_cascade(docs_path: str, out_path: str, tau_keywords: float = 1.0, tau_clf: float = 0.6) -> Dict[str, int]:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_f = open(out_path, "w", encoding="utf-8")
    counts = {"stage1": 0, "stage2": 0, "stage3": 0, "stage4": 0}

    # First pass: gather sentences and seed positives/negatives
    docs = [json.loads(l) for l in open(docs_path, "r", encoding="utf-8") if l.strip()]
    pos_sents: List[Tuple[str, int, str, str]] = []  # (doc_id, idx, url, sentence)
    neg_sents: List[str] = []
    all_sents: List[Tuple[str, int, str, str]] = []
    for d in docs:
        doc_id = d.get("doc_id")
        url = d.get("url")
        text = d.get("text") or ""
        sents = sent_split(text)
        for i, s in enumerate(sents):
            all_sents.append((doc_id, i, url, s))
            if stage1_rule(s):
                pos_sents.append((doc_id, i, url, s))
            if PAST_HINT_RE.search(s or ""):
                neg_sents.append(s)

    # Build lexicons for stage 3
    future_terms, past_terms = build_keyword_lexicons([s for _, _, _, s in pos_sents], neg_sents)
    if not future_terms:
        future_terms = {
            "will",
            "likely",
            "probably",
            "plan",
            "plans",
            "aim",
            "aims",
            "expect",
            "expects",
            "forecast",
            "forecasts",
            "project",
            "projects",
            "within",
            "by",
            "in",
            "quarter",
            "q1",
            "q2",
            "q3",
            "q4",
            "year",
            "years",
            "months",
        }
    if not past_terms:
        past_terms = {"was", "were", "did", "had", "last", "previous", "ago", "earlier"}

    seen = set()
    # Stage 1 output
    for doc_id, i, url, s in pos_sents:
        key = (doc_id, i)
        if key in seen:
            continue
        seen.add(key)
        rec = {
            "doc_id": doc_id,
            "source_url": url,
            "sentence": s,
            "sent_idx": i,
            "stage": 1,
            "scores": {"rule": 1.0},
        }
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts["stage1"] += 1

    # Stage 2: temporal taggers
    for doc_id, i, url, s in all_sents:
        key = (doc_id, i)
        if key in seen:
            continue
        if stage2_tagger(s):
            seen.add(key)
            rec = {
                "doc_id": doc_id,
                "source_url": url,
                "sentence": s,
                "sent_idx": i,
                "stage": 2,
                "scores": {"time_tagger": 1.0},
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["stage2"] += 1

    # Stage 3: keyword scoring
    for doc_id, i, url, s in all_sents:
        key = (doc_id, i)
        if key in seen:
            continue
        sf, sp, delta = keyword_scores(s, future_terms, past_terms)
        if delta >= tau_keywords:
            seen.add(key)
            rec = {
                "doc_id": doc_id,
                "source_url": url,
                "sentence": s,
                "sent_idx": i,
                "stage": 3,
                "scores": {"future": sf, "past": sp, "delta": delta},
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["stage3"] += 1

    # Stage 4: Neural classifier (optional)
    for doc_id, i, url, s in all_sents:
        key = (doc_id, i)
        if key in seen:
            continue
        score = neural_score(s)
        if score is not None and score >= tau_clf:
            seen.add(key)
            rec = {
                "doc_id": doc_id,
                "source_url": url,
                "sentence": s,
                "sent_idx": i,
                "stage": 4,
                "scores": {"clf": score},
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["stage4"] += 1

    out_f.close()
    return counts
