from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from tenacity import wait_exponential, retry, retry_if_exception_type, stop_after_attempt


STOPWORDS = set(
    """
    a an the and or but if then else when while of in on at to for from by with as is are was were be been being this that these those it its it's they them their you your i we us our not no do does did will would can could should may might about into over under after before during within without than such also more most other some any each many much few who whom whose which what where why how
    """.split()
)


def _sent_tokenize(text: str) -> List[str]:
    import re

    # Simple sentence splitter
    text = text.replace("\r", " ")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    # Clean and keep reasonable sentences
    out = []
    for s in parts:
        s = s.strip()
        if 30 <= len(s) <= 400:  # length heuristics
            out.append(s)
    return out[:100]


def _keywords(text: str) -> List[str]:
    import re

    toks = re.findall(r"[A-Za-z0-9']+", text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 2]


def _score_sentence(sent: str, kw: List[str], pos_weight: float) -> float:
    s_kw = set(_keywords(sent))
    overlap = len(s_kw.intersection(kw))
    length_penalty = 1.0
    L = len(sent)
    if L > 250:
        length_penalty = 0.8
    elif L < 50:
        length_penalty = 0.7
    return (overlap + 0.5) * length_penalty + pos_weight


def _summarize_local(question: str, content: str, max_sentences: int = 3, max_chars: int = 600) -> str:
    sents = _sent_tokenize(content)
    if not sents:
        return ""
    kw = _keywords(question)
    scored = []
    for i, s in enumerate(sents):
        pos_bonus = 1.0 if i < 3 else 0.4 if i < 8 else 0.0
        scored.append(( _score_sentence(s, kw, pos_bonus), i, s ))
    scored.sort(reverse=True)
    chosen = []
    used_idx = set()
    for _, idx, s in scored:
        if idx in used_idx:
            continue
        chosen.append((idx, s))
        used_idx.add(idx)
        if len(chosen) >= max_sentences:
            break
    chosen.sort(key=lambda x: x[0])
    summary = " ".join(s for _, s in chosen)
    return summary[:max_chars].strip()


def summarize(inp: str, out: str, max_sentences: int = 3, max_chars: int = 600) -> int:
    with open(inp, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        question = row.get("question") or ""
        arts = row.get("articles") or []
        new_arts = []
        for art in arts:
            content = art.get("content") or ""
            summ = _summarize_local(question, content, max_sentences=max_sentences, max_chars=max_chars)
            art2 = dict(art)
            art2["summary_auto"] = summ
            new_arts.append(art2)
            time.sleep(0.05)
        row2 = dict(row)
        row2["articles"] = new_arts
        out_rows.append(row2)

    _ensure_parent_dirs(out)
    with open(out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Summarized {len(out_rows)} questions locally -> {out}")
    return 0


def _ensure_parent_dirs(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Locally summarize news articles per question (no LLM)")
    p.add_argument("--in", dest="inp", required=True, help="Input JSONL with articles and content")
    p.add_argument("--out", required=True, help="Output JSONL with local summaries appended")
    p.add_argument("--max-sentences", type=int, default=3)
    p.add_argument("--max-chars", type=int, default=600)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return summarize(args.inp, args.out, max_sentences=args.max_sentences, max_chars=args.max_chars)


if __name__ == "__main__":
    sys.exit(main())
