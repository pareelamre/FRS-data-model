from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from datasketch import MinHash, MinHashLSH

try:
    import spacy

    try:
        _NLP = spacy.load("en_core_web_sm")
    except Exception:
        _NLP = spacy.blank("en")
except Exception:
    _NLP = None  # type: ignore


STOPWORDS = set(
    """
    a an the and or but if then else when while of in on at to for from by with as is are was were be been being this that these those it its it's they them their you your i we us our not no do does did will would can could should may might about into over under after before during within without than such also more most other some any each many much few who whom whose which what where why how
    """.split()
)


def _normalize_tokens(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    toks = [t for t in text.split() if t and t not in STOPWORDS]
    if _NLP is not None:
        try:
            doc = _NLP(" ".join(toks))
            toks = [getattr(t, "lemma_", t.text) for t in getattr(doc, "tokens", [])] or [t.lemma_ for t in doc]
        except Exception:
            pass
    return toks


def canonicalize(summary: str) -> str:
    # Remove named entities if spaCy available
    if _NLP is not None:
        try:
            d = _NLP(summary)
            spans = [(ent.start_char, ent.end_char) for ent in getattr(d, "ents", [])]
            s = []
            last = 0
            for a, b in spans:
                s.append(summary[last:a])
                last = b
            s.append(summary[last:])
            summary = " ".join(s)
        except Exception:
            pass
    toks = _normalize_tokens(summary)
    return " ".join(toks)


def _minhash(tokens: Iterable[str], num_perm: int = 64) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for t in set(tokens):
        mh.update(str(t).encode("utf-8"))
    return mh


def dedup_and_conflicts(inp: str, out: str, report_csv: str, threshold: float = 0.85) -> Tuple[int, int]:
    rows = [json.loads(l) for l in open(inp, "r", encoding="utf-8") if l.strip()]
    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    kept_map: Dict[str, Dict[str, Any]] = {}
    dup_count = 0
    canon_to_id: Dict[str, str] = {}
    id_to_canon: Dict[str, str] = {}
    dup_of: Dict[str, str] = {}

    for r in rows:
        rid = r.get("id") or r.get("_id") or r.get("uuid") or r.get("provenance", {}).get("input_hashes", [None])[0]
        if rid is None:
            # generate synthetic id
            rid = f"row{len(kept_map) + dup_count + 1}"
            r["_id"] = rid
        canon = canonicalize(r.get("predicted_event", {}).get("summary", ""))
        id_to_canon[rid] = canon
        toks = canon.split()
        mh = _minhash(toks)
        candidates = lsh.query(mh)
        if not candidates:
            lsh.insert(rid, mh)
            kept_map[rid] = r
            canon_to_id.setdefault(canon, rid)
        else:
            # Compare with the first candidate; pick higher confidence
            base_id = candidates[0]
            base = kept_map.get(base_id, r)
            if float(r.get("extraction_confidence", 0.0)) > float(base.get("extraction_confidence", 0.0)):
                kept_map[rid] = r
                # mark duplicate_of for the base
                base["duplicate_of"] = rid
                dup_of[base_id] = rid
                kept_map[base_id] = base
            else:
                r["duplicate_of"] = base_id
                dup_of[rid] = base_id
                kept_map.setdefault(base_id, base)
            dup_count += 1

    # Write output: all records with duplicate_of markers where applicable
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            rid = r.get("id") or r.get("_id")
            if rid in dup_of:
                r["duplicate_of"] = dup_of[rid]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Conflicts report by canonical summary
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        canon = id_to_canon.get(r.get("_id") or r.get("id") or "", canonicalize(r.get("predicted_event", {}).get("summary", "")))
        groups[canon].append(r)
    with open(report_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["canonical_summary", "count", "unique_when", "stance_conflict"])
        for canon, items in groups.items():
            whens = sorted({(i.get("predicted_attributes", {}).get("time", {}) or {}).get("when") for i in items if (i.get("predicted_attributes", {}).get("time", {}) or {}).get("when")})
            stance_vals = sorted({(i.get("predicted_attributes", {}).get("outcome")) for i in items if i.get("predicted_attributes", {}).get("outcome")})
            stance_conflict = 1 if len(stance_vals) > 1 else 0
            w.writerow([canon[:120], len(items), "|".join([w or "" for w in whens]), stance_conflict])

    return len(kept_map), dup_count
