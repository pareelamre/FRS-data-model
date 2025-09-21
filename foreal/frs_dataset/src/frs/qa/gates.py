from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

from frs.filters.validity import leakage_risk
from frs.time.normalize import is_future_wrt_doc


def _required_present(rec: Dict[str, Any]) -> bool:
    try:
        if not rec.get("source_url"):
            return False
        if not rec.get("source_title"):
            return False
        pe = rec.get("predicted_event") or {}
        if not pe.get("summary"):
            return False
        mod = rec.get("modality") or {}
        if not mod.get("marker"):
            return False
        return True
    except Exception:
        return False


def _time_ok(rec: Dict[str, Any]) -> bool:
    t = (rec.get("predicted_attributes") or {}).get("time") or {}
    when = t.get("when")
    horizon = t.get("horizon")
    return bool(when or horizon)


def apply_gates(
    rec: Dict[str, Any],
    keep_training_negatives: bool = False,
    allow_low_cred: bool = False,
    allow_missing_time: bool = False,
) -> Tuple[bool, Optional[str]]:
    # Gate 1: required fields
    if not _required_present(rec):
        return False, "missing_required"

    # Gate 2: credibility
    cred = float(rec.get("source_credibility", 0.0) or 0.0)
    if not allow_low_cred and cred < 0.5:
        return False, "low_credibility"

    # Gate 3: time normalization or horizon present
    if not _time_ok(rec):
        if allow_missing_time:
            return True, None
        return (True, "kept_negative") if keep_training_negatives else (False, "no_time")

    # Gate 4: future wrt document
    doc_pub = rec.get("doc_published") or rec.get("statement_timestamp")
    when = ((rec.get("predicted_attributes") or {}).get("time") or {}).get("when")
    horizon = ((rec.get("predicted_attributes") or {}).get("time") or {}).get("horizon")
    fut = is_future_wrt_doc(when, horizon, doc_pub)
    if fut is False:
        return (True, "kept_negative") if keep_training_negatives else (False, "not_future_vs_doc")

    # Gate 5: leakage risk (if resolve_time present)
    resolve_time = rec.get("resolve_time") or rec.get("ground_truth_time")
    pub = doc_pub
    leak = leakage_risk(pub, resolve_time) if resolve_time else False
    if leak:
        return False, "leakage"

    return True, None


def filter_file(
    inp: str,
    out: str,
    keep_training_negatives: bool = False,
    allow_low_cred: bool = False,
    allow_missing_time: bool = False,
) -> Dict[str, int]:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    counters = {
        "total": 0,
        "kept": 0,
        "missing_required": 0,
        "low_credibility": 0,
        "no_time": 0,
        "not_future_vs_doc": 0,
        "leakage": 0,
        "kept_negative": 0,
    }
    with open(out, "w", encoding="utf-8") as outf:
        for line in open(inp, "r", encoding="utf-8"):
            if not line.strip():
                continue
            counters["total"] += 1
            rec = json.loads(line)
            keep, reason = apply_gates(
                rec,
                keep_training_negatives=keep_training_negatives,
                allow_low_cred=allow_low_cred,
                allow_missing_time=allow_missing_time,
            )
            if keep:
                if reason == "kept_negative":
                    counters["kept_negative"] += 1
                    rec["label"] = "negative"
                else:
                    rec["label"] = rec.get("label") or "positive"
                outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counters["kept"] += 1
            else:
                if reason in counters:
                    counters[reason] += 1
    return counters
