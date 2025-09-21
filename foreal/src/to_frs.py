from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


def _domain(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        return urlparse(url).netloc or None
    except Exception:
        return None


def to_frs_record(row: Dict[str, Any]) -> Dict[str, Any]:
    q = row.get("question") or ""
    resolve_time = row.get("resolve_time")
    publish_time = row.get("publish_time") or row.get("created_time")
    met_id = row.get("id")
    source_url = f"https://www.metaculus.com/questions/{met_id}/" if met_id else None
    articles = row.get("articles") or []
    evidence: List[Dict[str, Any]] = []
    for art in articles:
        url = art.get("url")
        evidence.append({
            "url": url,
            "title": art.get("title"),
            "publish_date": art.get("publish_date"),
            "source_domain": _domain(url),
            "summary": art.get("summary_auto") or art.get("snippet") or "",
        })

    modality = "will" if q.lower().strip().startswith("will ") else "other"
    # Coerce answer to Yes/No if present
    ans_in = row.get("answer")
    ans_label: Optional[str]
    if isinstance(ans_in, str):
        al = ans_in.strip().lower()
        if al in ("yes", "true", "1", "y"):
            ans_label = "Yes"
        elif al in ("no", "false", "0", "n"):
            ans_label = "No"
        else:
            ans_label = None
    elif isinstance(ans_in, bool):
        ans_label = "Yes" if ans_in else "No"
    elif isinstance(ans_in, (int, float)):
        ans_label = "Yes" if int(ans_in) == 1 else ("No" if int(ans_in) == 0 else None)
    else:
        ans_label = None

    frs = {
        "predicted_future_event": q,
        "predicted_attribute": {"date": resolve_time},
        "genre": "Forecasting hub",
        "credibility": "Medium",
        "modality": modality,
        "timestamp": publish_time,
        "source_url": source_url,
        "source_title": q,
        "source_domain": "www.metaculus.com",
        "source_type": "forecasting_hub",
        # Extensions with resolution metadata
        "resolved": True if resolve_time else False,
        "answer": ans_label,
        "resolve_time": resolve_time,
        "frs_version": "1.0",
        "evidence": evidence,
    }
    return frs


def convert(inp: str, out: Optional[str], out_resolved: Optional[str], out_unresolved: Optional[str]) -> int:
    with open(inp, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out_rows = [to_frs_record(r) for r in rows]

    if out_resolved or out_unresolved:
        res_rows = [r for r in out_rows if r.get("resolved") and r.get("answer") in ("Yes", "No")]
        unres_rows = [r for r in out_rows if not (r.get("resolved") and r.get("answer") in ("Yes", "No"))]
        if out_resolved:
            _ensure_parent_dirs(out_resolved)
            with open(out_resolved, "w", encoding="utf-8") as f:
                for r in res_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"Wrote {len(res_rows)} FRS resolved records -> {out_resolved}")
        if out_unresolved:
            _ensure_parent_dirs(out_unresolved)
            with open(out_unresolved, "w", encoding="utf-8") as f:
                for r in unres_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"Wrote {len(unres_rows)} FRS unresolved records -> {out_unresolved}")
    else:
        assert out, "--out required when not splitting"
        _ensure_parent_dirs(out)
        with open(out, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(out_rows)} FRS records -> {out}")
    return 0


def _ensure_parent_dirs(path: str) -> None:
    import os

    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert final dataset to FRS data model JSONL")
    p.add_argument("--in", dest="inp", required=True, help="Input JSONL (final with articles + summaries)")
    p.add_argument("--out", help="Output FRS JSONL (when not splitting)")
    p.add_argument("--out-resolved", dest="out_resolved", help="Write resolved records to this file")
    p.add_argument("--out-unresolved", dest="out_unresolved", help="Write unresolved records to this file")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return convert(args.inp, args.out, args.out_resolved, args.out_unresolved)


if __name__ == "__main__":
    import sys

    sys.exit(main())
