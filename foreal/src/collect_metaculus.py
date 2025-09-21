from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .utils.date_filters import parse_iso8601_to_utc, to_utc_iso, is_within_resolve_window, normalize_text


META_BASE = "https://www.metaculus.com/api2/questions/"


def _build_params(start_iso: str, end_iso: str, page_size: int = 100) -> Dict[str, Any]:
    # API v2 filtering on resolve time can be unreliable; fetch and filter locally.
    return {
        "limit": page_size,
    }


class HttpError(Exception):
    pass


@retry(wait=wait_exponential(multiplier=1, min=1, max=10), stop=stop_after_attempt(5), reraise=True,
       retry=retry_if_exception_type(HttpError))
def _get(url: str, params: Optional[Dict[str, Any]] = None, session: Optional[requests.Session] = None) -> Dict[str, Any]:
    sess = session or requests.Session()
    headers = {"Accept": "application/json"}
    resp = sess.get(url, params=params, headers=headers, timeout=30)
    if resp.status_code >= 500 or resp.status_code == 429:
        raise HttpError(f"Temporary error {resp.status_code}")
    resp.raise_for_status()
    return resp.json()


def _yield_pages(start_iso: str, end_iso: str) -> Iterable[Dict[str, Any]]:
    session = requests.Session()
    url = META_BASE
    params = _build_params(start_iso, end_iso)
    while url:
        data = _get(url, params=params, session=session)
        yield data
        next_url = data.get("next") or data.get("next_url")
        if next_url:
            url = next_url
            params = None
        else:
            break
        time.sleep(0.3)  # be polite


def _extract_record(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # Metaculus API v2: posts with nested 'question'
    q = obj.get("question") or {}
    qtype = (q.get("type") or obj.get("prediction_type") or "").lower()
    if qtype != "binary":
        return None
    # Determine resolution and resolve time
    resolved_flag = obj.get("resolved")
    resolve_time = obj.get("actual_resolve_time") or q.get("actual_resolve_time")
    resolution_value = q.get("resolution") if isinstance(q, dict) else None
    if not resolved_flag and not resolve_time and resolution_value is None:
        return None

    title = obj.get("title") or q.get("title")
    if not title:
        return None

    answer = resolution_value if resolution_value is not None else obj.get("resolution")
    # Normalize answer to "Yes"/"No"
    if isinstance(answer, bool):
        answer = "Yes" if answer else "No"
    elif isinstance(answer, (int, float)):
        answer = "Yes" if int(answer) == 1 else ("No" if int(answer) == 0 else None)
    elif isinstance(answer, str):
        al = answer.lower().strip()
        if al in ("true", "yes", "y", "1"):  # normalize
            answer = "Yes"
        elif al in ("false", "no", "n", "0"):
            answer = "No"
        else:
            answer = None

    record = {
        "id": obj.get("id") or q.get("id"),
        "question": title,
        "answer": answer,
        "description": q.get("description") or obj.get("description") or obj.get("html_description"),
        "resolution_criteria": obj.get("resolution_criteria") or q.get("resolution_criteria") or obj.get("resolves_criteria"),
        "created_time": obj.get("created_at") or obj.get("created_time"),
        "publish_time": obj.get("published_at") or obj.get("publish_time") or obj.get("publish_time_community"),
        "resolve_time": resolve_time,
        "categories": obj.get("categories") or [],
        "tags": obj.get("tags") or obj.get("tag_names") or [],
    }
    # Normalize timestamps if present
    for k in ("created_time", "publish_time", "resolve_time"):
        v = record.get(k)
        if v:
            try:
                record[k] = to_utc_iso(parse_iso8601_to_utc(v))
            except Exception:
                # Leave as-is if unparsable
                pass
    return record


def _dedupe(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen_norm: Dict[str, int] = {}
    for rec in records:
        q = rec.get("question") or ""
        qn = normalize_text(q)
        if qn in seen_norm:
            continue
        # Near-duplicate scan against existing
        dup = False
        for other in out:
            ratio = SequenceMatcher(a=normalize_text(other.get("question", "")), b=qn).ratio()
            if ratio >= 0.98:
                dup = True
                break
        if not dup:
            seen_norm[qn] = 1
            out.append(rec)
    return out


def _load_from_file(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    # Try JSONL then JSON array
    try:
        with open(path, "r", encoding="utf-8") as f:
            # Peek first non-empty char
            pos = f.tell()
            first_nonempty = ""
            for line in f:
                if line.strip():
                    first_nonempty = line.strip()
                    break
            f.seek(0)
            if first_nonempty.startswith("{") or first_nonempty.startswith("["):
                # Try parse as JSON object/array
                try:
                    data = json.load(f)
                    if isinstance(data, list):
                        for obj in data:
                            rec = _extract_record(obj) or obj
                            records.append(rec)
                    elif isinstance(data, dict):
                        # If 'results' key exists, iterate it; otherwise treat dict as one record
                        if "results" in data and isinstance(data["results"], list):
                            for obj in data.get("results", []):
                                rec = _extract_record(obj) or obj
                                records.append(rec)
                        else:
                            rec = _extract_record(data) or data
                            records.append(rec)
                except json.JSONDecodeError:
                    # Fallback: assume JSONL
                    f.seek(0)
                    for line in f:
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        rec = _extract_record(obj) or obj
                        records.append(rec)
            else:
                # Assume JSONL
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    rec = _extract_record(obj) or obj
                    records.append(rec)
    except FileNotFoundError:
        print(f"Input file not found: {path}", file=sys.stderr)
        return []
    return records


def collect(start: str, end: str, out_path: str, from_file: Optional[str] = None) -> int:
    start_dt = parse_iso8601_to_utc(start) if "T" in start else parse_iso8601_to_utc(start + "T00:00:00Z")
    end_dt = parse_iso8601_to_utc(end) if "T" in end else parse_iso8601_to_utc(end + "T23:59:59Z")
    start_iso = to_utc_iso(start_dt)
    end_iso = to_utc_iso(end_dt)

    records: List[Dict[str, Any]] = []

    if from_file:
        seed_records = _load_from_file(from_file)
        # If records lack Metaculus fields, try hydrating from API via source_url/id
        hydrated: List[Dict[str, Any]] = []
        for seed in seed_records:
            if isinstance(seed, dict) and (not seed.get("resolve_time") or not seed.get("prediction_type")):
                url = seed.get("source_url") or seed.get("url")
                qid = _id_from_url(url) if url else None
                if qid:
                    try:
                        obj = _get(f"{META_BASE}{qid}/")
                        rec = _extract_record(obj)
                        if rec:
                            hydrated.append(rec)
                    except Exception:
                        # Skip on failures
                        pass
                    time.sleep(0.2)
            else:
                # Already Metaculus-like
                if isinstance(seed, dict):
                    rec = _extract_record(seed)
                    if rec:
                        hydrated.append(rec)
        records = hydrated
    else:
        for page in _yield_pages(start_iso, end_iso):
            for obj in page.get("results", []):
                rec = _extract_record(obj)
                if not rec:
                    continue
                # Accept only truly resolved items
                rt = rec.get("resolve_time")
                ans = rec.get("answer")
                if not rt:
                    continue
                try:
                    rt_dt = parse_iso8601_to_utc(rt)
                except Exception:
                    # Sometimes resolve_time may be missing tz; try appending Z
                    try:
                        rt_dt = parse_iso8601_to_utc(rt + "Z")
                    except Exception:
                        continue
                if not is_within_resolve_window(rt_dt, start_dt, end_dt):
                    continue
                # Keep binary answers only (Yes/No) if present; otherwise allow None
                if ans is not None and ans not in ("Yes", "No"):
                    continue
                records.append(rec)

    # Final normalize + filter by resolve window just in case
    final: List[Dict[str, Any]] = []
    for rec in records:
        rt = rec.get("resolve_time")
        if not rt:
            continue
        try:
            if is_within_resolve_window(parse_iso8601_to_utc(rt), start_dt, end_dt):
                final.append(rec)
        except Exception:
            continue

    final = _dedupe(final)

    # Write JSONL
    os_ok = _ensure_parent_dirs(out_path)
    if not os_ok:
        print(f"Failed to prepare output directory for {out_path}", file=sys.stderr)
        return 1
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in final:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(final)} records to {out_path}")
    return 0


def _ensure_parent_dirs(path: str) -> bool:
    import os

    d = os.path.dirname(path)
    if not d:
        return True
    try:
        os.makedirs(d, exist_ok=True)
        return True
    except Exception:
        return False


def _id_from_url(url: Optional[str]) -> Optional[int]:
    if not url:
        return None
    try:
        # Expect forms like .../questions/12345/... or .../questions/12345/
        parts = url.strip("/").split("/")
        if "questions" in parts:
            i = parts.index("questions")
            if i + 1 < len(parts):
                return int(parts[i + 1])
    except Exception:
        return None
    return None


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect resolved binary Metaculus questions")
    p.add_argument("--start", required=True, help="Start date (YYYY-MM-DD or ISO)")
    p.add_argument("--end", required=True, help="End date (YYYY-MM-DD or ISO)")
    p.add_argument("--out", default="data/outputs/metaculus_2025Q1Q3.jsonl")
    p.add_argument("--from-file", dest="from_file", help="Load questions from existing JSON/JSONL instead of API")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return collect(args.start, args.end, args.out, from_file=args.from_file)


if __name__ == "__main__":
    sys.exit(main())
