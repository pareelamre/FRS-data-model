from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple
from uuid import UUID, uuid4

from dateutil import parser as dateparser
from jsonschema import Draft202012Validator

from ..models import FRSRecord, Modality, PredictedAttributes, PredictedEvent, PredictedTime
from ..util.provenance import make_provenance


def _load_schema() -> Dict[str, Any]:
    here = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    schema_path = os.path.join(here, "schema", "frs.schema.json")
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)


SCHEMA = _load_schema()
VALIDATOR = Draft202012Validator(SCHEMA)


def _infer_modality(text: str) -> Tuple[str, float]:
    t = text.lower()
    if " will " in f" {t} ":
        return "will", 0.8
    if any(m in f" {t} " for m in [" likely ", " probably "]):
        return "likely", 0.7
    if any(m in f" {t} " for m in [" might ", " may ", " could "]):
        return "might", 0.5
    return "will", 0.6


def _extract_time(text: str) -> Tuple[Optional[datetime], Optional[str], float]:
    # Try parse explicit date mentions
    try:
        when = dateparser.parse(text, fuzzy=True)
        if when is not None and when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return when, None, 0.7
    except Exception:
        pass
    # ISO-ish date pattern fallback
    m = re.search(r"(20\d{2}-\d{2}-\d{2})", text)
    if m:
        try:
            when = datetime.fromisoformat(m.group(1)).replace(tzinfo=timezone.utc)
            return when, None, 0.6
        except Exception:
            pass
    return None, None, 0.4


def _credibility_for_domain(domain: Optional[str]) -> float:
    if not domain:
        return 0.5
    d = domain.lower()
    # Simple heuristic table; override as needed
    high = {"www.metaculus.com", "www.nytimes.com", "www.bbc.com", "www.reuters.com"}
    medium = {"news.google.com", "www.yahoo.com", "www.forbes.com"}
    if d in high:
        return 0.85
    if d in medium:
        return 0.7
    return 0.6


def _domain_from_url(url: Optional[str]) -> Optional[str]:
    from urllib.parse import urlparse

    if not url:
        return None
    try:
        return urlparse(url).netloc or None
    except Exception:
        return None


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def sentences_to_frs(sent_record: Dict[str, Any], page_meta: Optional[Dict[str, Any]] = None) -> FRSRecord:
    page_meta = page_meta or {}
    # Basic fields from sentence + page
    text = sent_record.get("text") or sent_record.get("sentence") or ""
    source_url = sent_record.get("url") or page_meta.get("url")
    source_title = sent_record.get("title") or page_meta.get("title") or text[:80]
    statement_ts = sent_record.get("timestamp") or page_meta.get("timestamp")
    if statement_ts:
        try:
            statement_dt = dateparser.parse(statement_ts)
        except Exception:
            statement_dt = datetime.now(tz=timezone.utc)
    else:
        statement_dt = datetime.now(tz=timezone.utc)

    domain = _domain_from_url(source_url)
    # Genre mapping; default to "web"
    genre = sent_record.get("genre") or page_meta.get("genre") or "web"
    if genre == "forecasting_hub":
        genre = "forecast_platform"

    # Extraction components
    marker, modality_conf = _infer_modality(text)
    when, horizon, time_conf = _extract_time(text)
    cred = page_meta.get("source_credibility")
    if cred is None:
        cred = _credibility_for_domain(domain)

    # Build FRS model
    frs = FRSRecord(
        id=UUID(sent_record.get("id")) if sent_record.get("id") else uuid4(),
        source_url=source_url or "http://example.com/",
        source_title=source_title,
        genre=genre,  # type: ignore[arg-type]
        source_credibility=_clip01(float(cred)),
        statement_timestamp=statement_dt,
        predicted_event=PredictedEvent(summary=text, type="forecast", canonical_event=None),
        predicted_attributes=PredictedAttributes(
            actors=sent_record.get("actors") or [],
            locations=sent_record.get("locations") or [],
            outcome=None,
            consequences=sent_record.get("consequences") or [],
            time=PredictedTime(when=when, horizon=horizon),
        ),
        modality=Modality(marker=marker, confidence=_clip01(modality_conf)),
        extraction_confidence=0.0,  # temp
    )

    # Compute extraction_confidence as average of sub-scores
    subs = [
        _clip01(modality_conf),
        _clip01(time_conf),
        _clip01(float(cred) if cred is not None else 0.6),
    ]
    frs.extraction_confidence = _clip01(sum(subs) / len(subs))

    # Attach provenance (basic example parameters)
    prov = make_provenance(
        components={
            "text": text,
            "modality": {"marker": marker, "conf": modality_conf},
            "time": {"when": when.isoformat() if when else None, "horizon": horizon, "conf": time_conf},
        },
        params={"credibility_domain": domain},
    )
    frs.provenance = prov

    # Validate against JSON Schema (raise if invalid)
    errors = sorted(VALIDATOR.iter_errors(json.loads(frs.model_dump_json())), key=lambda e: e.path)
    if errors:
        msgs = ", ".join([f"{'/'.join(map(str, e.path))}: {e.message}" for e in errors])
        raise ValueError(f"FRS schema validation failed: {msgs}")

    return frs


def _ensure_parent(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def assemble_stream(inp_path: str = "data/interim/future_sentences.jsonl", out_path: str = "data/processed/frs.jsonl") -> int:
    _ensure_parent(out_path)
    out_f = open(out_path, "w", encoding="utf-8")
    written = 0
    with open(inp_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sent = rec.get("sentence") or rec.get("text") or rec
            page_meta = rec.get("page_meta") or {}
            frs = sentences_to_frs(
                sent_record=rec if isinstance(rec, dict) else {"text": str(rec)},
                page_meta=page_meta,
            )
            out_f.write(frs.model_dump_json() + "\n")
            written += 1
    out_f.close()
    print(f"Wrote {written} FRS records -> {out_path}")
    return 0
