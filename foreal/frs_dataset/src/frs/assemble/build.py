from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from typing import Any, Dict, Optional, Tuple
from uuid import uuid4

from jsonschema import Draft202012Validator

from frs.credibility import score_source
from frs.models import FRSRecord, Modality, PredictedAttributes, PredictedEvent, PredictedTime, Provenance
from frs.util.provenance import build_provenance, hash_text, seed_everything
from frs.nlp.patterns import extract_components


def _load_schema(path: str) -> Draft202012Validator:
    with open(path, encoding="utf-8") as f:
        schema = json.load(f)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _concise_rewrite(sentence: str) -> str:
    s = sentence.strip()
    # Remove leading attribution phrases
    import re

    s = re.sub(r"^(according to|report(?:s|ed) that|analysts (?:say|expect) that)\s+", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s)
    return s[:500]


def _doc_map(path: str) -> Dict[str, Dict[str, Any]]:
    m: Dict[str, Dict[str, Any]] = {}
    for line in open(path, "r", encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        did = obj.get("doc_id")
        if did:
            m[did] = obj
    return m


def _stage_conf(stage: int, scores: Dict[str, Any]) -> float:
    if stage == 1:
        return 0.9
    if stage == 2:
        return 0.85
    if stage == 3:
        # scale by keyword delta if available
        delta = float(scores.get("delta", 1.0)) if isinstance(scores, dict) else 1.0
        return min(0.9, 0.6 + min(delta, 2.0) * 0.1)
    if stage == 4:
        return float(scores.get("clf", 0.6)) if isinstance(scores, dict) else 0.6
    return 0.5


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def assemble_record(cand: Dict[str, Any], doc: Dict[str, Any], settings: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    sentence = cand.get("sentence") or ""
    url = cand.get("source_url") or doc.get("url")
    if not url:
        return None
    # Extract components
    comps = extract_components(sentence, doc.get("text") or "")
    modality = comps.get("modality", {"marker": "will", "confidence": 0.6})
    conditions = comps.get("conditions", [])
    rationale = comps.get("rationale")
    actors = comps.get("actors", [])
    locations = comps.get("locations", [])

    # Time fields from cand (already normalized)
    when = cand.get("when")
    horizon = cand.get("horizon")

    # Credibility + genre
    genre, cred = score_source(url)

    # Titles and timestamps
    source_title = doc.get("title") or _concise_rewrite(sentence)
    doc_published = doc.get("publish_date")
    statement_timestamp = doc_published or datetime.now(UTC).isoformat().replace("+00:00", "Z")

    # Confidence aggregation
    stage = int(cand.get("stage") or 0)
    scores = cand.get("scores") or {}
    stage_c = _stage_conf(stage, scores)
    mod_c = float(modality.get("confidence") or 0.6)
    time_c = 1.0 if (when or horizon) else 0.4
    clf_c = float(scores.get("clf", 0.5)) if isinstance(scores, dict) else 0.5
    extraction_confidence = _clip01((stage_c + mod_c + time_c + clf_c) / 4.0)

    # Build Pydantic model
    frs = FRSRecord(
        id=uuid4(),
        source_url=url,
        source_title=source_title,
        genre=genre,  # type: ignore[arg-type]
        source_credibility=cred,
        statement_timestamp=statement_timestamp,  # type: ignore[arg-type]
        doc_published=doc_published,  # type: ignore[arg-type]
        predicted_event=PredictedEvent(summary=_concise_rewrite(sentence), type="forecast", canonical_event=None),
        predicted_attributes=PredictedAttributes(
            actors=actors,
            locations=locations,
            outcome=None,
            consequences=[],
            time=PredictedTime(when=when, horizon=horizon),  # type: ignore[arg-type]
        ),
        conditions=conditions,
        rationale=rationale,
        modality=Modality(marker=modality.get("marker", "will"), confidence=modality.get("confidence")),  # type: ignore[arg-type]
        extraction_confidence=extraction_confidence,
        method_tags=[f"cascade_stage:{stage}"],
        provenance=Provenance(**build_provenance(
            components={"sentence": sentence, "stage": stage, "scores": scores},
            params={"builder": "v0.1"},
            input_hashes=[hash_text(sentence)],
            settings=settings or {},
        )),
    )
    return json.loads(frs.model_dump_json())


def build(inp_path: str, docs_path: str, out_path: str, schema_path: str, settings: Optional[Dict[str, Any]] = None, seed: int = 1337) -> Tuple[int, int]:
    seed_everything(seed)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    validator = _load_schema(schema_path)
    doc_map = _doc_map(docs_path)
    kept = 0
    total = 0
    with open(out_path, "w", encoding="utf-8") as outf:
        for line in open(inp_path, "r", encoding="utf-8"):
            if not line.strip():
                continue
            total += 1
            cand = json.loads(line)
            doc = doc_map.get(cand.get("doc_id"), {})
            rec = assemble_record(cand, doc, settings=settings)
            if not rec:
                continue
            errs = list(validator.iter_errors(rec))
            if errs:
                continue
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    return kept, total
