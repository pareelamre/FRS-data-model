from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional
from uuid import uuid4

from dateutil import parser as dateparser
from jsonschema import Draft202012Validator
from urllib.parse import urlparse

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore

from frs.credibility import score_source
from frs.models import FRSRecord, Modality, PredictedAttributes, PredictedEvent, PredictedTime


def _iso(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    try:
        dt = dateparser.parse(s)
        return dt.isoformat().replace("+00:00", "Z")
    except Exception:
        return None


def _domain(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        return urlparse(url).netloc or None
    except Exception:
        return None


def _summarize_llm(client, model: str, question: str, article: Dict[str, Any]) -> str:
    system_prompt = "You summarize articles into concise, factual, question-focused blurbs (2-3 sentences). Avoid resolution leakage."
    content = article.get("content") or article.get("summary") or article.get("snippet") or ""
    user_prompt = (
        f"Question: {question}\n"
        f"Article title: {article.get('title','')}\n"
        f"Article URL: {article.get('url','')}\n"
        f"Article content or snippet:\n{content[:4000]}\n"
        "Summarize concisely for the question context."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.2,
        max_tokens=220,
    )
    return (resp.choices[0].message.content or "").strip()


def convert_line(row: Dict[str, Any], client=None, model: Optional[str] = None) -> Optional[Dict[str, Any]]:
    qid = row.get("id")
    question = row.get("question") or row.get("title")
    if not question or not qid:
        return None
    resolve_time = _iso(row.get("resolve_time"))
    publish_time = _iso(row.get("publish_time") or row.get("created_time"))
    source_url = f"https://www.metaculus.com/questions/{qid}/"
    source_title = question
    genre, cred = score_source(source_url)
    # Force forecast_platform
    genre = "forecast_platform"
    # Modality marker from question
    marker = "will" if str(question).lower().strip().startswith("will ") else "will"
    # Build record
    frs = FRSRecord(
        id=uuid4(),
        source_url=source_url,
        source_title=source_title,
        genre=genre,  # type: ignore[arg-type]
        source_credibility=cred,
        statement_timestamp=dateparser.parse(publish_time) if publish_time else dateparser.parse("1970-01-01T00:00:00Z"),
        predicted_event=PredictedEvent(summary=question, type="forecast", canonical_event=None),
        predicted_attributes=PredictedAttributes(
            actors=[],
            locations=[],
            outcome=None,
            consequences=[],
            time=PredictedTime(when=dateparser.parse(resolve_time) if resolve_time else None, horizon=None),
        ),
        modality=Modality(marker=marker, confidence=0.8),
        extraction_confidence=0.75,
        provenance=None,
    )
    # Inject ground truth if present
    ans = row.get("answer")
    if isinstance(ans, str) and ans in ("Yes", "No"):
        frs.ground_truth = ans
        frs.ground_truth_time = dateparser.parse(resolve_time) if resolve_time else None
    
    # Add evidence from articles
    arts = row.get("articles") or []
    ev_items = []
    for art in arts:
        ev = {
            "url": art.get("url"),
            "title": art.get("title"),
            "published": _iso(art.get("publish_date")),
            "source_domain": _domain(art.get("url")),
            "summary": art.get("summary_auto") or art.get("snippet"),
        }
        if client and OpenAI is not None:
            try:
                ev["summary_llm"] = _summarize_llm(client, model or "deepseek-r1", question, art)
            except Exception:
                ev["summary_llm"] = None
        ev_items.append(ev)
    frs.evidence = [FRSRecord.EvidenceItem(**e) for e in ev_items if e.get("url")]
    return json.loads(frs.model_dump_json())


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Convert Metaculus final JSONL to FRS JSONL (new schema)")
    p.add_argument("--in", dest="inp", required=True, help="Input JSONL (metaculus final with articles)")
    p.add_argument("--out", dest="out", default="data/processed/frs_from_metaculus.jsonl")
    p.add_argument("--api-key-file", dest="api_key_file")
    p.add_argument("--base-url", dest="base_url", default="https://llm.scads.ai/v1")
    p.add_argument("--model", dest="model", default="deepseek-r1")
    args = p.parse_args(argv)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    here = os.path.dirname(os.path.dirname(__file__))
    schema_path = os.path.join(here, "schema", "frs.schema.json")
    if not os.path.exists(schema_path):
        # when running via poetry in project root, schema is at ./schema/frs.schema.json
        schema_path = os.path.join(os.path.dirname(here), "schema", "frs.schema.json")
    schema = json.loads(open(schema_path, "r", encoding="utf-8").read())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    count = 0
    bad = 0
    client = None
    if args.api_key_file:
        try:
            key = open(args.api_key_file, "r", encoding="utf-8").read().strip()
            if OpenAI is not None:
                client = OpenAI(api_key=key, base_url=args.base_url)
        except Exception:
            client = None
    with open(args.out, "w", encoding="utf-8") as outf:
        for line in open(args.inp, "r", encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            rec = convert_line(row, client=client, model=args.model)
            if not rec:
                continue
            errs = list(validator.iter_errors(rec))
            if errs:
                bad += 1
                continue
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} FRS records -> {args.out} (skipped {bad} invalid)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
