from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from dateutil import parser as dateparser
from jsonschema import Draft202012Validator

from frs.io.fetch import fetch_url
from frs.io.metaculus import fetch_question_by_id

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore


def _qid_from_url(url: str) -> Optional[int]:
    try:
        parts = urlparse(url).path.strip("/").split("/")
        if "questions" in parts:
            i = parts.index("questions")
            return int(parts[i + 1])
    except Exception:
        return None
    return None


def _summarize_llm(client, model: str, question: str, content: str, title: str, url: str) -> str:
    system_prompt = "You summarize articles into concise, factual, question-focused blurbs (2-3 sentences). Avoid resolution leakage."
    user_prompt = (
        f"Question: {question}\n"
        f"Article title: {title}\n"
        f"Article URL: {url}\n"
        f"Article content:\n{content[:4000]}\n"
        "Summarize concisely for the question context."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.2,
        max_tokens=220,
    )
    return (resp.choices[0].message.content or "").strip()


def enrich(inp: str, out: str, api_key_file: Optional[str], base_url: str, model: str) -> int:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    schema = json.loads(open(os.path.join(os.path.dirname(__file__), "..", "schema", "frs.schema.json")).read())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    client = None
    if api_key_file and OpenAI is not None:
        try:
            key = open(api_key_file, "r", encoding="utf-8").read().strip()
            client = OpenAI(api_key=key, base_url=base_url)
        except Exception:
            client = None

    done = 0
    with open(out, "w", encoding="utf-8") as outf:
        for line in open(inp, "r", encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            # Fill ground truth from Metaculus if missing
            if not rec.get("ground_truth"):
                qid = _qid_from_url(rec.get("source_url", ""))
                if qid:
                    try:
                        obj = fetch_question_by_id(qid)
                        q = obj.get("question", {})
                        res = q.get("resolution")
                        if isinstance(res, bool):
                            rec["ground_truth"] = "Yes" if res else "No"
                        elif isinstance(res, str):
                            rec["ground_truth"] = "Yes" if res.lower() in ("yes", "true", "1") else ("No" if res.lower() in ("no", "false", "0") else None)
                        rt = q.get("actual_resolve_time") or obj.get("actual_resolve_time")
                        if rt:
                            try:
                                rec["ground_truth_time"] = dateparser.parse(rt).isoformat().replace("+00:00", "Z")
                            except Exception:
                                pass
                    except Exception:
                        pass

            # Fill evidence nulls by fetching pages
            ev = rec.get("evidence") or []
            new_ev = []
            for item in ev:
                changed = False
                url = item.get("url")
                if not url:
                    continue
                if any(item.get(k) is None for k in ("title", "published", "summary")):
                    try:
                        page = fetch_url(url)
                        if item.get("title") is None and page.get("title"):
                            item["title"] = page.get("title")
                            changed = True
                        if item.get("published") is None and page.get("published"):
                            try:
                                item["published"] = dateparser.parse(page.get("published")).isoformat().replace("+00:00", "Z")
                            except Exception:
                                pass
                        if item.get("summary") is None and page.get("text"):
                            txt = page.get("text")
                            # crude summary: first 2 sentences up to 500 chars
                            import re

                            sents = re.split(r"(?<=[.!?])\s+", txt)
                            item["summary"] = (" ".join(sents[:2]))[:500]
                            changed = True
                        # LLM summary if desired and missing
                        if client and item.get("summary_llm") is None and page.get("text"):
                            try:
                                item["summary_llm"] = _summarize_llm(client, model, rec.get("predicted_event", {}).get("summary", ""), page.get("text"), item.get("title") or "", url)
                            except Exception:
                                pass
                    except Exception:
                        pass
                new_ev.append(item)
            rec["evidence"] = new_ev

            # Validate
            errs = list(validator.iter_errors(rec))
            if errs:
                # If validation fails after enrichment, skip writing
                continue
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
    print(f"Enriched {done} records -> {out}")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Enrich FRS records with ground truth and evidence details")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", required=True)
    p.add_argument("--api-key-file")
    p.add_argument("--base-url", default="https://llm.scads.ai/v1")
    p.add_argument("--model", default="deepseek-r1")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return enrich(args.inp, args.out, args.api_key_file, args.base_url, args.model)


if __name__ == "__main__":
    raise SystemExit(main())

