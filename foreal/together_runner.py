#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict

import requests


# Allow a generic OpenAI-compatible base URL. Falls back to Together.
API_URL = os.getenv(
    "LLM_API_URL",
    os.getenv("TOGETHER_API_URL", "https://api.together.xyz/v1/chat/completions"),
)

def get_api_key() -> str | None:
    return os.getenv("LLM_API_KEY") or os.getenv("TOGETHER_API_KEY")


def run_prompt(api_key: str, model: str, prompt: str, timeout: int = 60) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    # Instruct the model to produce strict JSON only
    system = (
        "You are a helpful forecasting assistant. You must output only strict JSON with keys 'rationale' and 'confidence'."
    )
    user = prompt
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
    }
    r = requests.post(API_URL, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    # Together's response structure: choices[0].message.content
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def main():
    ap = argparse.ArgumentParser(description="Run forecasting prompts via Together API and save results JSONL")
    ap.add_argument("--prompts", type=str, default="forecasting_prompts.jsonl")
    ap.add_argument("--out", type=str, default="forecasting_results.jsonl")
    ap.add_argument("--model", type=str, required=True, help="Together model id (e.g., deepseek-ai/DeepSeek-V3)")
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument("--rate-delay", type=float, default=0.2, help="Delay between requests (seconds)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    api_key = get_api_key()
    if not api_key:
        raise SystemExit("Set LLM_API_KEY (or TOGETHER_API_KEY) in your environment.")

    count = 0
    ok = 0
    skipped = 0
    with open(args.prompts, "r", encoding="utf-8") as fp, open(args.out, "w", encoding="utf-8") as fo:
        for line in fp:
            if args.limit is not None and count >= args.limit:
                break
            count += 1
            rec = json.loads(line)
            prompt = rec["prompt"]
            try:
                result = run_prompt(api_key, args.model, prompt)
                conf = float(result.get("confidence", 0.0))
                # Always accept if in [0,1]; no minimum threshold
                if not (0.0 <= conf <= 1.0):
                    # Retry once with a reminder to output valid JSON
                    prompt2 = prompt + "\n\nReminder: Output must be valid JSON with keys 'prediction','rationale','confidence' and confidence ∈ [0,1]."
                    result = run_prompt(api_key, args.model, prompt2)
                    conf = float(result.get("confidence", 0.0))
                if 0.0 <= conf <= 1.0:
                    out = {
                        "source_url": rec.get("source_url"),
                        "question": rec.get("question"),
                        "resolve_date": rec.get("resolve_date"),
                        "timestamp": rec.get("timestamp"),
                        "prediction": result.get("prediction"),
                        "rationale": result.get("rationale"),
                        "confidence": conf,
                    }
                    fo.write(json.dumps(out, ensure_ascii=False) + "\n")
                    ok += 1
                else:
                    skipped += 1
            except Exception:
                skipped += 1
            time.sleep(args.rate_delay)

    print(json.dumps({"total": count, "saved": ok, "skipped": skipped, "out": args.out}))


if __name__ == "__main__":
    main()
