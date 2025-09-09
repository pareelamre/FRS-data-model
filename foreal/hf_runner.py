#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, Iterable, Optional


def iter_jsonl(path: str, limit: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            yield rec
            n += 1
            if limit is not None and n >= limit:
                break


def extract_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        snippet = m.group(0)
        try:
            return json.loads(snippet)
        except Exception:
            pass
    return {}


def main():
    ap = argparse.ArgumentParser(
        description="Run forecasting prompts with a Transformers chat model and save JSONL results"
    )
    ap.add_argument("--prompts", type=str, default="forecasting_prompts.jsonl")
    ap.add_argument("--out", type=str, default="forecasting_results.jsonl")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device-map", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default=None)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--offload-folder", type=str, default=None, help="Folder path for Accelerate disk offload")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    model_kwargs: Dict[str, Any] = {"device_map": args.device_map}
    if args.dtype:
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if args.dtype in dtype_map:
            model_kwargs["torch_dtype"] = dtype_map[args.dtype]
    if args.load_in_8bit:
        model_kwargs["load_in_8bit"] = True
    if args.load_in_4bit:
        model_kwargs["load_in_4bit"] = True

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if args.device_map == "auto" and args.offload_folder:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            offload_folder=args.offload_folder,
            **model_kwargs,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            trust_remote_code=True,
            **model_kwargs,
        )

    system_msg = (
        "You are a helpful forecasting assistant."
        " Respond ONLY with strict JSON: {\"prediction\": \"yes|no\", \"rationale\": string, \"confidence\": number in [0,1]}"
    )

    saved = 0
    total = 0
    with open(args.out, "w", encoding="utf-8") as fo:
        for rec in iter_jsonl(args.prompts, args.limit):
            total += 1
            user_prompt = rec.get("prompt") or rec.get("question") or ""
            if not user_prompt:
                continue
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_prompt},
            ]
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    do_sample=True if args.temperature and args.temperature > 0 else False,
                )
            gen_ids = outputs[0][inputs.shape[-1]:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)

            data = extract_json(text)
            if not data:
                data = {"prediction": None, "rationale": text.strip()[:1000], "confidence": 0.0}

            pred = data.get("prediction")
            if isinstance(pred, str):
                pred = pred.strip().lower()
                if pred not in ("yes", "no"):
                    pred = None
            try:
                conf = float(data.get("confidence", 0.0))
            except Exception:
                conf = 0.0
            if not (0.0 <= conf <= 1.0):
                conf = 0.0

            out = {
                "source_url": rec.get("source_url"),
                "question": rec.get("question"),
                "resolve_date": rec.get("resolve_date"),
                "timestamp": rec.get("timestamp"),
                "prediction": pred,
                "rationale": data.get("rationale") or "",
                "confidence": conf,
            }
            fo.write(json.dumps(out, ensure_ascii=False) + "\n")
            saved += 1

    print(json.dumps({"total": total, "saved": saved, "out": args.out}))


if __name__ == "__main__":
    main()
