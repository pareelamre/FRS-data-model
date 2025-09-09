#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def norm(s: Optional[str]) -> str:
    if not s:
        return ""
    return " ".join(s.lower().split())


def main():
    ap = argparse.ArgumentParser(description="Compute sentence-transformer embeddings for FRS fields (event/rationale/conditions)")
    ap.add_argument("--input", type=str, default="frs_dataset.json")
    ap.add_argument("--out", type=str, default="frs_embeddings.json")
    ap.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise SystemExit(f"sentence-transformers not installed: {e}")

    frs = load_json(args.input)
    if args.limit is not None:
        frs = frs[: args.limit]

    model = SentenceTransformer(args.model)

    events = [norm(x.get("predicted_future_event")) for x in frs]
    rats = [norm(x.get("rationale")) for x in frs]
    conds = [norm(x.get("conditions")) for x in frs]

    E = model.encode(events, show_progress_bar=True, normalize_embeddings=True)
    R = model.encode(rats, show_progress_bar=True, normalize_embeddings=True) if any(rats) else None
    C = model.encode(conds, show_progress_bar=True, normalize_embeddings=True) if any(conds) else None

    out: Dict[str, Any] = {
        "model": args.model,
        "event": E.tolist(),
        "rationale": (R.tolist() if R is not None else None),
        "conditions": (C.tolist() if C is not None else None),
    }
    save_json(out, args.out)
    print(json.dumps({"count": len(frs), "out": args.out, "dims": len(E[0])}))


if __name__ == "__main__":
    main()

