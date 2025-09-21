from __future__ import annotations

import argparse
import json
import os
from typing import Optional


def split(inp: str, out_resolved: str, out_unresolved: str) -> int:
    os.makedirs(os.path.dirname(out_resolved), exist_ok=True)
    os.makedirs(os.path.dirname(out_unresolved), exist_ok=True)
    n_res, n_unres = 0, 0
    with open(out_resolved, "w", encoding="utf-8") as fres, open(out_unresolved, "w", encoding="utf-8") as funres:
        for line in open(inp, "r", encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            gt = rec.get("ground_truth")
            if gt in ("Yes", "No"):
                fres.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_res += 1
            else:
                funres.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_unres += 1
    print(f"Resolved: {n_res} -> {out_resolved}; Unresolved: {n_unres} -> {out_unresolved}")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split FRS JSONL into resolved and unresolved sets")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out-resolved", required=True)
    p.add_argument("--out-unresolved", required=True)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return split(args.inp, args.out_resolved, args.out_unresolved)


if __name__ == "__main__":
    raise SystemExit(main())

