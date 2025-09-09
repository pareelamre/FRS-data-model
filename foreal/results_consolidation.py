#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import seaborn as sns


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def write_csv(rows: List[Dict[str, Any]], path: str):
    fields = ["source_url", "question", "resolve_date", "timestamp", "prediction", "rationale", "confidence"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def plot_confidence_hist(rows: List[Dict[str, Any]], out_png: str):
    vals = [float(r.get("confidence", 0.0)) for r in rows if r.get("confidence") is not None]
    sns.set(style="whitegrid")
    plt.figure(figsize=(5.5, 3.0))
    sns.histplot(vals, bins=[i/20 for i in range(0, 21)], color="#4C72B0")
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.title("Forecast Confidence Distribution")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Consolidate forecasting results JSONL into CSV + summary + confidence plot")
    ap.add_argument("--results", type=str, default="forecasting_results.jsonl")
    ap.add_argument("--out-csv", type=str, default="forecasting_results.csv")
    ap.add_argument("--out-summary", type=str, default="forecasting_results_summary.json")
    ap.add_argument("--out-plot", type=str, default="figs/confidence_hist.png")
    args = ap.parse_args()

    rows = read_jsonl(args.results)
    write_csv(rows, args.out_csv)
    # Summary stats
    n = len(rows)
    confs = [float(r.get("confidence", 0.0)) for r in rows if r.get("confidence") is not None]
    avg = sum(confs)/len(confs) if confs else 0.0
    over_08 = sum(1 for c in confs if c >= 0.8)
    over_09 = sum(1 for c in confs if c >= 0.9)
    summary = {"count": n, "avg_confidence": avg, "ge_0.8": over_08, "ge_0.9": over_09}
    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    # Plot
    plot_confidence_hist(rows, args.out_plot)
    print(json.dumps({"rows": n, "csv": args.out_csv, "summary": args.out_summary, "plot": args.out_plot}))


if __name__ == "__main__":
    main()
