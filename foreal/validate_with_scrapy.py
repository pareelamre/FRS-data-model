#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from typing import Any, Dict, List

import scrapy
from scrapy.crawler import CrawlerProcess


API_Q = "https://www.metaculus.com/api2/questions/{id}/"


def extract_qid(url: str) -> str | None:
    m = re.search(r"/questions/(\d+)/", url)
    return m.group(1) if m else None


def load_rows(path: str, limit: int | None = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader):
            rows.append(r)
            if limit is not None and (i + 1) >= limit:
                break
    return rows


def normalize_outcome(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "yes" if val else "no"
    s = str(val).strip().lower()
    if s in ("yes", "true", "1"):
        return "yes"
    if s in ("no", "false", "0"):
        return "no"
    return None


class MetaculusValidationSpider(scrapy.Spider):
    name = "metaculus_validation"

    custom_settings = {
        "USER_AGENT": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "LOG_LEVEL": "WARNING",
        "DOWNLOAD_TIMEOUT": 20,
        "CONCURRENT_REQUESTS": 8,
    }

    def __init__(self, input_csv: str, out_csv: str, limit: int | None = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_csv = input_csv
        self.out_csv = out_csv
        self.limit = int(limit) if limit else None
        self.rows = load_rows(self.input_csv, self.limit)
        self.results: List[Dict[str, Any]] = []

    def start_requests(self):
        for r in self.rows:
            url = r.get("source_url") or ""
            qid = extract_qid(url)
            if not qid:
                # no id; cannot validate
                out = dict(r)
                out.update({"resolved": "unknown", "true_outcome": "unknown", "correct": "NA"})
                self.results.append(out)
                continue
            api_url = API_Q.format(id=qid)
            yield scrapy.Request(api_url, callback=self.parse_api, meta={"row": r}, dont_filter=True)

    def parse_api(self, response: scrapy.http.Response):
        r = response.meta["row"]
        out = dict(r)
        try:
            data = json.loads(response.text)
            resolved = data.get("resolved")
            resolution = data.get("resolution")
            poss = data.get("possibilities") or {}
            qtype = (poss.get("type") or data.get("type") or "").lower()
            true_outcome = None
            # Prefer binary mapping when detectable
            if qtype in ("binary", "true_or_false", "yesno"):
                true_outcome = normalize_outcome(resolution)
            else:
                true_outcome = normalize_outcome(resolution)
            pred = (r.get("prediction") or "").strip().lower()
            if resolved is True and true_outcome in ("yes", "no") and pred in ("yes", "no"):
                correct = "1" if pred == true_outcome else "0"
            else:
                correct = "NA"
            out.update({
                "resolved": str(resolved),
                "true_outcome": true_outcome if true_outcome else "unknown",
                "correct": correct,
            })
        except Exception:
            out.update({"resolved": "unknown", "true_outcome": "unknown", "correct": "NA"})
        self.results.append(out)

    def closed(self, reason):
        if not self.results:
            return
        fields = list(self.results[0].keys())
        with open(self.out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in self.results:
                w.writerow(row)


def main():
    ap = argparse.ArgumentParser(description="Validate forecasting results using Scrapy against Metaculus API")
    ap.add_argument("--results-csv", type=str, required=True)
    ap.add_argument("--out-csv", type=str, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    process = CrawlerProcess()
    process.crawl(MetaculusValidationSpider, input_csv=args.results_csv, out_csv=args.out_csv, limit=args.limit)
    process.start()
    print(json.dumps({"validated": True, "out": args.out_csv}))


if __name__ == "__main__":
    main()

