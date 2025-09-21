from __future__ import annotations

import argparse
import glob
import json
import os
from typing import List, Optional, Set

from frs.io.fetch import fetch_urls


def _extract_urls_from_metaculus(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    urls: Set[str] = set()
    # Description HTML may contain links
    desc = obj.get("question", {}).get("description") or obj.get("description") or ""
    import re

    for m in re.finditer(r"https?://[^\s)\]]+", desc):
        urls.add(m.group(0).rstrip(').,;"'))
    return list(urls)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch linked pages from Metaculus JSON")
    p.add_argument("--metaculus-dir", default="data/raw/metaculus")
    p.add_argument("--out-dir", default="data/raw/pages")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    files = glob.glob(os.path.join(args.metaculus_dir, "*.json"))
    all_urls: Set[str] = set()
    for fp in files:
        for u in _extract_urls_from_metaculus(fp):
            all_urls.add(u)
    fetched = fetch_urls(sorted(all_urls), out_dir=args.out_dir)
    print(f"Fetched {len(fetched)} pages into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

