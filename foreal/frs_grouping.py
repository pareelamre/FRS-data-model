#!/usr/bin/env python3
"""
FRS Grouping
------------
Groups FRS entries by similarity of predicted event and rationale to reflect
support within the community. Uses RapidFuzz token-based similarity and a
simple union-find clustering with thresholding.

Output is a JSON with clusters, each containing:
- group_id, size, centroid_texts (event/rationale exemplar),
- members: indices and brief fields for inspection.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from rapidfuzz import fuzz
import joblib


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(fuzz.token_set_ratio(a, b))


@dataclass
class DSU:
    parent: List[int]
    rank: List[int]

    @classmethod
    def create(cls, n: int) -> "DSU":
        return cls(list(range(n)), [0] * n)

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def group_frs(items: List[Dict[str, Any]], event_thresh: float, rat_thresh: float, w_event: float, w_rat: float) -> List[Dict[str, Any]]:
    n = len(items)
    dsu = DSU.create(n)
    events = [norm(i.get("predicted_future_event") or "") for i in items]
    rats = [norm(i.get("rationale") or "") for i in items]

    for i in range(n):
        for j in range(i + 1, n):
            se = sim(events[i], events[j])
            sr = sim(rats[i], rats[j])
            # Weighted joint similarity
            joint = (w_event * se + w_rat * sr) / max(1e-9, (w_event + w_rat))
            # Require both signals to exceed respective thresholds (or missing rationale handled as 0)
            if se >= event_thresh and (sr >= rat_thresh or (not rats[i] and not rats[j])):
                dsu.union(i, j)

    # Collect clusters
    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        r = dsu.find(i)
        clusters.setdefault(r, []).append(i)

    out: List[Dict[str, Any]] = []
    gid = 1
    for root, idxs in clusters.items():
        # pick exemplar with longest event text
        exemplar_idx = max(idxs, key=lambda k: len(events[k])) if idxs else root
        exemplar_rat_idx = max(idxs, key=lambda k: len(rats[k])) if idxs else root
        out.append({
            "group_id": gid,
            "size": len(idxs),
            "event_exemplar": items[exemplar_idx].get("predicted_future_event"),
            "rationale_exemplar": items[exemplar_rat_idx].get("rationale"),
            "members": [
                {
                    "i": i,
                    "predicted_future_event": items[i].get("predicted_future_event"),
                    "rationale": items[i].get("rationale"),
                    "credibility": items[i].get("credibility"),
                    "timestamp": items[i].get("timestamp"),
                    "source_url": items[i].get("source_url"),
                    "question_id": items[i].get("question_id"),
                }
                for i in idxs
            ],
        })
        gid += 1

    # Sort clusters by size desc
    out.sort(key=lambda g: g["size"], reverse=True)
    return out


def pair_features(a_evt: str, b_evt: str, a_rat: str, b_rat: str) -> List[float]:
    se_set = fuzz.token_set_ratio(a_evt, b_evt)
    se_sort = fuzz.token_sort_ratio(a_evt, b_evt)
    se_part = fuzz.partial_ratio(a_evt, b_evt)
    sr_set = fuzz.token_set_ratio(a_rat, b_rat) if a_rat and b_rat else 0
    sr_sort = fuzz.token_sort_ratio(a_rat, b_rat) if a_rat and b_rat else 0
    sr_part = fuzz.partial_ratio(a_rat, b_rat) if a_rat and b_rat else 0
    le = len(a_evt.split()) + len(b_evt.split())
    lr = len(a_rat.split()) + len(b_rat.split())
    return [se_set, se_sort, se_part, sr_set, sr_sort, sr_part, le, lr]


def group_frs_with_model(items: List[Dict[str, Any]], model_path: str, prob_thresh: float = 0.5) -> List[Dict[str, Any]]:
    mdl = joblib.load(model_path)
    n = len(items)
    dsu = DSU.create(n)
    events = [norm(i.get("predicted_future_event") or "") for i in items]
    rats = [norm(i.get("rationale") or "") for i in items]

    for i in range(n):
        for j in range(i + 1, n):
            feats = [pair_features(events[i], events[j], rats[i], rats[j])]
            try:
                proba = float(mdl.predict_proba(feats)[0][1])
            except Exception:
                # Fallback to decision_function or predict
                try:
                    proba = float(mdl.decision_function(feats))
                    # Map to 0..1 roughly
                    proba = 1.0 / (1.0 + (2.71828 ** (-proba)))
                except Exception:
                    proba = 0.0
            if proba >= prob_thresh:
                dsu.union(i, j)

    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        r = dsu.find(i)
        clusters.setdefault(r, []).append(i)

    out: List[Dict[str, Any]] = []
    gid = 1
    for root, idxs in clusters.items():
        exemplar_idx = max(idxs, key=lambda k: len(events[k])) if idxs else root
        exemplar_rat_idx = max(idxs, key=lambda k: len(rats[k])) if idxs else root
        out.append({
            "group_id": gid,
            "size": len(idxs),
            "event_exemplar": items[exemplar_idx].get("predicted_future_event"),
            "rationale_exemplar": items[exemplar_rat_idx].get("rationale"),
            "members": [
                {
                    "i": i,
                    "predicted_future_event": items[i].get("predicted_future_event"),
                    "rationale": items[i].get("rationale"),
                    "credibility": items[i].get("credibility"),
                    "timestamp": items[i].get("timestamp"),
                    "source_url": items[i].get("source_url"),
                    "question_id": items[i].get("question_id"),
                }
                for i in idxs
            ],
        })
        gid += 1
    out.sort(key=lambda g: g["size"], reverse=True)
    return out


def main():
    p = argparse.ArgumentParser(description="Group FRS entries by event and rationale similarity")
    p.add_argument("--input", type=str, default="frs_dataset.json", help="Input FRS JSON")
    p.add_argument("--out", type=str, default="frs_groups.json", help="Output groups JSON")
    p.add_argument("--event-thresh", type=float, default=80.0, help="Min similarity for predicted events (0-100)")
    p.add_argument("--rat-thresh", type=float, default=60.0, help="Min similarity for rationales (0-100)")
    p.add_argument("--w-event", type=float, default=1.0, help="Weight for event similarity")
    p.add_argument("--w-rat", type=float, default=1.0, help="Weight for rationale similarity")
    p.add_argument("--model", type=str, default=None, help="Optional joblib model (LogReg) for pairwise grouping")
    p.add_argument("--prob-thresh", type=float, default=0.5, help="Pairwise probability threshold when using --model")
    args = p.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        items = json.load(f)

    if args.model:
        groups = group_frs_with_model(items, model_path=args.model, prob_thresh=args.prob_thresh)
    else:
        groups = group_frs(items, event_thresh=args.event_thresh, rat_thresh=args.rat_thresh, w_event=args.w_event, w_rat=args.w_rat)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
