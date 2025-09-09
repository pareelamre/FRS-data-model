#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def norm_text(s: Optional[str]) -> str:
    if not s:
        return ""
    return " ".join(s.lower().split())


def load_cred_map(path: Optional[str]) -> Dict[str, float]:
    if not path or not os.path.exists(path):
        return {"unknown": 0.6}
    try:
        return json.load(open(path, "r", encoding="utf-8"))
    except Exception:
        return {"unknown": 0.6}


def domain_score(dom: Optional[str], cmap: Dict[str, float]) -> float:
    if not dom:
        return cmap.get("unknown", 0.6)
    dom = dom.lower()
    return cmap.get(dom, cmap.get("unknown", 0.6))


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            self.p[ra] = rb
        elif self.r[ra] > self.r[rb]:
            self.p[rb] = ra
        else:
            self.p[rb] = ra
            self.r[ra] += 1


def build_vectors(texts: List[str]) -> TfidfVectorizer:
    vec = TfidfVectorizer(min_df=2, max_df=0.9, ngram_range=(1, 2))
    vec.fit(texts)
    return vec


def main():
    ap = argparse.ArgumentParser(description="Graph-based grouping of FRS by event + rationale + conditions with weighted aggregation")
    ap.add_argument("--input", type=str, default="frs_dataset.json")
    ap.add_argument("--cred-map", type=str, default="domains_credibility.json")
    ap.add_argument("--out-groups", type=str, default="frs_groups_graph.json")
    ap.add_argument("--out-ranked", type=str, default="frs_groups_ranked.csv")
    # Similarity thresholds and weights
    ap.add_argument("--tau-event", type=float, default=0.70)
    ap.add_argument("--tau-rat", type=float, default=0.55)
    ap.add_argument("--tau-cond", type=float, default=0.50)
    ap.add_argument("--w-event", type=float, default=0.6)
    ap.add_argument("--w-rat", type=float, default=0.3)
    ap.add_argument("--w-cond", type=float, default=0.1)
    ap.add_argument("--tau-joint", type=float, default=0.65)
    # Aggregation weights
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--decay-lambda", type=float, default=0.002)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    frs = load_json(args.input)
    if args.limit is not None:
        frs = frs[: args.limit]
    n = len(frs)
    if n == 0:
        json.dump([], open(args.out_groups, "w", encoding="utf-8"))
        open(args.out_ranked, "w", encoding="utf-8").write("")
        print(json.dumps({"groups": 0, "ranked": 0}))
        return

    # Prepare texts
    ev = [norm_text(x.get("predicted_future_event")) for x in frs]
    ra = [norm_text(x.get("rationale")) for x in frs]
    co = [norm_text(x.get("conditions")) for x in frs]

    # Prefer precomputed embeddings if present alongside input
    emb_path = os.path.join(os.path.dirname(args.input) or ".", "frs_embeddings.json")
    use_embed = os.path.exists(emb_path)
    if use_embed:
        emb = json.load(open(emb_path, "r", encoding="utf-8"))
        E = np.array(emb.get("event"), dtype=np.float32)
        R = np.array(emb.get("rationale"), dtype=np.float32) if emb.get("rationale") is not None else None
        C = np.array(emb.get("conditions"), dtype=np.float32) if emb.get("conditions") is not None else None
        # Cosine similarity from normalized embeddings = dot product
        Se = np.clip(E @ E.T, -1.0, 1.0)
        Sr = np.clip(R @ R.T, -1.0, 1.0) if R is not None else np.zeros((n, n))
        Sc = np.clip(C @ C.T, -1.0, 1.0) if C is not None else np.zeros((n, n))
    else:
        # Fallback TF-IDF
        vec_e = build_vectors(ev)
        X_e = vec_e.transform(ev)
        vec_r = build_vectors([t for t in ra if t]) if any(ra) else None
        X_r = vec_r.transform(ra) if vec_r else None
        vec_c = build_vectors([t for t in co if t]) if any(co) else None
        X_c = vec_c.transform(co) if vec_c else None
        Se = cosine_similarity(X_e)
        Sr = cosine_similarity(X_r) if X_r is not None else np.zeros((n, n))
        Sc = cosine_similarity(X_c) if X_c is not None else np.zeros((n, n))

    # Build graph via DSU
    dsu = DSU(n)
    for i in range(n):
        for j in range(i + 1, n):
            se = Se[i, j]
            if se < args.tau_event:
                continue
            sr = Sr[i, j] if (use_embed and Sr is not None and ra[i] and ra[j]) or (not use_embed and 'X_r' in locals() and X_r is not None and ra[i] and ra[j]) else 0.0
            sc = Sc[i, j] if (use_embed and Sc is not None and co[i] and co[j]) or (not use_embed and 'X_c' in locals() and X_c is not None and co[i] and co[j]) else 0.0
            # Guards
            if sr == 0.0 and (ra[i] or ra[j]):
                pass  # allow if one missing; guard handled by joint threshold
            if se < args.tau_event:
                continue
            if (ra[i] and ra[j]) and sr < args.tau_rat:
                continue
            if (co[i] and co[j]) and sc < args.tau_cond:
                continue
            joint = args.w_event * se + args.w_rat * sr + args.w_cond * sc
            if joint >= args.tau_joint:
                dsu.union(i, j)

    # Collect clusters
    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        r = dsu.find(i)
        clusters.setdefault(r, []).append(i)

    # Scoring
    cmap = load_cred_map(args.cred_map)
    def modality_w(m: Optional[str]) -> float:
        if not m: return 0.8
        m = m.lower().strip()
        return {"will": 1.0, "likely": 0.9, "may": 0.7, "might": 0.6, "could": 0.6}.get(m, 0.8)

    def recency_w(ts: Optional[str]) -> float:
        if not ts: return 0.8
        try:
            from dateutil import parser as dtp
            dt = dtp.parse(ts)
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            days = max(0.0, (now - dt).days)
            return math.exp(-args.decay_lambda * days)
        except Exception:
            return 0.8

    groups_out: List[Dict[str, Any]] = []
    ranked_rows: List[str] = ["group_id,size,final_score,support,coh_event,coh_rationale"]
    gid = 1
    for root, idxs in clusters.items():
        # Coherence
        if len(idxs) > 1:
            Se_sub = Se[np.ix_(idxs, idxs)]
            mask = ~np.eye(len(idxs), dtype=bool)
            coh_e = float(Se_sub[mask].mean()) if mask.sum() > 0 else 1.0
            have_r = (use_embed and 'Sr' in locals() and Sr is not None) or (not use_embed and 'X_r' in locals() and X_r is not None)
            if have_r:
                Sr_sub = Sr[np.ix_(idxs, idxs)]
                coh_r = float(Sr_sub[mask].mean()) if mask.sum() > 0 else 1.0
            else:
                coh_r = 0.0
        else:
            coh_e, coh_r = 1.0, 0.0

        # Support
        support = 0.0
        members = []
        for i in idxs:
            dom = (frs[i].get("source_domain") or "unknown").lower()
            cred = domain_score(dom, cmap)
            modw = modality_w(frs[i].get("modality"))
            recw = recency_w(frs[i].get("timestamp"))
            wi = cred * modw * recw
            support += wi
            members.append({
                "i": i,
                "predicted_future_event": frs[i].get("predicted_future_event"),
                "rationale": frs[i].get("rationale"),
                "conditions": frs[i].get("conditions"),
                "timestamp": frs[i].get("timestamp"),
                "source_url": frs[i].get("source_url"),
                "source_domain": dom,
                "weight": wi,
            })
        final_score = args.alpha * support + args.beta * coh_e + args.gamma * coh_r
        # Exemplars: longest event and rationale
        exemplar_idx = max(idxs, key=lambda k: len((frs[k].get("predicted_future_event") or "")))
        rat_exemplar_idx = max(idxs, key=lambda k: len((frs[k].get("rationale") or "")))
        groups_out.append({
            "group_id": gid,
            "size": len(idxs),
            "final_score": final_score,
            "support": support,
            "coh_event": coh_e,
            "coh_rationale": coh_r,
            "event_exemplar": frs[exemplar_idx].get("predicted_future_event"),
            "rationale_exemplar": frs[rat_exemplar_idx].get("rationale"),
            "members": members,
        })
        ranked_rows.append(f"{gid},{len(idxs)},{final_score:.4f},{support:.4f},{coh_e:.4f},{coh_r:.4f}")
        gid += 1

    # Sort by final_score
    groups_out.sort(key=lambda g: g["final_score"], reverse=True)
    json.dump(groups_out, open(args.out_groups, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(args.out_ranked, "w", encoding="utf-8").write("\n".join(ranked_rows))
    print(json.dumps({"groups": len(groups_out), "ranked": len(groups_out), "out_groups": args.out_groups, "out_ranked": args.out_ranked}))


if __name__ == "__main__":
    main()
