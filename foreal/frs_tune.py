#!/usr/bin/env python3
"""
FRS Pairwise Model Tuning (L2)
--------------------------------
Learns a pairwise classifier predicting whether two FRS entries belong to the
same group, using L2-regularized logistic regression and cross-validated
hyperparameter tuning over C.

Inputs:
- frs_dataset.json: extracted FRS entries
- optional frs_groups.json: grouping labels (uses group_id); otherwise, builds
  silver positives/negatives from similarity thresholds.

Outputs:
- frs_model.pkl: trained LogisticRegression model
- frs_model_meta.json: feature config and best hyperparameters

Usage:
  python frs_tune.py --frs frs_dataset.json --groups frs_groups.json \
    --out-model frs_model.pkl --out-meta frs_model_meta.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib


def norm(s: Optional[str]) -> str:
    return (s or "").lower().strip()


def pair_features(a_evt: str, b_evt: str, a_rat: str, b_rat: str) -> List[float]:
    # Event similarities
    se_set = fuzz.token_set_ratio(a_evt, b_evt)
    se_sort = fuzz.token_sort_ratio(a_evt, b_evt)
    se_part = fuzz.partial_ratio(a_evt, b_evt)
    # Rationale similarities
    sr_set = fuzz.token_set_ratio(a_rat, b_rat) if a_rat and b_rat else 0
    sr_sort = fuzz.token_sort_ratio(a_rat, b_rat) if a_rat and b_rat else 0
    sr_part = fuzz.partial_ratio(a_rat, b_rat) if a_rat and b_rat else 0
    # Length/coverage heuristics
    le = len(a_evt.split()) + len(b_evt.split())
    lr = len(a_rat.split()) + len(b_rat.split())
    return [se_set, se_sort, se_part, sr_set, sr_sort, sr_part, le, lr]


def build_pairs(items: List[Dict[str, Any]], groups: Optional[List[Dict[str, Any]]],
                max_pairs: int = 20000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rnd = random.Random(seed)
    n = len(items)
    texts_evt = [norm(i.get("predicted_future_event")) for i in items]
    texts_rat = [norm(i.get("rationale")) for i in items]

    label_by_pair: Dict[Tuple[int, int], int] = {}
    if groups:
        # Label pairs from provided groups
        for g in groups:
            idxs = [m["i"] for m in g.get("members", []) if isinstance(m, dict) and "i" in m]
            for i, j in itertools.combinations(sorted(set(idxs)), 2):
                label_by_pair[(i, j)] = 1
    else:
        # Silver labels: high-sim positives, low-sim negatives
        hi_e, hi_r = 90, 70
        lo_e, lo_r = 50, 30
        # Sample random pairs
        tries = 0
        while len(label_by_pair) < max_pairs and tries < max_pairs * 10:
            i, j = rnd.randrange(n), rnd.randrange(n)
            if i == j:
                continue
            a, b = min(i, j), max(i, j)
            if (a, b) in label_by_pair:
                continue
            se = fuzz.token_set_ratio(texts_evt[a], texts_evt[b])
            sr = fuzz.token_set_ratio(texts_rat[a], texts_rat[b]) if texts_rat[a] and texts_rat[b] else 0
            if se >= hi_e and sr >= hi_r:
                label_by_pair[(a, b)] = 1
            elif se <= lo_e and sr <= lo_r:
                label_by_pair[(a, b)] = 0
            tries += 1

    # Build feature matrix and labels
    X: List[List[float]] = []
    y: List[int] = []
    for (i, j), lbl in label_by_pair.items():
        X.append(pair_features(texts_evt[i], texts_evt[j], texts_rat[i], texts_rat[j]))
        y.append(lbl)
        if len(X) >= max_pairs:
            break
    return np.array(X, dtype=float), np.array(y, dtype=int)


def main():
    ap = argparse.ArgumentParser(description="Tune L2 Logistic Regression for FRS pair grouping")
    ap.add_argument("--frs", type=str, default="frs_dataset.json", help="FRS dataset path")
    ap.add_argument("--groups", type=str, default=None, help="Optional groups JSON for labels")
    ap.add_argument("--out-model", type=str, default="frs_model.pkl", help="Output model path")
    ap.add_argument("--out-meta", type=str, default="frs_model_meta.json", help="Output metadata JSON")
    ap.add_argument("--max-pairs", type=int, default=20000, help="Max training pairs")
    args = ap.parse_args()

    with open(args.frs, "r", encoding="utf-8") as f:
        frs = json.load(f)
    groups = None
    if args.groups:
        try:
            with open(args.groups, "r", encoding="utf-8") as f:
                groups = json.load(f)
        except Exception:
            groups = None

    X, y = build_pairs(frs, groups, max_pairs=args.max_pairs)
    if len(np.unique(y)) < 2:
        raise SystemExit("Insufficient class balance for training; need both positive and negative pairs.")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", solver="liblinear", max_iter=1000)),
    ])
    param_grid = {
        "clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(pipe, param_grid, scoring="f1", cv=cv, n_jobs=-1, verbose=0)
    gs.fit(X, y)

    best = gs.best_estimator_
    y_pred = best.predict(X)
    p, r, f1, _ = precision_recall_fscore_support(y, y_pred, average="binary")

    joblib.dump(best, args.out_model)
    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump({
            "best_params": gs.best_params_,
            "cv_best_score_f1": gs.best_score_,
            "train_precision": p,
            "train_recall": r,
            "train_f1": f1,
            "feature_names": [
                "se_set", "se_sort", "se_part", "sr_set", "sr_sort", "sr_part", "len_evt_sum", "len_rat_sum"
            ],
        }, f, indent=2)

    print(f"Best params: {gs.best_params_}, CV F1={gs.best_score_:.3f}, Train F1={f1:.3f}")


if __name__ == "__main__":
    main()

