#!/usr/bin/env bash
set -euo pipefail

START_DATE=${START_DATE:-"2025-01-20"}
END_DATE=${END_DATE:-"2025-09-30"}

mkdir -p logs data/raw/metaculus data/raw/pages data/interim data/processed

echo "[1/4] Pull Metaculus (${START_DATE}..${END_DATE})"
python scripts/pull_metaculus.py --start "$START_DATE" --end "$END_DATE" 2>&1 | tee logs/1_pull_metaculus.log

echo "[2/4] Fetch linked pages"
python scripts/fetch_context.py --metaculus-dir data/raw/metaculus --out-dir data/raw/pages 2>&1 | tee logs/2_fetch_context.log

echo "[3/4] Filter future sentences"
python scripts/filter_future.py --in data/raw/pages --out data/interim/future_sentences.jsonl 2>&1 | tee logs/3_filter_future.log

echo "[4/4] Build FRS records"
python scripts/build_frs.py --in data/interim/future_sentences.jsonl --out data/processed/frs.jsonl 2>&1 | tee logs/4_build_frs.log

echo "Done. Outputs in data/processed and logs/"

