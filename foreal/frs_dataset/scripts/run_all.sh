#!/usr/bin/env bash
set -euo pipefail

START_DATE=${START_DATE:-"2025-01-20"}
END_DATE=${END_DATE:-"2025-09-30"}

mkdir -p logs data/raw data/normalized data/interim data/processed data/release reports

echo "[1/10] Pull Metaculus (${START_DATE}..${END_DATE})"
python scripts/pull_metaculus.py --start "$START_DATE" --end "$END_DATE" --out data/raw/metaculus.jsonl 2>&1 | tee logs/01_pull_metaculus.log

echo "[2/10] Fetch related news"
python scripts/gather_news.py --in data/raw/metaculus.jsonl --articles-dir data/raw/articles 2>&1 | tee logs/02_gather_news.log

echo "[3/10] Normalize docs"
python scripts/normalize_docs.py --in data/raw/articles --out data/normalized/docs.jsonl 2>&1 | tee logs/03_normalize_docs.log

echo "[4/10] Cascade"
python scripts/run_cascade.py --docs data/normalized/docs.jsonl --out data/interim/candidates.jsonl 2>&1 | tee logs/04_cascade.log

echo "[5/10] Time normalize"
python scripts/normalize_time.py --in data/interim/candidates.jsonl --docs data/normalized/docs.jsonl --out data/interim/candidates_time.jsonl 2>&1 | tee logs/05_time_normalize.log

echo "[6/10] Postfilter"
python scripts/postfilter.py --in data/interim/candidates_time.jsonl --docs data/normalized/docs.jsonl --out data/interim/candidates_filtered.jsonl 2>&1 | tee logs/06_postfilter.log

echo "[7/10] Build FRS"
python scripts/build_frs.py --in data/interim/candidates_time.jsonl --docs data/normalized/docs.jsonl --out data/processed/frs.jsonl --schema schema/frs.schema.json 2>&1 | tee logs/07_build_frs.log

echo "[8/10] Dedup/cluster"
python scripts/qa_cluster.py --in data/processed/frs.jsonl --out data/processed/frs_dedup.jsonl --report reports/conflicts.csv 2>&1 | tee logs/08_dedup_cluster.log

echo "[9/10] Gates"
python scripts/gate.py --in data/processed/frs_dedup.jsonl --out data/release/frs_clean.jsonl --stats reports/gate_stats.json 2>&1 | tee logs/09_gates.log

echo "[10/10] Report"
python scripts/report.py --clean data/release/frs_clean.jsonl --orig data/processed/frs.jsonl --dedup data/processed/frs_dedup.jsonl --conflicts reports/conflicts.csv --gate-stats reports/gate_stats.json --out-dir reports --data-card DATA_CARD.md --window-start "$START_DATE" --window-end "$END_DATE" 2>&1 | tee logs/10_report.log

echo "Done. Release at data/release/frs_clean.jsonl"

