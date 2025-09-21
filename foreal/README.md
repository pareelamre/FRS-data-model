Metaculus Resolved Binary Questions + News Dataset (2025-01-20 to 2025-09-30)

Overview
- Collects resolved binary Metaculus questions in the specified window.
- Augments each question with related Google News RSS articles published at least 5 days before resolve_time to prevent leakage.
- Scrapes full article text and appends a concise local (non‑LLM) summary as `summary_auto`.

Outputs
- Data folder: `data/`
- Default outputs:
  - `data/outputs/metaculus_2025Q1Q3.jsonl`
  - `data/outputs/metaculus_2025Q1Q3_news.jsonl`
  - `data/outputs/metaculus_2025Q1Q3_final.jsonl`

Install
1) Create/activate a Python 3.9+ environment
2) Install deps: `pip install -r requirements.txt`

Usage
- Collect Metaculus:
  `python -m src.collect_metaculus --start 2025-01-20 --end 2025-09-30 --out data/outputs/metaculus_2025Q1Q3.jsonl`
  
  If you already have a local dataset JSON/JSONL (e.g., `C:\Users\paree\Documents\Thesis\foreal\metaculus_after_jan20_2025.json`), you can skip the API and load from file:
  
  `python -m src.collect_metaculus --start 2025-01-20 --end 2025-09-30 --from-file "C:\Users\paree\Documents\Thesis\foreal\metaculus_after_jan20_2025.json" --out data/outputs/metaculus_2025Q1Q3.jsonl`

- Augment with news (scrapes full article text):
  `python -m src.augment_news --in data/outputs/metaculus_2025Q1Q3.jsonl --out data/outputs/metaculus_2025Q1Q3_news.jsonl`

- Summarize news locally (no LLM):
  `python -m src.summarize_news --in data/outputs/metaculus_2025Q1Q3_news.jsonl --out data/outputs/metaculus_2025Q1Q3_final.jsonl --max-sentences 3 --max-chars 600`

- Convert to FRS data model (JSONL):
  `python -m src.to_frs --in data/outputs/metaculus_2025Q1Q3_final.jsonl --out data/outputs/metaculus_2025Q1Q3_frs.jsonl`

Environment
- Network access is required for collection and augmentation (RSS + article pages).

Design Notes
- Robust pagination against Metaculus API using `next` links.
- Automatic retries with exponential backoff and 429/5xx handling.
- Rate-limit friendly requests (small sleeps between calls).
- Dedupes near-identical questions via normalized text and similarity threshold.
- Timestamps normalized to UTC ISO-8601 with `Z` suffix.
- News via Google News RSS; filters out any article published <5 days before resolve time.
- Article scraping: fetches article pages; extracts content via Trafilatura → Readability → BeautifulSoup fallback.
- Summarization: extractive keyword/position-based; no LLM usage.
- FRS model: maps question/resolve metadata to `predicted_future_event`, `predicted_attribute.date`, source fields, and packs news items under `evidence` with URLs, titles, publish dates, domains, and concise summaries.

Config Example
- See `configs/pipeline.example.yaml` for paths and parameters you can copy/edit.

Tests
- Run unit tests for date filters and leakage checks:
  `pytest`
