# FRS: Forecast Record Schema Pipeline

[![Schema](https://img.shields.io/badge/schema-Draft%202020--12-blue)](schema/frs.schema.json)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](#quickstart)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen)](#validation--qa)

> Production‑ready pipeline to build, validate, and ship Forecast Record Schema (FRS) datasets from Metaculus questions and linked news coverage.

---

## Table of Contents
- [Overview](#overview)
- [Artifacts](#artifacts)
- [Quickstart](#quickstart)
- [Reproducibility](#reproducibility)
- [Pipeline](#pipeline)
- [Directory Tree](#directory-tree)
- [Configuration](#configuration)
- [Validation & QA](#validation--qa)
- [Data Model](#data-model)
- [Leakage & Ethics](#leakage--ethics)
- [Known Limitations](#known-limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Overview
- JSON Schema (Draft 2020‑12) + Pydantic models for FRS
- End‑to‑end pipeline: collect Metaculus → fetch pages → select future sentences → normalize time → assemble FRS → dedupe & QA → release
- Per‑record provenance (git commit, run timestamp, library versions, pipeline settings)

## Artifacts
- Resolved (readable): `data/processed/frs_resolved_readable.json`
- Resolved (JSONL): `data/processed/frs_resolved.jsonl`
- Full assembled (JSONL): `data/processed/frs.jsonl`
- Deduped cluster: `data/processed/frs_dedup.jsonl`
- Release: `data/release/frs_clean.jsonl`
- Reports: `reports/*.csv` and `DATA_CARD.md`

Window & Guard:
- Resolve_time window: 2025‑01‑20 to 2025‑09‑30 (UTC)
- Evidence leakage guard: article `published` ≤ `resolve_time − 5 days`

## Quickstart
```bash
# 1) Install
cd frs
poetry install

# 2) Pull Metaculus (windowed)
python scripts/pull_metaculus.py --start 2025-01-20 --end 2025-09-30

# 3) Fetch linked pages
python scripts/fetch_context.py --metaculus-dir data/raw/metaculus

# 4) Convert → Enrich → Split → Export (resolved readable)
poetry run python scripts/convert_metaculus_to_frs.py \
  --in data/outputs/metaculus_2025Q1Q3_final.jsonl \
  --out data/processed/frs_from_metaculus.jsonl

poetry run python scripts/enrich_frs.py \
  --in data/processed/frs_from_metaculus.jsonl \
  --out data/processed/frs_from_metaculus_enriched.jsonl

poetry run python scripts/split_frs.py \
  --in data/processed/frs_from_metaculus_enriched.jsonl \
  --out-resolved data/processed/frs_resolved.jsonl \
  --out-unresolved data/processed/frs_unresolved.jsonl

poetry run python scripts/export_readable.py \
  --in data/processed/frs_resolved.jsonl \
  --out data/processed/frs_resolved_readable.json

# One‑shot pipeline (Linux/macOS)
bash scripts/run_all.sh
```

## Reproducibility
- Deterministic seeds via `src/frs/util/provenance.py`
- Per‑record provenance: git commit, run timestamp, library versions, settings, input hashes
- Schema‑first validation (JSON Schema Draft 2020‑12 + Pydantic v2)

## Pipeline
1) Collect Metaculus (windowed)
2) Extract outbound links & fetch pages
3) (Optional) Future‑sentence filtering
4) Normalize time expressions (when/horizon)
5) Assemble FRS per question + evidence
6) Validate & dedupe (MinHash LSH)
7) QA & release

Key scripts (`scripts/`):
- `convert_metaculus_to_frs.py` – convert Metaculus final‑with‑articles JSONL → FRS
- `enrich_frs.py` – hydrate ground truths; fill evidence metadata; optional LLM summaries
- `split_frs.py` – produce resolved/unresolved subsets
- `export_readable.py` – nested, human‑readable export

## Directory Tree
```
frs/
  config/                 # domain weights/overrides
  data/                   # raw/interim/processed/release
  reports/                # QA CSVs, DOCX reports, Data Card
  schema/                 # FRS JSON Schema (Draft 2020‑12)
  scripts/                # CLI entrypoints for each pipeline stage
  src/frs/                # library code: io, nlp, credibility, provenance, models
```

## Configuration
- Domain overrides: `config/domain_weights.yaml`
- LLM (optional): set `OPENAI_API_KEY` / `OPENAI_BASE_URL` or `--api-key-file/--base-url`
- Window: pass `--start/--end` to pullers and `scripts/run_all.sh` via `START_DATE/END_DATE`

## Validation & QA
- JSON Schema + Pydantic on every record
- Leakage checks: evidence must predate resolution by ≥5 days
- QA CSVs: modality distribution, component coverage, stage contribution, conflict report

## Data Model (Readable)
- `source`: `{url, title, domain, credibility, timestamp}`
- `prediction`: `event`, `attributes{actors, locations, outcome, consequences, time{when, horizon}}`, `modality`, `conditions`, `rationale`, `ground_truth{answer, time}`
- `evidence[]`: `{url, title, published, source_domain, summary, summary_llm}`
- `extraction_confidence`, `method_tags`, `provenance`, optional `duplicate_of`

## Leakage & Ethics
- Hard guard: evidence publish date must be at least 5 days before resolution
- Respect source ToS/robots; scraping is best‑effort with polite headers, backoff, and minimal load

## Known Limitations
- Temporal parsing is ambiguous for vague phrasing
- Domain credibility is heuristic only
- Paywalls may reduce evidence completeness

## Contributing
- Format: `poetry run ruff format .`
- Lint: `poetry run ruff check .`
- Types: `poetry run mypy src`
- Tests: `poetry run pytest -q`

## License
See repository LICENSE (if applicable) or project notice.

