DATA CARD: FRS Dataset
======================

Overview
- This dataset contains forecast-related statements extracted from web articles using a four-stage cascade (regex time expressions, optional temporal taggers, keyword scoring, optional neural classifier), normalized and assembled into the FRS schema.

Reproducibility
- Code: commit pinned at build time in each record's provenance.code_commit
- Data pipeline:
  1) Pull Metaculus in-window (2025-01-20 to 2025-09-30)
  2) Fetch linked pages and normalize documents
  3) Cascade to select future-related sentences
  4) Time normalization and validity filters (future vs doc, leakage guard)
  5) Assemble FRS and validate against JSON Schema (Draft 2020-12)
  6) Deduplicate via MinHash LSH, report conflicts (time/stance)
  7) QA gates to produce release

Known Limitations
- Temporal resolution can be ambiguous (e.g., SUTime/HeidelTime not always available; fallback regex/dateparser may over/under-resolve).
- Sentence splitter is regex-based when spaCy not installed; may split poorly in edge cases.
- Credibility heuristics are domain-based and coarse.
- Deduplication via MinHash can over-merge very short or generic statements.
- Leakage guard relies on available resolution/publish times; missing values skip checks.

Date Window
- Target period: 2025-01-20 to 2025-09-30

Licensing & Use
- Ensure compliance with source site ToS and robots.txt.
- This dataset is provided as-is for research.
