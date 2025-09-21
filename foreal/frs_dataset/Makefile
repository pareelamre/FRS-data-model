POETRY ?= poetry

.PHONY: setup format lint test run report

setup:
	$(POETRY) install

format:
	$(POETRY) run ruff format .
	$(POETRY) run ruff check --fix .

lint:
	$(POETRY) run ruff check .
	$(POETRY) run mypy src

test:
	$(POETRY) run pytest -q

run:
	$(POETRY) run python -m frs_dataset

report:
	@mkdir -p reports
	$(POETRY) run pytest -q --junitxml=reports/tests.xml || true
	$(POETRY) run ruff check --output-format=github . || true
	$(POETRY) run mypy src || true

.PHONY: collect build release reports all

collect:
	$(POETRY) run python scripts/pull_metaculus.py --start 2025-01-20 --end 2025-09-30 --out data/raw/metaculus.jsonl
	$(POETRY) run python scripts/gather_news.py --in data/raw/metaculus.jsonl --articles-dir data/raw/articles
	$(POETRY) run python scripts/normalize_docs.py --in data/raw/articles --out data/normalized/docs.jsonl

build:
	$(POETRY) run python scripts/run_cascade.py --docs data/normalized/docs.jsonl --out data/interim/candidates.jsonl
	$(POETRY) run python scripts/normalize_time.py --in data/interim/candidates.jsonl --docs data/normalized/docs.jsonl --out data/interim/candidates_time.jsonl
	$(POETRY) run python scripts/postfilter.py --in data/interim/candidates_time.jsonl --docs data/normalized/docs.jsonl --out data/interim/candidates_filtered.jsonl
	$(POETRY) run python scripts/build_frs.py --in data/interim/candidates_time.jsonl --docs data/normalized/docs.jsonl --out data/processed/frs.jsonl --schema schema/frs.schema.json
	$(POETRY) run python scripts/qa_cluster.py --in data/processed/frs.jsonl --out data/processed/frs_dedup.jsonl --report reports/conflicts.csv

release:
	@mkdir -p data/release
	$(POETRY) run python scripts/gate.py --in data/processed/frs_dedup.jsonl --out data/release/frs_clean.jsonl --stats reports/gate_stats.json

reports:
	$(POETRY) run python scripts/report.py --clean data/release/frs_clean.jsonl --orig data/processed/frs.jsonl --dedup data/processed/frs_dedup.jsonl --conflicts reports/conflicts.csv --gate-stats reports/gate_stats.json --out-dir reports --data-card DATA_CARD.md --window-start 2025-01-20 --window-end 2025-09-30

all: collect build release reports
