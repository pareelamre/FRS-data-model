POETRY ?= poetry

.PHONY: setup format lint test run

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
	$(POETRY) run python -m frs

