# foreal

Forecasting pipeline for Metaculus and related data.

## Features
- Scraping, enrichment, summarization, forecasting, scoring
- Modular pipeline
- CLI via Typer

## Setup

```sh
pip install -e .
```

## Usage

```sh
python -m foreal --help
```

## News Scraper

Standalone helper to build a dataset similar to your reference file by pulling Metaculus question details and related articles via GNews, then scraping article text.

```sh
# Ensure dependencies installed (requests, newspaper3k, python-dotenv optional)
python new_scraper.py --questions questions.json --out questions_for_predicting.json --max-articles 5

# Or pass API key explicitly
python new_scraper.py --questions questions.json --out questions_for_predicting.json --gnews-key YOUR_KEY

# Fetch latest Metaculus questions automatically; keep only those with >=3 articles; stop at 666
python new_scraper.py --metaculus-latest 1500 --target-count 666 --min-articles 3 \
  --out questions_for_predicting.json --gnews-key YOUR_KEY
```

`questions.json` format:

```json
[
  {"id": 22050, "query": "Will the cherry blossoms reach full bloom in Tokyo?"}
]
```

Environment variables:
- `GNEWS_API_KEY`: API key for GNews (can be loaded from `.env` if `python-dotenv` is installed)

Notes:
- Output schema matches the reference file with fields like `description_text`, `resolution_criteria_text`, `gnews_query`, and `news_articles[*].summary` plus a `summary_llm` placeholder.
- The script uses retries/timeouts and a small delay between article scrapes to be polite.
- Use `--min-articles` to enforce a minimum per-question and `--target-count` to reach a desired dataset size when auto-fetching questions.

## FRS Extraction

Produce a dataset of Future-Referencing Statements (FRS) from scraped articles in the format shown in your example table (predicted event, attributes, genre, credibility, conditions, rationale, modality, timestamp).

```sh
python frs_extractor.py --input questions_for_predicting.json --out frs_dataset.json --per-article 1 --min-articles 3
```

Output fields:
- predicted_future_event, predicted_attribute, genre, credibility, conditions, rationale, modality, timestamp
- provenance: question_id, question, source_url, source_title
