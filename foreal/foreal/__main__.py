import typer


import os
import json
from foreal.scrape.metaculus import fetch_metaculus_binary_resolved

# For validation
from foreal.utils.schema import Question
from pydantic import ValidationError



app = typer.Typer(help="Forecasting pipeline CLI.")
scrape_app = typer.Typer(help="Scrape data from Metaculus and other sources.")

@scrape_app.command()
def build_2024(
    out: str = typer.Option("data/metaculus_2024.json", help="Output JSON file path."),
    max_articles: int = typer.Option(5, help="Max news articles per question."),
    min_articles: int = typer.Option(3, help="Min news articles per question."),
    leakage_days: int = typer.Option(5, help="Leakage guard days before resolve_time."),
    domains_allow: str = typer.Option(None, help="Comma-separated allowed domains."),
    domains_block: str = typer.Option(None, help="Comma-separated blocked domains.")
):
    """Build a 2024-only Metaculus dataset with news enrichment."""
    from foreal.scrape.build_2024 import main as build_main
    allow = domains_allow.split(",") if domains_allow else None
    block = domains_block.split(",") if domains_block else None
    build_main(out, max_articles=max_articles, min_articles=min_articles, leakage_days=leakage_days, domains_allow=allow, domains_block=block)

@scrape_app.command()
def metaculus(
    n: int = typer.Option(666, help="Number of records to collect."),
    out: str = typer.Option("data/metaculus_resolved_binary_666.json", help="Output JSON file path."),
    page_size: int = typer.Option(100, help="API page size."),
    token: str = typer.Option(None, help="Metaculus API token (or set METACULUS_TOKEN env var)")
):
    """Scrape resolved binary questions from Metaculus."""
    token = token or os.getenv("METACULUS_TOKEN")
    results = fetch_metaculus_binary_resolved(n=n, page_size=page_size, token=token)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # Save JSON
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    # Save JSONL
    jsonl_path = out[:-5] + ".jsonl" if out.endswith(".json") else out + ".jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    typer.echo(f"Saved {len(results)} items to\n  {out}\n  {jsonl_path}")

app.add_typer(scrape_app, name="scrape")

@app.command()
def enrich():
    """Enrich scraped data."""
    typer.echo("[enrich] Not implemented yet.")

@app.command()
def summarize():
    """Summarize enriched data."""
    typer.echo("[summarize] Not implemented yet.")

@app.command()
def forecast():
    """Forecast outcomes."""
    typer.echo("[forecast] Not implemented yet.")

@app.command()
def score():
    """Score forecasts."""
    typer.echo("[score] Not implemented yet.")


@app.command()
def validate(path: str):
    """Validate a dataset file against the Question schema."""
    import sys
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    errors = []
    for i, item in enumerate(data):
        try:
            Question(**item)
        except ValidationError as e:
            errors.append((i, e))
    if errors:
        for idx, err in errors:
            typer.echo(f"Error at index {idx}: {err}")
        raise typer.Exit(code=1)
    typer.echo(f"OK ({len(data)})")

if __name__ == "__main__":
    app()
