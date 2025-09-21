from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from uuid import uuid4

from jsonschema import Draft202012Validator

from .models import (
    FRSRecord,
    Modality,
    PredictedAttributes,
    PredictedEvent,
    PredictedTime,
    Provenance,
)


def validate_schema(schema_path: str) -> int:
    with open(schema_path, encoding="utf-8") as f:
        schema = json.load(f)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    # Build a toy record with the Pydantic models
    toy = FRSRecord(
        id=uuid4(),
        source_url="https://example.com/article",
        source_title="Example Title",
        genre="news",
        source_credibility=0.8,
        statement_timestamp=datetime.now(UTC),
        doc_published=datetime.now(UTC),
        predicted_event=PredictedEvent(summary="Will X happen by 2026?", type="forecast"),
        predicted_attributes=PredictedAttributes(
            actors=["Example Org"],
            locations=["Example City"],
            outcome=None,
            consequences=["impact on market"],
            time=PredictedTime(),
        ),
        conditions=[],
        rationale=None,
        modality=Modality(marker="will", confidence=0.8),
        extraction_confidence=0.75,
        method_tags=["rule_based", "timeparse"],
        provenance=Provenance(
            code_commit="deadbeef",
            input_hashes=["abc123"],
            component_versions={"extractor": "0.1.0"},
        ),
    )
    data = json.loads(toy.model_dump_json())
    errors = list(validator.iter_errors(data))
    if errors:
        for e in errors:
            path = "/".join([str(p) for p in e.path])
            print(f"Schema error at {path}: {e.message}")
        return 1
    print("Validation OK")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate FRS schema against a toy record")
    p.add_argument("schema", help="Path to Draft 2020-12 JSON Schema file")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return validate_schema(args.schema)


if __name__ == "__main__":
    raise SystemExit(main())
