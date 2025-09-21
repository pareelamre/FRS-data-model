from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

from jsonschema import Draft202012Validator

from frs.models import FRSRecord, PredictedEvent, PredictedAttributes, PredictedTime, Modality


def test_schema_validates_sample(tmp_path):
    schema = json.loads(open("frs/schema/frs.schema.json", "r", encoding="utf-8").read())
    Draft202012Validator.check_schema(schema)
    v = Draft202012Validator(schema)

    rec = FRSRecord(
        id=uuid4(),
        source_url="https://www.metaculus.com/questions/123/",
        source_title="Sample",
        genre="forecast_platform",
        source_credibility=0.7,
        statement_timestamp=datetime.now(timezone.utc),
        predicted_event=PredictedEvent(summary="Will X happen by 2026?", type="forecast"),
        predicted_attributes=PredictedAttributes(
            actors=[], locations=[], outcome=None, consequences=[], time=PredictedTime()
        ),
        modality=Modality(marker="will", confidence=0.8),
        extraction_confidence=0.75,
        provenance={"git_rev": "abc"},
    )
    data = json.loads(rec.model_dump_json())
    errs = list(v.iter_errors(data))
    assert not errs

