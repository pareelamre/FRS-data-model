from __future__ import annotations

import json
from datetime import UTC, datetime
from tempfile import NamedTemporaryFile

from jsonschema import Draft202012Validator

from frs.assemble.build import assemble_record


def test_e2e_smoke_three_docs(tmp_path):
    # three minimal docs and candidate records
    docs = [
        {"doc_id": "d1", "url": "https://example.com/a", "title": "A", "publish_date": "2025-02-01T00:00:00Z", "text": ""},
        {"doc_id": "d2", "url": "https://example.com/b", "title": "B", "publish_date": "2025-03-01T00:00:00Z", "text": ""},
        {"doc_id": "d3", "url": "https://example.com/c", "title": "C", "publish_date": "2025-04-01T00:00:00Z", "text": ""},
    ]
    cands = [
        {"doc_id": "d1", "source_url": "https://example.com/a", "sentence": "The firm will expand by Q4 2026.", "stage": 3, "scores": {"delta": 2.0}, "when": "2026-12-31T00:00:00Z", "horizon": None},
        {"doc_id": "d2", "source_url": "https://example.com/b", "sentence": "We might launch within 18 months.", "stage": 3, "scores": {"delta": 1.2}, "when": None, "horizon": "P18M"},
        {"doc_id": "d3", "source_url": "https://example.com/c", "sentence": "Likely approve in 2027.", "stage": 3, "scores": {"delta": 1.0}, "when": "2027-12-31T00:00:00Z", "horizon": None},
    ]
    doc_map = {d["doc_id"]: d for d in docs}
    schema = json.load(open("schema/frs.schema.json", "r", encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for c in cands:
        rec = assemble_record(c, doc_map[c["doc_id"]], settings={"test": True})
        assert rec is not None
        errs = list(validator.iter_errors(rec))
        assert not errs
