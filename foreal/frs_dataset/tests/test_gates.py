from __future__ import annotations

from datetime import UTC, datetime

from frs.qa.gates import apply_gates


def _base_rec() -> dict:
    return {
        "source_url": "https://example.com/a",
        "source_title": "Example",
        "genre": "web",
        "source_credibility": 0.8,
        "statement_timestamp": datetime(2025, 1, 1, tzinfo=UTC).isoformat().replace("+00:00", "Z"),
        "predicted_event": {"summary": "The company will launch in 2026.", "type": "forecast"},
        "predicted_attributes": {"time": {"when": "2026-12-31T00:00:00Z", "horizon": None}},
        "modality": {"marker": "will", "confidence": 0.8},
    }


def test_gates_pass():
    rec = _base_rec()
    keep, reason = apply_gates(rec)
    assert keep is True
    assert reason is None


def test_low_cred_drops():
    rec = _base_rec()
    rec["source_credibility"] = 0.2
    keep, reason = apply_gates(rec, allow_low_cred=False)
    assert keep is False and reason == "low_credibility"


def test_no_time_kept_as_negative():
    rec = _base_rec()
    rec["predicted_attributes"]["time"] = {"when": None, "horizon": None}
    keep, reason = apply_gates(rec, keep_training_negatives=True)
    assert keep is True and reason == "kept_negative"


def test_not_future_vs_doc_drops():
    rec = _base_rec()
    rec["predicted_attributes"]["time"] = {"when": "2024-01-01T00:00:00Z", "horizon": None}
    keep, reason = apply_gates(rec, keep_training_negatives=False)
    assert keep is False and reason == "not_future_vs_doc"


def test_leakage_drops():
    rec = _base_rec()
    rec["ground_truth_time"] = "2025-06-01T00:00:00Z"
    rec["statement_timestamp"] = "2025-05-30T00:00:00Z"
    keep, reason = apply_gates(rec)
    assert keep is False and reason == "leakage"

