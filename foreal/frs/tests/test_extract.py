from __future__ import annotations

from frs.nlp.extract import extract_frs_components


def test_modality_mapping():
    s = "The central bank will raise rates by 2026."
    comp = extract_frs_components(s, {})
    assert comp["modality"]["marker"] == "will"
    assert comp["modality"]["confidence"] >= 0.6


def test_conditions_and_rationale():
    s = "Inflation will fall if energy prices drop because demand weakens."
    comp = extract_frs_components(s, {})
    assert any("energy prices drop" in c["text"] for c in comp["conditions"])  # type: ignore
    assert "demand" in (comp["rationale"] or "")

