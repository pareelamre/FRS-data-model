from __future__ import annotations

from frs.nlp.patterns import extract_components


def test_modality_and_percent_override():
    s = "The central bank will raise rates by 2026 (70%)."
    comp = extract_components(s)
    assert comp["modality"]["marker"] in {"will", "likely"}
    assert comp["modality"]["confidence"] >= 0.7


def test_conditions_and_rationale():
    s = "Inflation will fall if energy prices drop because demand weakens."
    comp = extract_components(s)
    conds = comp["conditions"]
    assert any("energy prices drop" in c["text"] for c in conds)
    assert comp["rationale"] and "demand" in comp["rationale"].lower()

