from __future__ import annotations

from frs.pipeline.assemble import sentences_to_frs


def test_end_to_end_three_sentences():
    sents = [
        {"text": "The company will launch a satellite by 2026.", "url": "https://example.com/a"},
        {"text": "GDP likely grows within 18 months.", "url": "https://example.com/b"},
        {"text": "The EU might adopt the regulation in 2027.", "url": "https://example.com/c"},
    ]
    out = [sentences_to_frs(s, {"title": "t"}) for s in sents]
    assert len(out) == 3
    assert all(r.predicted_event.summary for r in out)
    assert all(0.0 <= r.extraction_confidence <= 1.0 for r in out)

