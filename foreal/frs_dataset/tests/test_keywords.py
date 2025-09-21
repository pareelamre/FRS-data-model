from __future__ import annotations

from frs.extract.cascade import build_keyword_lexicons, keyword_scores


def test_keyword_log_odds_scoring():
    positives = [
        "The company will launch next year",
        "We plan to expand within two years",
        "Likely to approve by Q4 2026",
    ]
    negatives = [
        "The company was founded in 1999",
        "It did launch last year",
        "Results were announced last week",
    ]
    future_terms, past_terms = build_keyword_lexicons(positives, negatives, top_k=10)
    s_f, s_p, delta = keyword_scores("The firm will likely expand next year", future_terms, past_terms)
    assert delta >= 1.0

