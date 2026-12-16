from scripts import evaluate_retrieval


def test_evaluate_reports_hit_rate_and_mrr(monkeypatch):
    ranked = {
        "first question": [
            {"metadata": {"source": "other.pdf"}},
            {"metadata": {"source": "expected.pdf"}},
        ],
        "second question": [
            {"metadata": {"source": "expected.pdf"}},
        ],
    }

    monkeypatch.setattr(
        evaluate_retrieval,
        "search",
        lambda question, top_k, user_id: ranked[question],
    )

    report = evaluate_retrieval.evaluate(
        [
            {"question": "first question", "expected_sources": ["expected.pdf"]},
            {"question": "second question", "expected_sources": ["expected.pdf"]},
        ],
        user_id="user-a",
        top_k=3,
    )

    assert report["questions"] == 2
    assert report["hit_rate_at_k"] == 1.0
    assert report["mrr_at_k"] == 0.75
    assert report["results"][0]["retrieved_sources"] == ["other.pdf", "expected.pdf"]


def test_evaluate_rejects_missing_expected_sources():
    try:
        evaluate_retrieval.evaluate(
            [{"question": "question", "expected_sources": []}],
            user_id="user-a",
            top_k=4,
        )
        assert False, "empty expected sources should fail"
    except ValueError as exc:
        assert "expected_sources" in str(exc)
