import asyncio

from scripts import evaluate_rag


def test_end_to_end_eval_reports_sources_and_review_fields(monkeypatch):
    async def fake_answer_question(question, user_id, top_k, history):
        return {
            "answer": "The policy allows refunds within 30 days.",
            "sources": [
                {"source": "policy.pdf", "page": 2},
                {"source": "faq.pdf", "page": 1},
            ],
        }

    monkeypatch.setattr(evaluate_rag, "answer_question", fake_answer_question)
    report = asyncio.run(evaluate_rag.evaluate(
        [{
            "question": "What is the refund period?",
            "expected_answer": "30 days.",
            "expected_sources": ["policy.pdf"],
        }],
        user_id="user-a",
        top_k=3,
    ))

    assert report["source_hit_rate_at_k"] == 1.0
    assert report["source_mrr_at_k"] == 1.0
    row = report["results"][0]
    assert row["generated_answer"] == "The policy allows refunds within 30 days."
    assert row["human_review"]["faithfulness_1_to_5"] is None


def test_end_to_end_eval_rejects_missing_reference_answer():
    try:
        asyncio.run(evaluate_rag.evaluate(
            [{"question": "question", "expected_sources": ["file.pdf"]}],
            user_id="user-a",
            top_k=4,
        ))
        assert False, "missing expected answer should fail"
    except ValueError as exc:
        assert "expected_answer" in str(exc)
