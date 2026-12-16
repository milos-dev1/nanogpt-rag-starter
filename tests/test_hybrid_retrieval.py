from app.rag.hybrid import bm25_rank, reciprocal_rank_fusion, tokenize


def test_tokenize_normalizes_text():
    assert tokenize("Refunds: within 30 DAYS!") == ["refunds", "within", "30", "days"]


def test_bm25_finds_exact_keyword_match():
    documents = [
        {"id": "a", "text": "The refund window is thirty days.", "metadata": {}},
        {"id": "b", "text": "Shipping takes two business days.", "metadata": {}},
        {"id": "c", "text": "Warranty coverage for electronics.", "metadata": {}},
    ]

    ranked = bm25_rank("refund window", documents, limit=2)

    assert ranked[0]["id"] == "a"
    assert ranked[0]["lexical_score"] > 0
    assert len(ranked) == 1


def test_bm25_returns_empty_for_no_keyword_match():
    documents = [{"id": "a", "text": "Shipping information.", "metadata": {}}]
    assert bm25_rank("refund policy", documents, limit=5) == []


def test_reciprocal_rank_fusion_rewards_consensus():
    vector = [
        {"id": "a", "text": "A", "metadata": {}},
        {"id": "b", "text": "B", "metadata": {}},
    ]
    lexical = [
        {"id": "b", "text": "B", "metadata": {}, "lexical_score": 1.2},
        {"id": "c", "text": "C", "metadata": {}, "lexical_score": 0.8},
    ]

    fused = reciprocal_rank_fusion([vector, lexical], limit=3)

    assert fused[0]["id"] == "b"
    assert fused[0]["fusion_score"] > fused[1]["fusion_score"]
    assert {item["id"] for item in fused} == {"a", "b", "c"}
