from app.rag import retriever


class FakeCollection:
    def __init__(self):
        self.added = None
        self.query_args = None
        self.get_args = []
        self.deleted = None

    def count(self):
        return 3

    def add(self, **kwargs):
        self.added = kwargs

    def query(self, **kwargs):
        self.query_args = kwargs
        return {
            "ids": [["chunk-1"]],
            "documents": [["private passage"]],
            "metadatas": [[{"source": "private.txt", "user_id": "user-a"}]],
            "distances": [[0.1]],
        }

    def get(self, **kwargs):
        self.get_args.append(kwargs)
        if kwargs.get("include") == ["metadatas"]:
            return {
                "ids": ["chunk-1"],
                "metadatas": [{"source": "private.txt", "user_id": "user-a"}],
            }
        if kwargs.get("include") == ["documents", "metadatas"]:
            return {
                "ids": ["chunk-1"],
                "documents": ["private passage"],
                "metadatas": [{"source": "private.txt", "user_id": "user-a"}],
            }
        return {"ids": ["chunk-1"]}

    def delete(self, ids):
        self.deleted = ids


def test_add_records_tags_owner(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "embed_texts", lambda texts: [[0.0, 1.0] for _ in texts])

    count = retriever.add_records(
        [{"text": "private passage", "metadata": {"source": "private.txt"}}],
        "user-a",
    )

    assert count == 1
    assert collection.added["metadatas"][0]["user_id"] == "user-a"


def test_search_and_document_operations_are_user_scoped(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "embed_query", lambda query: [0.0, 1.0])

    results = retriever.search("question", user_id="user-a")
    assert results[0]["text"] == "private passage"
    assert collection.query_args["where"] == {"user_id": "user-a"}
    assert collection.get_args[0]["where"] == {"user_id": "user-a"}

    assert retriever.list_sources("user-a") == ["private.txt"]
    assert collection.get_args[-1]["where"] == {"user_id": "user-a"}

    assert retriever.delete_source("private.txt", "user-a") == 1
    assert collection.get_args[-1]["where"] == {
        "$and": [{"source": "private.txt"}, {"user_id": "user-a"}]
    }
    assert collection.deleted == ["chunk-1"]


def test_search_requires_user_scope():
    try:
        retriever.search("question")
        assert False, "unscoped search should fail"
    except ValueError as exc:
        assert "user scope" in str(exc)



def test_hybrid_search_reads_only_the_current_users_lexical_corpus(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "embed_query", lambda query: [0.0, 1.0])

    retriever.search("private passage", user_id="user-a")

    assert collection.query_args["where"] == {"user_id": "user-a"}
    assert collection.get_args[0]["where"] == {"user_id": "user-a"}
    assert collection.get_args[0]["include"] == ["documents", "metadatas"]


def test_search_rejects_zero_top_k(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)
    try:
        retriever.search("question", top_k=0, user_id="user-a")
        assert False, "zero top_k should fail validation"
    except ValueError as exc:
        assert "top_k" in str(exc)


def test_optional_reranker_sorts_by_cross_encoder_score(monkeypatch):
    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            assert len(pairs) == 2
            return [0.1, 0.9]

    monkeypatch.setattr(retriever.settings, "reranker_enabled", True)
    monkeypatch.setattr(retriever, "_get_reranker", lambda: FakeReranker())
    candidates = [
        {"id": "first", "text": "First candidate"},
        {"id": "second", "text": "Second candidate"},
    ]

    ranked = retriever._rerank("query", candidates)

    assert [item["id"] for item in ranked] == ["second", "first"]
    assert ranked[0]["rerank_score"] == 0.9
