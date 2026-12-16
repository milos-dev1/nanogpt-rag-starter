from app.rag import retriever


class FakeCollection:
    def __init__(self):
        self.calls = []
        self.records = {
            "chunk-2": ("Second page passage", {"source": "manual.pdf", "page": 2, "chunk": 0, "user_id": "user-a"}),
            "chunk-1": ("First page passage", {"source": "manual.pdf", "page": 1, "chunk": 0, "user_id": "user-a"}),
        }

    def get(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("include") == ["metadatas"]:
            return {
                "ids": list(self.records),
                "metadatas": [value[1] for value in self.records.values()],
            }
        ids = kwargs.get("ids", [])
        return {
            "ids": ids,
            "documents": [self.records[item][0] for item in ids],
            "metadatas": [self.records[item][1] for item in ids],
        }


def test_get_source_chunks_is_scoped_and_sorted(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)

    result = retriever.get_source_chunks("manual.pdf", "user-a", limit=10, offset=0)

    assert result["total_chunks"] == 2
    assert result["pages"] == [1, 2]
    assert [chunk["page"] for chunk in result["chunks"]] == [1, 2]
    assert result["chunks"][0]["text"] == "First page passage"
    assert collection.calls[0]["where"] == {
        "$and": [{"source": "manual.pdf"}, {"user_id": "user-a"}]
    }


def test_get_source_chunks_returns_empty_for_other_user(monkeypatch):
    collection = FakeCollection()
    collection.get = lambda **kwargs: {"ids": [], "metadatas": []}
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)

    result = retriever.get_source_chunks("manual.pdf", "user-b")

    assert result["total_chunks"] == 0
    assert result["chunks"] == []


def test_get_source_chunks_validates_pagination():
    try:
        retriever.get_source_chunks("manual.pdf", "user-a", limit=0)
        assert False, "zero limit should fail"
    except ValueError as exc:
        assert "limit" in str(exc)
