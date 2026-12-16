from app.rag import retriever


class FakeCollection:
    def __init__(self):
        self.records = {
            "old-1": ("old text", {"source": "guide.pdf", "user_id": "user-a"})
        }
        self.events = []

    def add(self, ids, documents, metadatas, embeddings):
        self.events.append("add")
        for record_id, document, metadata in zip(ids, documents, metadatas):
            self.records[record_id] = (document, metadata)

    def get(self, where, include):
        self.events.append("get")
        assert where == {
            "$and": [{"source": "guide.pdf"}, {"user_id": "user-a"}]
        }
        return {
            "ids": [
                record_id for record_id, (_, metadata) in self.records.items()
                if metadata.get("source") == "guide.pdf"
                and metadata.get("user_id") == "user-a"
            ]
        }

    def delete(self, ids):
        self.events.append("delete")
        for record_id in ids:
            self.records.pop(record_id, None)


def test_replace_source_adds_new_chunks_before_removing_old(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "embed_texts", lambda texts: [[0.1, 0.2] for _ in texts])

    count = retriever.replace_source(
        [{"text": "new text", "metadata": {"source": "guide.pdf", "page": 1}}],
        "user-a",
        "guide.pdf",
    )

    assert count == 1
    assert collection.events == ["add", "get", "delete"]
    assert "old-1" not in collection.records
    assert len(collection.records) == 1
    new_record = next(iter(collection.records.values()))
    assert new_record[0] == "new text"
    assert new_record[1]["user_id"] == "user-a"


def test_replace_source_rolls_back_new_chunks_if_old_cleanup_fails(monkeypatch):
    collection = FakeCollection()
    original_get = collection.get

    def failing_get(**kwargs):
        original_get(**kwargs)
        raise RuntimeError("simulated cleanup failure")

    collection.get = failing_get
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "embed_texts", lambda texts: [[0.1, 0.2] for _ in texts])

    try:
        retriever.replace_source(
            [{"text": "new text", "metadata": {"source": "guide.pdf", "page": 1}}],
            "user-a",
            "guide.pdf",
        )
        assert False, "replacement should fail when old cleanup fails"
    except RuntimeError as exc:
        assert "cleanup failure" in str(exc)

    assert "old-1" in collection.records
    assert len(collection.records) == 1
