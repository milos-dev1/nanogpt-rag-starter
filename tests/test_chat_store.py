from app import chat_store


def test_conversation_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_store.settings, "conversation_db_path", tmp_path / "chats.sqlite3")

    created = chat_store.create_conversation("  Explain RAG  ")
    assert created["title"] == "Explain RAG"

    chat_store.append_exchange(
        created["id"],
        "What is RAG?",
        "RAG combines retrieval with generation.",
        [{"source": "guide.pdf", "page": 2}],
    )

    conversations = chat_store.list_conversations()
    assert len(conversations) == 1
    assert conversations[0]["id"] == created["id"]
    assert conversations[0]["message_count"] == 2

    loaded = chat_store.get_conversation(created["id"])
    assert loaded is not None
    assert [message["role"] for message in loaded["messages"]] == ["user", "assistant"]
    assert loaded["messages"][1]["sources"] == [{"source": "guide.pdf", "page": 2}]


def test_delete_conversation_cascades_messages(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_store.settings, "conversation_db_path", tmp_path / "chats.sqlite3")
    created = chat_store.create_conversation("Temporary")
    chat_store.append_exchange(created["id"], "Question", "Answer", [])

    assert chat_store.delete_conversation(created["id"]) is True
    assert chat_store.get_conversation(created["id"]) is None
    assert chat_store.delete_conversation(created["id"]) is False
