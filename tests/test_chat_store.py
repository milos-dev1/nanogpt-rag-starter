from app import auth_store, chat_store


def _create_test_user(tmp_path, monkeypatch, email="one@example.com"):
    monkeypatch.setattr(chat_store.settings, "conversation_db_path", tmp_path / "chats.sqlite3")
    monkeypatch.setattr(auth_store.settings, "conversation_db_path", tmp_path / "chats.sqlite3")
    auth_store.init_auth_db()
    return auth_store.create_user(email, "correct-horse-battery")


def test_conversation_round_trip(tmp_path, monkeypatch):
    user = _create_test_user(tmp_path, monkeypatch)
    created = chat_store.create_conversation("  Explain RAG  ", user["id"])
    assert created["title"] == "Explain RAG"

    chat_store.append_exchange(
        created["id"], user["id"], "What is RAG?",
        "RAG combines retrieval with generation.",
        [{"source": "guide.pdf", "page": 2}],
    )

    conversations = chat_store.list_conversations(user["id"])
    assert len(conversations) == 1
    assert conversations[0]["id"] == created["id"]
    assert conversations[0]["message_count"] == 2

    loaded = chat_store.get_conversation(created["id"], user["id"])
    assert loaded is not None
    assert [message["role"] for message in loaded["messages"]] == ["user", "assistant"]
    assert loaded["messages"][1]["sources"] == [{"source": "guide.pdf", "page": 2}]


def test_users_cannot_read_or_delete_each_others_conversations(tmp_path, monkeypatch):
    first = _create_test_user(tmp_path, monkeypatch, "one@example.com")
    second = auth_store.create_user("two@example.com", "another-secure-pass")
    created = chat_store.create_conversation("Private", first["id"])
    chat_store.append_exchange(created["id"], first["id"], "Question", "Answer", [])

    assert chat_store.get_conversation(created["id"], second["id"]) is None
    assert chat_store.list_conversations(second["id"]) == []
    assert chat_store.delete_conversation(created["id"], second["id"]) is False
    assert chat_store.get_conversation(created["id"], first["id"]) is not None


def test_delete_conversation_cascades_messages(tmp_path, monkeypatch):
    user = _create_test_user(tmp_path, monkeypatch)
    created = chat_store.create_conversation("Temporary", user["id"])
    chat_store.append_exchange(created["id"], user["id"], "Question", "Answer", [])

    assert chat_store.delete_conversation(created["id"], user["id"]) is True
    assert chat_store.get_conversation(created["id"], user["id"]) is None
    assert chat_store.delete_conversation(created["id"], user["id"]) is False
