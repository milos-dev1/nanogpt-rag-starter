from app import auth_store


def test_user_password_hash_and_authentication(tmp_path, monkeypatch):
    monkeypatch.setattr(
        auth_store.settings, "conversation_db_path", tmp_path / "accounts.sqlite3"
    )
    auth_store.init_auth_db()
    created = auth_store.create_user(" Test@Example.com ", "correct-horse-battery")

    assert created["email"] == "test@example.com"
    assert auth_store.authenticate_user("TEST@example.com", "correct-horse-battery") == created
    assert auth_store.authenticate_user("test@example.com", "wrong-password") is None
    assert auth_store.get_user(created["id"]) == created


def test_duplicate_email_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        auth_store.settings, "conversation_db_path", tmp_path / "accounts.sqlite3"
    )
    auth_store.init_auth_db()
    auth_store.create_user("same@example.com", "correct-horse-battery")

    try:
        auth_store.create_user("SAME@example.com", "another-secure-pass")
        assert False, "duplicate email should be rejected"
    except ValueError as exc:
        assert "already exists" in str(exc)


def test_short_password_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        auth_store.settings, "conversation_db_path", tmp_path / "accounts.sqlite3"
    )
    auth_store.init_auth_db()
    try:
        auth_store.create_user("person@example.com", "short")
        assert False, "short password should be rejected"
    except ValueError as exc:
        assert "10 characters" in str(exc)
