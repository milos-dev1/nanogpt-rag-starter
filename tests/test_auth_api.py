from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def test_authentication_and_conversation_ownership(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "conversation_db_path", tmp_path / "app.sqlite3")

    with TestClient(app) as first_client:
        assert first_client.get("/conversations").status_code == 401

        registered = first_client.post(
            "/auth/register",
            json={"email": "first@example.com", "password": "a-long-test-password"},
        )
        assert registered.status_code == 200
        assert first_client.get("/auth/me").json()["user"]["email"] == "first@example.com"

        created = first_client.post("/conversations", json={"title": "Private chat"})
        assert created.status_code == 200
        conversation_id = created.json()["id"]

        with TestClient(app) as second_client:
            second_registered = second_client.post(
                "/auth/register",
                json={"email": "second@example.com", "password": "another-long-password"},
            )
            assert second_registered.status_code == 200
            assert second_client.get(f"/conversations/{conversation_id}").status_code == 404

        assert first_client.get(f"/conversations/{conversation_id}").status_code == 200
        assert first_client.post("/auth/logout").status_code == 200
        assert first_client.get("/conversations").status_code == 401
