import asyncio

from app.api import routes


def test_readiness_returns_ready_when_vector_store_is_available(monkeypatch):
    class Collection:
        def count(self):
            return 3

    monkeypatch.setattr(routes, "get_collection", lambda: Collection())
    assert asyncio.run(routes.readiness()) == {"status": "ready"}


def test_readiness_returns_503_when_vector_store_is_unavailable(monkeypatch):
    from fastapi import HTTPException

    def unavailable():
        raise RuntimeError("connection failed")

    monkeypatch.setattr(routes, "get_collection", unavailable)
    try:
        asyncio.run(routes.readiness())
        assert False, "readiness should fail when ChromaDB is unavailable"
    except HTTPException as exc:
        assert exc.status_code == 503
