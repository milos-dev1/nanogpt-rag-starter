import asyncio

import httpx
import pytest

from app.rag import generator


def test_chat_completions_url_appends_endpoint(monkeypatch):
    monkeypatch.setattr(generator.settings, "nanogpt_base_url", "https://example.test/v1/")
    assert generator._chat_completions_url() == "https://example.test/v1/chat/completions"


def test_payload_places_document_excerpts_in_user_message():
    payload = generator._payload(
        "What is the answer?",
        "[Source 1: handbook.pdf]\nRelevant passage",
        [{"role": "user", "content": "Earlier question"}],
    )

    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["content"] == "Earlier question"
    assert "Relevant passage" in payload["messages"][2]["content"]
    assert payload["stream"] is False


def test_stream_error_does_not_expose_provider_response_body(monkeypatch):
    monkeypatch.setattr(generator.settings, "nanogpt_api_key", "test-key")
    monkeypatch.setattr(generator.settings, "nanogpt_model", "test-model")

    class FakeResponse:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self):
            request = httpx.Request("POST", "https://example.test/chat/completions")
            response = httpx.Response(
                401, request=request, text="sensitive provider diagnostic"
            )
            raise httpx.HTTPStatusError("unauthorized", request=request, response=response)

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(generator.httpx, "AsyncClient", FakeClient)

    async def consume():
        return [token async for token in generator.stream_answer("question", "context")]

    with pytest.raises(generator.GenerationError) as error:
        asyncio.run(consume())

    assert "HTTP 401" in str(error.value)
    assert "sensitive provider diagnostic" not in str(error.value)
