from app.rag.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("   \n  ", chunk_size=20, overlap=3) == []


def test_short_text_returns_single_chunk():
    assert chunk_text("hello world", chunk_size=20, overlap=3) == ["hello world"]


def test_long_text_is_split_and_preserves_content():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, chunk_size=18, overlap=4)

    assert len(chunks) > 1
    assert all(chunks)
    assert chunks[0].startswith("one")
    assert chunks[-1].endswith("ten")


def test_invalid_overlap_is_rejected():
    try:
        chunk_text("some text", chunk_size=10, overlap=10)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
