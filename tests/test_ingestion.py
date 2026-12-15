from app.rag.ingestion import extract_pages, prepare_chunks


def test_txt_extraction():
    pages = extract_pages("notes.txt", b"First line.\\nSecond line.")
    assert len(pages) == 1
    assert pages[0]["page"] == 1
    assert "First line." in pages[0]["text"]


def test_txt_chunk_records_include_source_metadata():
    records = prepare_chunks("notes.txt", b"Useful text for retrieval.")
    assert records
    assert records[0]["metadata"]["source"] == "notes.txt"
    assert records[0]["metadata"]["page"] == 1
    assert records[0]["text"] == "Useful text for retrieval."


def test_unsupported_extension_is_rejected():
    try:
        extract_pages("notes.docx", b"not a supported file")
    except ValueError as exc:
        assert "Only PDF and TXT" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
