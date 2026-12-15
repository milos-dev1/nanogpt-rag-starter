"""Document parsing and chunk preparation."""
from pathlib import Path

import fitz

from app.rag.chunking import chunk_text


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def extract_pages(filename: str, content: bytes) -> list[dict]:
    """Extract page-level text from a PDF or one logical page from a TXT file."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF and TXT files are supported")

    if suffix == ".txt":
        text = content.decode("utf-8-sig", errors="replace").strip()
        return [{"page": 1, "text": text}] if text else []

    pages: list[dict] = []
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            for page_number, page in enumerate(document, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append({"page": page_number, "text": page_text})
    except Exception as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc

    return pages


def prepare_chunks(filename: str, content: bytes) -> list[dict]:
    """Return chunk records with filename and original page metadata."""
    records: list[dict] = []
    for page in extract_pages(filename, content):
        for index, chunk in enumerate(chunk_text(page["text"])):
            records.append(
                {
                    "text": chunk,
                    "metadata": {
                        "source": Path(filename).name,
                        "page": page["page"],
                        "chunk": index,
                    },
                }
            )
    return records
