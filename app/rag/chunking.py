"""Character-based text chunking with overlap."""
from app.config import settings


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Split text into chunks, preferring whitespace boundaries."""
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap_size = overlap if overlap is not None else settings.chunk_overlap

    if size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap_size < 0 or overlap_size >= size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = min(start + size, length)
        if end < length:
            boundary = normalized.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        start = max(start + 1, end - overlap_size)

    return chunks
