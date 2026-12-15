"""ChromaDB persistence and similarity search."""
from functools import lru_cache
from uuid import uuid4

import chromadb

from app.config import settings
from app.rag.embeddings import embed_query, embed_texts


@lru_cache(maxsize=1)
def get_collection():
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_records(records: list[dict]) -> int:
    """Embed and persist prepared document chunks."""
    if not records:
        return 0

    texts = [record["text"] for record in records]
    embeddings = embed_texts(texts)
    ids = [str(uuid4()) for _ in records]

    get_collection().add(
        ids=ids,
        documents=texts,
        metadatas=[record["metadata"] for record in records],
        embeddings=embeddings,
    )
    return len(records)


def search(query: str, top_k: int | None = None) -> list[dict]:
    """Return the nearest chunks with source metadata and cosine distance."""
    count = top_k or settings.default_top_k
    if count <= 0:
        raise ValueError("top_k must be greater than zero")

    collection = get_collection()
    if collection.count() == 0:
        return []

    result = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=min(count, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    matches: list[dict] = []
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    for document, metadata, distance in zip(documents, metadatas, distances):
        matches.append(
            {
                "text": document,
                "metadata": metadata or {},
                "distance": float(distance),
            }
        )
    return matches


def list_sources() -> list[str]:
    """List unique source filenames currently indexed."""
    result = get_collection().get(include=["metadatas"])
    names = {
        item.get("source")
        for item in (result.get("metadatas") or [])
        if item and item.get("source")
    }
    return sorted(names)


def delete_source(filename: str) -> int:
    """Delete all indexed chunks belonging to a source filename."""
    collection = get_collection()
    result = collection.get(where={"source": filename}, include=[])
    ids = result.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)
