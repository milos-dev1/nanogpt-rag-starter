"""ChromaDB persistence, account-scoped search, and document inspection."""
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


def add_records(records: list[dict], user_id: str) -> int:
    """Embed and persist chunks tagged with their owning account."""
    if not records:
        return 0
    texts = [record["text"] for record in records]
    embeddings = embed_texts(texts)
    ids = [str(uuid4()) for _ in records]
    metadatas = []
    for record in records:
        metadata = dict(record["metadata"])
        metadata["user_id"] = user_id
        metadatas.append(metadata)
    get_collection().add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    return len(records)


def search(query: str, top_k: int | None = None, user_id: str | None = None) -> list[dict]:
    """Return nearest chunks belonging only to the requested account."""
    if not user_id:
        raise ValueError("A user scope is required for document search.")
    count = top_k or settings.default_top_k
    if count <= 0:
        raise ValueError("top_k must be greater than zero")
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=min(count, collection.count()),
        where={"user_id": user_id},
        include=["documents", "metadatas", "distances"],
    )
    matches = []
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    for document, metadata, distance in zip(documents, metadatas, distances):
        matches.append({
            "text": document,
            "metadata": metadata or {},
            "distance": float(distance),
        })
    return matches


def list_sources(user_id: str) -> list[str]:
    result = get_collection().get(
        where={"user_id": user_id},
        include=["metadatas"],
    )
    names = {
        item.get("source")
        for item in (result.get("metadatas") or [])
        if item and item.get("source")
    }
    return sorted(names)


def get_source_chunks(
    filename: str, user_id: str, limit: int = 50, offset: int = 0
) -> dict:
    """Return a paginated, account-scoped preview in page/chunk order."""
    if not user_id:
        raise ValueError("A user scope is required for document inspection.")
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")
    if offset < 0:
        raise ValueError("offset must not be negative")

    collection = get_collection()
    where = {"$and": [{"source": filename}, {"user_id": user_id}]}
    indexed = collection.get(where=where, include=["metadatas"])
    ids = indexed.get("ids") or []
    metadatas = indexed.get("metadatas") or []
    total = len(ids)
    if total == 0:
        return {"filename": filename, "total_chunks": 0, "pages": [], "chunks": []}

    ordered = []
    for record_id, metadata in zip(ids, metadatas):
        metadata = metadata or {}
        ordered.append(((
            metadata.get("page") if metadata.get("page") is not None else 0,
            metadata.get("chunk") if metadata.get("chunk") is not None else 0,
            record_id,
        ), record_id, metadata))
    ordered.sort(key=lambda item: item[0])
    selected = ordered[offset:offset + limit]
    selected_ids = [item[1] for item in selected]
    selected_data = collection.get(ids=selected_ids, include=["documents", "metadatas"])
    content_by_id = {
        record_id: (document or "", metadata or {})
        for record_id, document, metadata in zip(
            selected_data.get("ids") or [],
            selected_data.get("documents") or [],
            selected_data.get("metadatas") or [],
        )
    }
    chunks = []
    for _, record_id, indexed_metadata in selected:
        document, metadata = content_by_id.get(record_id, ("", indexed_metadata))
        metadata = metadata or indexed_metadata
        chunks.append({
            "page": metadata.get("page"),
            "chunk": metadata.get("chunk"),
            "text": document,
        })
    pages = sorted({
        item.get("page") for item in metadatas if item and item.get("page") is not None
    })
    return {
        "filename": filename,
        "total_chunks": total,
        "pages": pages,
        "chunks": chunks,
        "limit": limit,
        "offset": offset,
    }

def delete_source(filename: str, user_id: str) -> int:
    collection = get_collection()
    result = collection.get(
        where={"$and": [{"source": filename}, {"user_id": user_id}]},
        include=[],
    )
    ids = result.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)
