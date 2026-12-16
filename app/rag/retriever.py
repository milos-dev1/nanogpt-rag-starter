"""ChromaDB persistence, account-scoped search, and document inspection."""
import logging
from functools import lru_cache
from uuid import uuid4

import chromadb

from app.config import settings
from app.rag.embeddings import embed_query, embed_texts
from app.rag.hybrid import bm25_rank, reciprocal_rank_fusion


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
    if not user_id:
        raise ValueError("A user scope is required to add document records.")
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


def _rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Optionally apply a local CrossEncoder reranker on CPU."""
    if not settings.reranker_enabled or not candidates:
        return candidates

    model = _get_reranker()
    pairs = [(query, item["text"]) for item in candidates]
    scores = model.predict(pairs, show_progress_bar=False)
    reranked = [
        {**item, "rerank_score": float(score)}
        for item, score in zip(candidates, scores)
    ]
    reranked.sort(key=lambda item: -item["rerank_score"])
    return reranked


@lru_cache(maxsize=1)
def _get_reranker():
    """Load the optional cross-encoder once; keep inference on CPU."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model, device="cpu")


def search(query: str, top_k: int | None = None, user_id: str | None = None) -> list[dict]:
    """Run account-scoped vector + BM25 retrieval, fuse ranks, and optionally rerank."""
    if not user_id:
        raise ValueError("A user scope is required for document search.")
    count = settings.default_top_k if top_k is None else top_k
    if count < 1 or count > 20:
        raise ValueError("top_k must be between 1 and 20")

    collection = get_collection()
    collection_size = collection.count()
    if collection_size == 0:
        return []

    candidate_count = min(max(count * 4, count), 40, collection_size)
    vector_result = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=candidate_count,
        where={"user_id": user_id},
        include=["documents", "metadatas", "distances"],
    )

    vector_ranked = []
    vector_ids = (vector_result.get("ids") or [[]])[0]
    vector_documents = (vector_result.get("documents") or [[]])[0]
    vector_metadatas = (vector_result.get("metadatas") or [[]])[0]
    vector_distances = (vector_result.get("distances") or [[]])[0]
    for record_id, document, metadata, distance in zip(
        vector_ids, vector_documents, vector_metadatas, vector_distances
    ):
        vector_ranked.append({
            "id": record_id,
            "text": document,
            "metadata": metadata or {},
            "distance": float(distance),
        })

    # Chroma's where filter keeps this lexical corpus isolated to the caller.
    lexical_result = collection.get(
        where={"user_id": user_id},
        include=["documents", "metadatas"],
    )
    lexical_records = [
        {
            "id": record_id,
            "text": document or "",
            "metadata": metadata or {},
            "distance": None,
        }
        for record_id, document, metadata in zip(
            lexical_result.get("ids") or [],
            lexical_result.get("documents") or [],
            lexical_result.get("metadatas") or [],
        )
    ]
    lexical_ranked = bm25_rank(query, lexical_records, candidate_count)
    fused = reciprocal_rank_fusion(
        [vector_ranked, lexical_ranked],
        limit=candidate_count,
    )
    reranked = _rerank(query, fused)
    return reranked[:count]



def replace_source(records: list[dict], user_id: str, filename: str) -> int:
    """Index a new version before removing the previous version of that source.

    If embedding or insertion fails, the old source remains searchable. This is
    a small best-effort replacement workflow; ChromaDB does not provide a
    cross-operation transaction spanning add and delete.
    """
    if not user_id:
        raise ValueError("A user scope is required to replace a source.")
    if not records:
        raise ValueError("At least one chunk is required to replace a source.")
    if any(record.get("metadata", {}).get("source") != filename for record in records):
        raise ValueError("Every replacement chunk must belong to the requested source.")

    collection = get_collection()
    texts = [record["text"] for record in records]
    embeddings = embed_texts(texts)
    new_ids = [str(uuid4()) for _ in records]
    metadatas = []
    for record in records:
        metadata = dict(record["metadata"])
        metadata["user_id"] = user_id
        metadatas.append(metadata)

    # Add the replacement first. Do not delete the old chunks until this works.
    collection.add(
        ids=new_ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    try:
        existing = collection.get(
            where={"$and": [{"source": filename}, {"user_id": user_id}]},
            include=[],
        )
        new_id_set = set(new_ids)
        stale_ids = [
            record_id for record_id in (existing.get("ids") or [])
            if record_id not in new_id_set
        ]
        if stale_ids:
            collection.delete(ids=stale_ids)
    except Exception:
        # Best-effort rollback: leave the previous source intact if cleanup fails.
        try:
            collection.delete(ids=new_ids)
        except Exception:
            logging.getLogger(__name__).exception(
                "Could not roll back newly inserted chunks for %s", filename
            )
        raise

    return len(new_ids)

def list_sources(user_id: str) -> list[str]:
    if not user_id:
        raise ValueError("A user scope is required to list document sources.")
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
    if not user_id:
        raise ValueError("A user scope is required to delete document sources.")
    collection = get_collection()
    result = collection.get(
        where={"$and": [{"source": filename}, {"user_id": user_id}]},
        include=[],
    )
    ids = result.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)
