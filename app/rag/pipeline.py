"""High-level retrieval-augmented question answering pipeline."""
from app.rag.generator import generate_answer
from app.rag.retriever import search


async def answer_question(
    question: str, top_k: int | None = None, history: list[dict[str, str]] | None = None
) -> dict:
    """Retrieve relevant passages, call NanoGPT, and return source metadata."""
    prior_questions = [
        item["content"] for item in (history or []) if item["role"] == "user"
    ][-3:]
    retrieval_query = "\n".join(prior_questions + [question])[-2_000:]
    matches = search(retrieval_query, top_k=top_k)
    if not matches:
        return {
            "answer": (
                "I couldn't find any indexed document content. "
                "Upload a PDF or TXT document first."
            ),
            "sources": [],
        }

    context_parts: list[str] = []
    sources: list[dict] = []

    for index, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        source = metadata.get("source", "unknown")
        page = metadata.get("page")
        page_label = f", page {page}" if page is not None else ""
        context_parts.append(
            f"[Source {index}: {source}{page_label}]\n{match['text']}"
        )
        sources.append(
            {
                "source": source,
                "page": page,
                "chunk": metadata.get("chunk"),
                "distance": match["distance"],
            }
        )

    answer = await generate_answer(question, "\n\n".join(context_parts), history)
    return {"answer": answer, "sources": sources}
