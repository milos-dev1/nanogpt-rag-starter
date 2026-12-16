"""Authenticated FastAPI endpoints for document ingestion and RAG chat."""
import json
import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.auth_store import authenticate_user, create_user, get_user
from app.config import settings
from app.chat_store import (
    append_exchange, create_conversation, delete_conversation,
    get_conversation, list_conversations,
)
from app.rag.generator import GenerationError, stream_answer
from app.rag.ingestion import SUPPORTED_EXTENSIONS, prepare_chunks
from app.rag.pipeline import answer_question
from app.rag.retriever import delete_source, get_collection, get_source_chunks, list_sources, replace_source, search

router = APIRouter()
logger = logging.getLogger(__name__)


class AuthRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=10, max_length=128)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4_000)


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New chat", max_length=80)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
    conversation_id: str | None = Field(default=None, min_length=36, max_length=36)



async def _read_upload_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in bounded chunks and stop at max_bytes + 1."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(min(64 * 1024, max_bytes + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)

def require_user(request: Request) -> dict:
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    user = get_user(user_id)
    if user is None:
        request.session.clear()
        raise HTTPException(status_code=401, detail="Your session has expired. Please log in again.")
    return user


@router.post("/auth/register")
async def register(request: Request, payload: AuthRequest):
    if "@" not in payload.email or payload.email.startswith("@") or payload.email.endswith("@"):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    try:
        user = create_user(payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    request.session.clear()
    request.session["user_id"] = user["id"]
    return {"user": user}


@router.post("/auth/login")
async def login(request: Request, payload: AuthRequest):
    user = authenticate_user(payload.email, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    request.session.clear()
    request.session["user_id"] = user["id"]
    return {"user": user}


@router.post("/auth/logout")
async def logout(request: Request):
    request.session.clear()
    return {"logged_out": True}


@router.get("/auth/me")
async def auth_me(user: dict = Depends(require_user)):
    return {"user": user}


def _history_payload(history: list[ChatMessage]) -> list[dict[str, str]]:
    messages = history[-12:]
    result = []
    total_chars = 0
    for message in reversed(messages):
        content = message.content.strip()
        if not content or total_chars + len(content) > 12_000:
            continue
        result.append({"role": message.role, "content": content})
        total_chars += len(content)
    result.reverse()
    return result


def _retrieval_query(question: str, history: list[dict[str, str]]) -> str:
    previous_questions = [
        item["content"] for item in history if item["role"] == "user"
    ][-3:]
    return "\n".join(previous_questions + [question])[-2_000:]


def _source_metadata(matches: list[dict]) -> list[dict]:
    sources = []
    for match in matches:
        metadata = match["metadata"]
        sources.append({
            "source": metadata.get("source", "unknown"),
            "page": metadata.get("page"),
            "chunk": metadata.get("chunk"),
            "distance": match["distance"],
        })
    return sources


@router.get("/health")
async def health():
    """Liveness check: the web process is responding."""
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness():
    """Readiness check: the persistent vector store can be opened."""
    try:
        get_collection().count()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Vector store is unavailable.") from exc
    return {"status": "ready"}


@router.get("/conversations")
async def get_conversations(user: dict = Depends(require_user)):
    return {"conversations": list_conversations(user["id"])}


@router.post("/conversations")
async def new_conversation(
    request: ConversationCreateRequest,
    user: dict = Depends(require_user),
):
    return create_conversation(request.title, user["id"])


@router.get("/conversations/{conversation_id}")
async def read_conversation(
    conversation_id: str,
    user: dict = Depends(require_user),
):
    conversation = get_conversation(conversation_id, user["id"])
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@router.delete("/conversations/{conversation_id}")
async def remove_conversation(
    conversation_id: str,
    user: dict = Depends(require_user),
):
    if not delete_conversation(conversation_id, user["id"]):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation_id": conversation_id, "deleted": True}


def _request_history(request: QueryRequest, user_id: str) -> list[dict[str, str]]:
    if request.conversation_id:
        conversation = get_conversation(request.conversation_id, user_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        stored = [
            ChatMessage(role=item["role"], content=item["content"][-4_000:])
            for item in conversation["messages"][-12:]
        ]
        return _history_payload(stored)
    return _history_payload(request.history)


@router.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    user: dict = Depends(require_user),
):
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")
    try:
        max_bytes = settings.max_upload_mb * 1024 * 1024
        content = await _read_upload_limited(file, max_bytes)
        if not content:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        records = prepare_chunks(filename, content)
        if not records:
            raise HTTPException(status_code=422, detail="No extractable text was found in the document.")
        user_upload_dir = settings.upload_dir / user["id"]
        user_upload_dir.mkdir(parents=True, exist_ok=True)
        (user_upload_dir / filename).write_bytes(content)
        chunk_count = replace_source(records, user["id"], filename)
        return {
            "filename": filename,
            "chunks_indexed": chunk_count,
            "message": "Document indexed successfully.",
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document indexing failed for %s", filename)
        raise HTTPException(status_code=500, detail="Document indexing failed. Check the server logs.") from exc
    finally:
        await file.close()


@router.get("/documents")
async def get_documents(user: dict = Depends(require_user)):
    return {"documents": list_sources(user["id"])}


@router.get("/documents/{filename}/chunks")
async def inspect_document_chunks(
    filename: str,
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(require_user),
):
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    try:
        result = get_source_chunks(safe_name, user["id"], limit=limit, offset=offset)
        if result["total_chunks"] == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/documents/{filename}")
async def remove_document(filename: str, user: dict = Depends(require_user)):
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    deleted = delete_source(safe_name, user["id"])
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    stored_file = settings.upload_dir / user["id"] / safe_name
    stored_file.unlink(missing_ok=True)
    return {"filename": safe_name, "chunks_deleted": deleted}


@router.post("/query")
async def query_documents(
    request: QueryRequest,
    user: dict = Depends(require_user),
):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")
    try:
        history = _request_history(request, user["id"])
        result = await answer_question(
            question, user_id=user["id"], top_k=request.top_k, history=history
        )
        if request.conversation_id:
            append_exchange(
                request.conversation_id, user["id"], question,
                result["answer"], result["sources"],
            )
        return result
    except HTTPException:
        raise
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception:
        logger.exception("Question answering failed for user %s", user["id"])
        raise HTTPException(status_code=500, detail="Question answering failed. Check the server logs.")


@router.post("/query/stream")
async def stream_query_documents(
    request: QueryRequest,
    user: dict = Depends(require_user),
):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")
    try:
        history = _request_history(request, user["id"])
        matches = search(
            _retrieval_query(question, history),
            top_k=request.top_k,
            user_id=user["id"],
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Document search failed for user %s", user["id"])
        raise HTTPException(status_code=500, detail="Document search failed. Check the server logs.")
    sources = _source_metadata(matches)

    async def events():
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        if not matches:
            message = "I couldn't find any indexed document content. Upload a PDF or TXT document first."
            yield f"event: token\ndata: {json.dumps(message)}\n\n"
            if request.conversation_id:
                append_exchange(request.conversation_id, user["id"], question, message, [])
            yield "event: done\ndata: {}\n\n"
            return
        context_parts = []
        for index, match in enumerate(matches, start=1):
            metadata = match["metadata"]
            source = metadata.get("source", "unknown")
            page = metadata.get("page")
            page_label = f", page {page}" if page is not None else ""
            context_parts.append(f"[Source {index}: {source}{page_label}]\n{match['text']}")
        try:
            answer_parts = []
            async for token in stream_answer(question, "\n\n".join(context_parts), history):
                answer_parts.append(token)
                yield f"event: token\ndata: {json.dumps(token)}\n\n"
            if request.conversation_id:
                append_exchange(
                    request.conversation_id, user["id"], question,
                    "".join(answer_parts), sources,
                )
            yield "event: done\ndata: {}\n\n"
        except Exception:
            logger.exception("Streaming generation failed for user %s", user["id"])
            message = "Answer generation failed. Check the server logs."
            yield f"event: error\ndata: {json.dumps(message)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
