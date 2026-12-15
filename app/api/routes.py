"""FastAPI endpoints for document ingestion and RAG questions."""
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import settings
from app.rag.generator import GenerationError
from app.rag.ingestion import SUPPORTED_EXTENSIONS, prepare_chunks
from app.rag.pipeline import answer_question
from app.rag.retriever import add_records, delete_source, list_sources


router = APIRouter()


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    top_k: int | None = Field(default=None, ge=1, le=20)


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()

    if not filename or suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        records = prepare_chunks(filename, content)
        if not records:
            raise HTTPException(
                status_code=422,
                detail="No extractable text was found in the document.",
            )

        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        destination = settings.upload_dir / filename
        destination.write_bytes(content)

        # Re-uploading a filename replaces its previous indexed chunks.
        delete_source(filename)
        chunk_count = add_records(records)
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
        raise HTTPException(
            status_code=500,
            detail=f"Document indexing failed: {exc}",
        ) from exc
    finally:
        await file.close()


@router.get("/documents")
async def get_documents():
    return {"documents": list_sources()}


@router.delete("/documents/{filename}")
async def remove_document(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    deleted = delete_source(safe_name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    stored_file = settings.upload_dir / safe_name
    stored_file.unlink(missing_ok=True)
    return {"filename": safe_name, "chunks_deleted": deleted}


@router.post("/query")
async def query_documents(request: QueryRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    try:
        return await answer_question(question, top_k=request.top_k)
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {exc}",
        ) from exc
