"""FastAPI application entry point."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes import router
from app.chat_store import init_db


app = FastAPI(
    title="NanoGPT RAG Starter",
    description=(
        "Upload PDF/TXT documents and ask questions using retrieval-augmented "
        "generation powered by NanoGPT."
    ),
    version="0.2.0",
)

app.include_router(router)


@app.on_event("startup")
async def initialize_chat_storage():
    init_db()


@app.get("/", include_in_schema=False)
async def web_interface():
    """Serve the browser-based document manager and chat interface."""
    index_file = Path(__file__).parent / "static" / "index.html"
    return FileResponse(index_file)
