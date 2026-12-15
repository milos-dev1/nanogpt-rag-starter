"""FastAPI application entry point."""
from fastapi import FastAPI

from app.api.routes import router


app = FastAPI(
    title="NanoGPT RAG Starter",
    description=(
        "Upload PDF/TXT documents and ask questions using retrieval-augmented "
        "generation powered by NanoGPT."
    ),
    version="0.1.0",
)

app.include_router(router)
