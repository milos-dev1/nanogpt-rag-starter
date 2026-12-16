"""FastAPI application entry point."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from starlette.middleware.sessions import SessionMiddleware

from app.api.routes import router
from app.auth_store import init_auth_db
from app.chat_store import init_db
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_auth_db()
    init_db()
    yield


app = FastAPI(
    title="NanoGPT RAG Starter",
    description=(
        "Multi-user RAG application with private accounts, documents, and conversations."
    ),
    version="0.5.0",
    lifespan=lifespan,
)

app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret_key,
    session_cookie="nanogpt_session",
    same_site="lax",
    https_only=settings.session_cookie_secure,
    max_age=60 * 60 * 24 * 7,
)
app.include_router(router)


@app.get("/", include_in_schema=False)
async def web_interface():
    index_file = Path(__file__).parent / "static" / "index.html"
    return FileResponse(index_file)
