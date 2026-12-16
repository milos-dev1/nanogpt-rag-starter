"""Environment-backed settings for the RAG service."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nanogpt_api_key: str = ""
    nanogpt_base_url: str = "https://nano-gpt.com/api/v1"
    nanogpt_model: str = ""

    chroma_persist_dir: Path = Path("./vector_db")
    collection_name: str = "documents"
    upload_dir: Path = Path("./uploads")
    conversation_db_path: Path = Path("./data/conversations.sqlite3")
    session_secret_key: str = "change-this-secret-before-deployment"
    session_cookie_secure: bool = False
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chunk_size: int = Field(default=900, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    default_top_k: int = Field(default=4, gt=0)
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_upload_mb: int = Field(default=20, gt=0)

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_smaller_than_chunk(cls, value: int, info):
        size = info.data.get("chunk_size", 900)
        if value >= size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
