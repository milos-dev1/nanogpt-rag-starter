"""SQLite persistence for user-owned chat conversations."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    path: Path = settings.conversation_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _database():
    db = _connect()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    with _database() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                owner_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        columns = {row["name"] for row in db.execute("PRAGMA table_info(conversations)")}
        if "owner_id" not in columns:
            db.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT")
        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated
            ON conversations(owner_id, updated_at DESC)
        """)


def create_conversation(title: str, user_id: str) -> dict[str, str]:
    init_db()
    conversation_id = str(uuid.uuid4())
    now = _now()
    clean_title = " ".join(title.split())[:80] or "New chat"
    with _database() as db:
        db.execute(
            "INSERT INTO conversations(id, owner_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, user_id, clean_title, now, now),
        )
    return {"id": conversation_id, "title": clean_title, "created_at": now, "updated_at": now}


def list_conversations(user_id: str) -> list[dict[str, str]]:
    init_db()
    with _database() as db:
        rows = db.execute(
            "SELECT c.id, c.title, c.created_at, c.updated_at, "
            "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
            "FROM conversations c WHERE c.owner_id = ? ORDER BY c.updated_at DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_conversation(conversation_id: str, user_id: str) -> dict[str, Any] | None:
    init_db()
    with _database() as db:
        conversation = db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE id = ? AND owner_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if conversation is None:
            return None
        rows = db.execute(
            "SELECT role, content, sources_json, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    result = dict(conversation)
    result["messages"] = [
        {
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
    return result


def append_exchange(
    conversation_id: str, user_id: str, question: str, answer: str,
    sources: list[dict[str, Any]]
) -> None:
    init_db()
    now = _now()
    with _database() as db:
        exists = db.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND owner_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if exists is None:
            raise ValueError("Conversation not found.")
        db.execute(
            "INSERT INTO messages(conversation_id, role, content, sources_json, created_at) "
            "VALUES (?, 'user', ?, '[]', ?)",
            (conversation_id, question, now),
        )
        db.execute(
            "INSERT INTO messages(conversation_id, role, content, sources_json, created_at) "
            "VALUES (?, 'assistant', ?, ?, ?)",
            (conversation_id, answer, json.dumps(sources), now),
        )
        db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ? AND owner_id = ?",
            (now, conversation_id, user_id),
        )


def delete_conversation(conversation_id: str, user_id: str) -> bool:
    init_db()
    with _database() as db:
        cursor = db.execute(
            "DELETE FROM conversations WHERE id = ? AND owner_id = ?",
            (conversation_id, user_id),
        )
        return cursor.rowcount > 0
