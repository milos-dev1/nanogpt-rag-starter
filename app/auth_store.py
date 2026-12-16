"""User account storage and password hashing."""
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from pwdlib import PasswordHash

from app.config import settings

_password_hash = PasswordHash.recommended()


def _connect():
    path: Path = settings.conversation_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db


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


def init_auth_db():
    with _database() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def create_user(email: str, password: str):
    normalized = email.strip().lower()
    if len(password) < 10:
        raise ValueError("Password must contain at least 10 characters.")
    user_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    password_hash = _password_hash.hash(password)
    try:
        with _database() as db:
            db.execute(
                "INSERT INTO users(id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user_id, normalized, password_hash, created_at),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("An account with this email already exists.") from exc
    return {"id": user_id, "email": normalized}


def authenticate_user(email: str, password: str):
    with _database() as db:
        row = db.execute(
            "SELECT id, email, password_hash FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    if row is None or not _password_hash.verify(password, row["password_hash"]):
        return None
    return {"id": row["id"], "email": row["email"]}


def get_user(user_id: str):
    with _database() as db:
        row = db.execute(
            "SELECT id, email FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return dict(row) if row else None
