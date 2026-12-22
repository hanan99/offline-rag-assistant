# app/storage/chat_store.py
# ✅
from __future__ import annotations

import os
import sqlite3
import time
import uuid
from typing import List, Dict, Any, Optional

DB_PATH = os.getenv("CHAT_DB_PATH", "/state/chat.db")  # SQLite file used for DB-backed chat history.


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS chat_sessions (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  created_at INTEGER
);

CREATE TABLE IF NOT EXISTS chat_messages (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  role TEXT NOT NULL,           -- 'system' | 'user' | 'assistant'
  content TEXT NOT NULL,
  created_at INTEGER,
  FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_time
ON chat_messages(session_id, created_at);
"""  # Schema for persistent chat sessions and message history.


def _conn() -> sqlite3.Connection:  # Creates a fresh SQLite connection with the PRAGMAs needed by this app.
    con = sqlite3.connect(DB_PATH, timeout=10.0, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL;")  # Better concurrency for read/write workload.
    con.execute("PRAGMA synchronous=NORMAL;")  # Good balance between durability and speed.
    con.execute("PRAGMA foreign_keys=ON;")  # Enforces session/message relationship.
    return con


def init_db() -> None:  # Ensures schema exists and performs a small backward-compatible migration if needed.
    with _conn() as c:
        c.executescript(SCHEMA)

        # In-place migration for older DBs that may not have user_id yet.
        try:
            c.execute("ALTER TABLE chat_sessions ADD COLUMN user_id TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists, so migration is not needed.


def new_session(user_id: str, session_id: Optional[str] = None) -> str:
    """
    Create a new session if needed, or reuse an existing one only if it belongs to the same user.
    """
    sid = session_id or str(uuid.uuid4())  # Use provided session id or create a new UUID.
    now = int(time.time())

    with _conn() as c:
        row = c.execute("SELECT user_id FROM chat_sessions WHERE id=?", (sid,)).fetchone()

        if row is None:
            c.execute(
                "INSERT INTO chat_sessions(id, user_id, created_at) VALUES (?,?,?)",
                (sid, user_id, now),
            )  # Creates the session the first time it is seen.
        elif row[0] != user_id:
            raise PermissionError("Session does not belong to this user")  # Prevents one user from hijacking another user's session id.

    return sid


def assert_owner(session_id: str, user_id: str) -> None:
    """
    Verify that a session belongs to the given user.
    """
    with _conn() as c:
        row = c.execute("SELECT user_id FROM chat_sessions WHERE id=?", (session_id,)).fetchone()

    if not row or row[0] != user_id:
        raise PermissionError("Session does not belong to this user")


def add_message(session_id: str, role: str, content: str) -> None:
    """
    Append one message to a DB-backed chat session.
    """
    mid = str(uuid.uuid4())
    now = int(time.time())

    with _conn() as c:
        c.execute(
            "INSERT INTO chat_messages(id, session_id, role, content, created_at) VALUES (?,?,?,?,?)",
            (mid, session_id, role, content, now),
        )


def get_messages(session_id: str, limit: int = 12) -> List[Dict[str, Any]]:
    """
    Return the most recent messages for one session in chronological order.
    """
    with _conn() as c:
        rows = c.execute(
            """
            SELECT role, content
            FROM chat_messages
            WHERE session_id=?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()

    rows = rows[::-1]  # Reverse because query fetches newest first; caller wants oldest->newest.
    return [{"role": (r[0] or "").lower(), "content": r[1]} for r in rows]