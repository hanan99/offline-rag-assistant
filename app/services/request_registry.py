"""
Shared, multi-worker-safe request registry and background-job controller for chat requests.

Uses SQLite (WAL mode) instead of an in-memory dict, so multiple gunicorn
worker processes (-w 4+) can all create, read, and update the same request
records — fixing the bug where /chat/start and /chat/result landed on
different worker processes with no shared state.

Futures are kept in a per-process, in-memory dict (not shared) since a
Future object cannot be serialized. Cross-worker cancellation still works
correctly via the cooperative "cancel_requested" status flag, which IS
shared through SQLite and checked inside the running job via is_cancelled().
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, Optional

DB_PATH = os.getenv("REQUEST_REGISTRY_DB_PATH", "/state/request_registry.sqlite")

# Each worker process keeps its own thread pool of 1 -- jobs submitted by
# THIS process run here. Other processes read/write status via SQLite.
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-job")

# Local-only map of request_id -> Future, for cancelling a not-yet-started
# job when the cancel request happens to land on the same worker.
_LOCAL_FUTURES: Dict[str, Future] = {}
_LOCAL_LOCK = threading.Lock()


def _get_con() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=30, isolation_level=None)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA busy_timeout=30000;")
    con.row_factory = sqlite3.Row
    return con


def _init_db() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = _get_con()
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                q TEXT,
                scope TEXT,
                session_id TEXT,
                result_json TEXT,
                error TEXT,
                created_at REAL,
                started_at REAL,
                finished_at REAL,
                cancel_requested_at REAL
            );
        """)
        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_requests_created_at
            ON requests(created_at);
        """)
    finally:
        con.close()


_init_db()


def _row_to_item(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "request_id": row["request_id"],
        "status": row["status"],
        "q": row["q"],
        "scope": row["scope"],
        "session_id": row["session_id"],
        "result": json.loads(row["result_json"]) if row["result_json"] else None,
        "error": row["error"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "cancel_requested_at": row["cancel_requested_at"],
    }


def create_request(q: str, scope: Optional[str], session_id: Optional[str]) -> str:
    rid = str(uuid.uuid4())
    now = time.time()

    con = _get_con()
    try:
        con.execute(
            """
            INSERT INTO requests
                (request_id, status, q, scope, session_id, result_json, error,
                 created_at, started_at, finished_at, cancel_requested_at)
            VALUES (?, 'queued', ?, ?, ?, NULL, NULL, ?, NULL, NULL, NULL)
            """,
            (rid, q, scope, session_id, now),
        )
    finally:
        con.close()

    return rid


def get_request(request_id: str) -> Optional[Dict[str, Any]]:
    con = _get_con()
    try:
        row = con.execute(
            "SELECT * FROM requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        if not row:
            return None
        return _row_to_item(row)
    finally:
        con.close()


def set_future(request_id: str, future: Future) -> bool:
    # Futures live only in this process's memory -- used for best-effort
    # local cancellation of not-yet-started jobs on the SAME worker.
    with _LOCAL_LOCK:
        _LOCAL_FUTURES[request_id] = future
    return True


def mark_running(request_id: str) -> bool:
    con = _get_con()
    try:
        row = con.execute(
            "SELECT status FROM requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        if not row:
            return False

        if row["status"] in ("cancel_requested", "cancelled"):
            con.execute(
                "UPDATE requests SET status='cancelled', finished_at=COALESCE(finished_at, ?) WHERE request_id=?",
                (time.time(), request_id),
            )
            return False

        con.execute(
            "UPDATE requests SET status='running', started_at=COALESCE(started_at, ?) WHERE request_id=?",
            (time.time(), request_id),
        )
        return True
    finally:
        con.close()


def mark_done(request_id: str, result: Dict[str, Any]) -> bool:
    con = _get_con()
    try:
        row = con.execute(
            "SELECT status FROM requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        if not row:
            return False

        result_json = json.dumps(result)
        now = time.time()

        if row["status"] in ("cancel_requested", "cancelled"):
            con.execute(
                "UPDATE requests SET status='cancelled', result_json=?, finished_at=? WHERE request_id=?",
                (result_json, now, request_id),
            )
        else:
            con.execute(
                "UPDATE requests SET status='done', result_json=?, finished_at=? WHERE request_id=?",
                (result_json, now, request_id),
            )

        return True
    finally:
        con.close()
        with _LOCAL_LOCK:
            _LOCAL_FUTURES.pop(request_id, None)


def mark_error(request_id: str, message: str) -> bool:
    con = _get_con()
    try:
        row = con.execute(
            "SELECT status FROM requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        if not row:
            return False

        now = time.time()
        msg = (message or "unknown error").strip()

        if row["status"] in ("cancel_requested", "cancelled"):
            con.execute(
                "UPDATE requests SET status='cancelled', error=?, finished_at=? WHERE request_id=?",
                (msg, now, request_id),
            )
        else:
            con.execute(
                "UPDATE requests SET status='error', error=?, finished_at=? WHERE request_id=?",
                (msg, now, request_id),
            )

        return True
    finally:
        con.close()
        with _LOCAL_LOCK:
            _LOCAL_FUTURES.pop(request_id, None)


def cancel_request(request_id: str) -> bool:
    con = _get_con()
    try:
        row = con.execute(
            "SELECT status FROM requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        if not row:
            return False

        current = row["status"]
        if current in ("done", "error", "cancelled"):
            return True

        now = time.time()
        con.execute(
            "UPDATE requests SET cancel_requested_at=COALESCE(cancel_requested_at, ?) WHERE request_id=?",
            (now, request_id),
        )

        # Best-effort local cancellation if the queued job's Future happens
        # to live in THIS worker process.
        if current == "queued":
            with _LOCAL_LOCK:
                fut = _LOCAL_FUTURES.get(request_id)
            if fut is not None and fut.cancel():
                con.execute(
                    "UPDATE requests SET status='cancelled', finished_at=? WHERE request_id=?",
                    (now, request_id),
                )
                return True

        con.execute(
            "UPDATE requests SET status='cancel_requested' WHERE request_id=?",
            (request_id,),
        )
        return True
    finally:
        con.close()


def is_cancelled(request_id: Optional[str]) -> bool:
    if not request_id:
        return False

    con = _get_con()
    try:
        row = con.execute(
            "SELECT status FROM requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        if not row:
            return False
        return row["status"] in ("cancel_requested", "cancelled")
    finally:
        con.close()