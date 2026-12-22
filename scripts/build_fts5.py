#!/usr/bin/env python3
# scripts/build_fts5.py

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict

import requests


QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/")
COLLECTION = os.getenv("QDRANT_COLLECTION", "").strip()
OUTPUT_PATH = Path(
    os.getenv("LEXICAL_DB_PATH", "/data/export/lexical.sqlite")
)

PAGE_SIZE = int(os.getenv("FTS_BUILD_PAGE_SIZE", "1000"))
REQUEST_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "20"))



def compact_metadata(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Preserve all useful retrieval/filtering metadata.

    Large fields already stored separately in the FTS table are excluded
    to avoid unnecessary duplication.
    """
    meta: Dict[str, Any] = {}

    # Preserve nested metadata first.
    nested = payload.get("meta")
    if not isinstance(nested, dict):
        nested = payload.get("metadata")

    if isinstance(nested, dict):
        meta.update(nested)

    # These are already stored as dedicated FTS columns, or are containers.
    exclude_fields = {
        "title",
        "text",
        "source",
        "url",
        "link",
        "meta",
        "metadata",
    }

    for key, value in payload.items():
        if key in exclude_fields:
            continue

        if value is not None:
            meta[key] = value

    return meta


def main() -> None:
    if not COLLECTION:
        raise RuntimeError("QDRANT_COLLECTION is not configured")

    print("Building SQLite FTS5 index")
    print(f"Qdrant:     {QDRANT_URL}")
    print(f"Collection: {COLLECTION}")
    print(f"Output:     {OUTPUT_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Build into a temporary database first.
    # The working lexical.sqlite is replaced only after a successful build.
    temp_path = OUTPUT_PATH.with_suffix(
        OUTPUT_PATH.suffix + ".building"
    )

    if temp_path.exists():
        temp_path.unlink()

    session = requests.Session()

    # ------------------------------------------------------------
    # Read collection size
    # ------------------------------------------------------------
    response = session.get(
        f"{QDRANT_URL}/collections/{COLLECTION}",
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    collection_info = response.json().get("result", {})
    expected_count = int(collection_info.get("points_count") or 0)

    print(f"Expected points: {expected_count:,}")

    # ------------------------------------------------------------
    # Create temporary FTS database
    # ------------------------------------------------------------
    conn = sqlite3.connect(str(temp_path))

    try:
        cursor = conn.cursor()

        # Good balance for a disposable build database.
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA temp_store=MEMORY")

        cursor.execute(
            """
            CREATE VIRTUAL TABLE docs_fts USING fts5(
                title,
                text,
                source UNINDEXED,
                doc_id UNINDEXED,
                url UNINDEXED,
                meta_json UNINDEXED,
                tokenize='unicode61 remove_diacritics 2'
            )
            """
        )
        conn.commit()

        # --------------------------------------------------------
        # Qdrant cursor-based pagination
        # --------------------------------------------------------
        scroll_url = (
            f"{QDRANT_URL}/collections/"
            f"{COLLECTION}/points/scroll"
        )

        offset = None
        inserted = 0

        while True:
            body: Dict[str, Any] = {
                "limit": PAGE_SIZE,
                "with_payload": True,
                "with_vector": False,
            }

            if offset is not None:
                body["offset"] = offset

            response = session.post(
                scroll_url,
                json=body,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()

            result = response.json().get("result", {}) or {}
            points = result.get("points", []) or []

            if not points:
                break

            rows = []

            for point in points:
                payload = point.get("payload") or {}

                point_id = point.get("id")
                doc_id = (
                    payload.get("id")
                    or point_id
                    or ""
                )

                url = (
                    payload.get("url")
                    or payload.get("link")
                    or ""
                )

                metadata = compact_metadata(payload)

                rows.append(
                    (
                        str(payload.get("title") or ""),
                        str(payload.get("text") or ""),
                        str(payload.get("source") or ""),
                        str(doc_id),
                        str(url),
                        json.dumps(
                            metadata,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    )
                )

            cursor.executemany(
                """
                INSERT INTO docs_fts
                    (title, text, source, doc_id, url, meta_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

            conn.commit()

            inserted += len(rows)

            print(
                f"\rIndexed: {inserted:,} / {expected_count:,}",
                end="",
                flush=True,
            )

            offset = result.get("next_page_offset")

            if offset is None:
                break

        print()

        # --------------------------------------------------------
        # Validate built database
        # --------------------------------------------------------
        actual_count = cursor.execute(
            "SELECT COUNT(*) FROM docs_fts"
        ).fetchone()[0]

        print(f"FTS rows:        {actual_count:,}")
        print(f"Qdrant expected: {expected_count:,}")

        if actual_count == 0:
            raise RuntimeError("FTS build produced zero rows")

        # If ingestion is running concurrently, a very small difference
        # can occur. Large differences mean the build is incomplete.
        difference = abs(actual_count - expected_count)

        if difference > max(100, int(expected_count * 0.001)):
            raise RuntimeError(
                "FTS/Qdrant count mismatch is too large: "
                f"{actual_count:,} vs {expected_count:,}"
            )

        # Basic integrity check.
        integrity = cursor.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if integrity != "ok":
            raise RuntimeError(
                f"SQLite integrity check failed: {integrity}"
            )

    finally:
        conn.close()

    # ------------------------------------------------------------
    # Atomic replacement
    # ------------------------------------------------------------
    os.replace(temp_path, OUTPUT_PATH)

    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)

    print(f"Database size: {size_mb:.1f} MB")
    print("FTS5 build completed successfully")


if __name__ == "__main__":
    main()