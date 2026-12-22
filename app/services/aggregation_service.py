# app/services/aggregation_service.py
from __future__ import annotations

from typing import Any, Dict, List


def group_hits_by_page(
    hits: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Group aggregation search hits by logical MediaWiki page.

    Chunk-level FTS matches from the same page are combined so later
    aggregation/extraction works on documents rather than individual chunks.
    """
    grouped: Dict[str, Dict[str, Any]] = {}

    for hit in hits or []:
        payload = hit.get("payload") or {}

        parent_id = str(payload.get("parent_id") or "").strip()
        page_id = str(payload.get("page_id") or "").strip()
        doc_id = str(payload.get("doc_id") or hit.get("id") or "").strip()

        if parent_id:
            page_key = f"parent:{parent_id}"
        elif page_id:
            page_key = f"page:{page_id}"
        elif doc_id:
            page_key = f"doc:{doc_id}"
        else:
            # No stable identifier means we cannot safely aggregate it.
            continue

        if page_key not in grouped:
            grouped[page_key] = {
                "page_key": page_key,
                "parent_id": parent_id or None,
                "page_id": page_id or None,
                "title": payload.get("title") or "",
                "source": payload.get("source") or "",
                "url": payload.get("url") or payload.get("link") or "",
                "chunks": [],
                "content_types": set(),
                "best_lex_score": 0.0,
            }

        page = grouped[page_key]

        content_type = str(
            payload.get("content_type") or "unknown"
        ).strip()

        page["content_types"].add(content_type)

        page["chunks"].append({
            "doc_id": doc_id,
            "text": payload.get("text") or "",
            "content_type": content_type,
            "table_type": payload.get("table_type"),
            "raw_structure": payload.get("raw_structure"),
            "chunk_index": payload.get("chunk_index"),
            "_lex": float(hit.get("_lex") or 0.0),
        })

        page["best_lex_score"] = max(
            float(page["best_lex_score"]),
            float(hit.get("_lex") or 0.0),
        )

    pages = []

    for page in grouped.values():
        page["content_types"] = sorted(page["content_types"])

        page["chunks"].sort(
            key=lambda chunk: (
                0
                if chunk["content_type"] in {
                    "grid_table",
                    "key_value_table",
                    "config",
                }
                else 1,
                int(chunk.get("chunk_index") or 0),
            )
        )

        pages.append(page)

    pages.sort(
        key=lambda page: float(page["best_lex_score"]),
        reverse=True,
    )

    return pages


def split_structured_records(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Legacy fallback for structured chunks that do not have raw_structure.

    Do not use this as the primary aggregation path.

    Current MediaWiki ingestion preserves raw_structure, so new aggregation
    logic should use normalize_structured_rows() instead. This function remains
    temporarily for compatibility with older indexes or malformed records where
    only rendered text is available.
    """
    records: List[Dict[str, Any]] = []

    for page in pages or []:
        page_key = page.get("page_key")
        title = page.get("title") or ""
        source = page.get("source") or ""
        url = page.get("url") or ""

        for chunk in page.get("chunks") or []:
            content_type = str(
                chunk.get("content_type") or ""
            ).strip()

            if content_type not in {
                "grid_table",
                "key_value_table",
                "config",
            }:
                continue

            text = str(chunk.get("text") or "").strip()

            if not text:
                continue

            # Table/config chunks are currently serialized as pipe-separated
            # record-like units.
            parts = [
                part.strip()
                for part in text.split("|")
                if part.strip()
            ]

            for record_index, part in enumerate(parts):
                records.append({
                    "page_key": page_key,
                    "title": title,
                    "source": source,
                    "url": url,
                    "doc_id": chunk.get("doc_id"),
                    "content_type": content_type,
                    "table_type": chunk.get("table_type"),
                    "chunk_index": chunk.get("chunk_index"),
                    "record_index": record_index,
                    "text": part,
                    "_lex": float(chunk.get("_lex") or 0.0),
                })

    return records


def normalize_structured_rows(
    hits: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert MediaWiki raw table structures into a common row representation.

    This does not interpret the meaning of fields. It preserves:
    - row identity
    - row header when available
    - column/value relationships
    - raw cells
    - source/citation metadata

    Tables with incomplete or missing headers are retained rather than guessed.
    """
    records: List[Dict[str, Any]] = []

    for hit in hits or []:
        payload = hit.get("payload") or {}

        raw = payload.get("raw_structure")
        if not isinstance(raw, dict):
            continue

        rows = raw.get("rows")
        if not isinstance(rows, list):
            continue

        table_headers = raw.get("headers") or {}
        table_columns: List[str] = []

        if isinstance(table_headers, dict):
            columns = table_headers.get("columns")
            if isinstance(columns, list):
                table_columns = [
                    str(value).strip()
                    for value in columns
                ]

        for row in rows:
            if not isinstance(row, dict):
                continue

            row_header = str(
                row.get("row_header") or ""
            ).strip()

            raw_cells = row.get("raw_cells")
            if not isinstance(raw_cells, list):
                raw_cells = []

            cells = row.get("cells")
            if not isinstance(cells, list):
                cells = []

            fields: List[Dict[str, Any]] = []

            for cell in cells:
                if not isinstance(cell, dict):
                    continue

                col_index = cell.get("col_index")

                header = str(
                    cell.get("column_header") or ""
                ).strip()

                # Safe fallback to table-level column headers.
                if not header and isinstance(col_index, int):
                    if 0 <= col_index < len(table_columns):
                        header = table_columns[col_index]

                value = str(
                    cell.get("value") or ""
                ).strip()

                fields.append({
                    "col_index": col_index,
                    "header": header,
                    "value": value,
                })

            records.append({
                "doc_id": payload.get("doc_id") or payload.get("id"),
                "parent_id": payload.get("parent_id"),
                "page_id": payload.get("page_id"),
                "rev_id": payload.get("rev_id"),
                "title": payload.get("title") or "",
                "source": payload.get("source") or "",
                "url": payload.get("url") or "",
                "content_type": payload.get("content_type"),
                "table_index": raw.get("table_index"),
                "table_type": raw.get("table_type"),
                "split_part": raw.get("split_part"),
                "split_total": raw.get("split_total"),
                "row_index": row.get("row_index"),
                "row_header": row_header,
                "fields": fields,
                "raw_cells": [
                    str(value).strip()
                    for value in raw_cells
                ],
            })

    return records


def find_rows_by_field_value(
    rows: List[Dict[str, Any]],
    *,
    field_name: str,
    field_value: str,
) -> List[Dict[str, Any]]:
    """
    Return normalized structured rows where a field header matches
    field_name and that field's value contains field_value.

    Matching is case-insensitive and whitespace-normalized.
    """
    field_name_norm = " ".join(
        str(field_name or "").casefold().split()
    )
    field_value_norm = " ".join(
        str(field_value or "").casefold().split()
    )

    if not field_name_norm or not field_value_norm:
        return []

    matched: List[Dict[str, Any]] = []

    for row in rows or []:
        for field in row.get("fields") or []:
            header = " ".join(
                str(field.get("header") or "").casefold().split()
            )
            value = " ".join(
                str(field.get("value") or "").casefold().split()
            )

            if (
                field_name_norm in header
                and field_value_norm in value
            ):
                matched.append(row)
                break

    return matched

def extract_distinct_row_headers(
    rows: List[Dict[str, Any]],
) -> List[str]:
    """
    Return distinct non-empty row headers from normalized structured rows.

    Matching is case-insensitive for deduplication while preserving
    the first-seen original representation.
    """
    seen = set()
    values: List[str] = []

    for row in rows or []:
        raw_value = str(
            row.get("row_header") or ""
        ).strip()

        if not raw_value:
            continue

        normalized = " ".join(
            raw_value.casefold().split()
        )

        if not normalized or normalized in seen:
            continue

        seen.add(normalized)
        values.append(raw_value)

    return values