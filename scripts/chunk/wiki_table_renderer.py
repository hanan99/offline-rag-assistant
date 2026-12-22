# scripts/chunk/wiki_table_renderer.py
from __future__ import annotations

import html
import json
import re
from typing import Any, Dict, List, Optional, Tuple


def clean_rendered_text(value: Any) -> str:
    """
    Clean one rendered table/prose value.
    This is intentionally conservative: it removes markup leaks but does not
    destroy technical values, hostnames, IPs, codes, or contract labels.
    """
    if value is None:
        return ""

    text = str(value)

    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove HTML comments and tags.
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)

    # Convert wiki links: [[target|label]] -> label, [[target]] -> target
    text = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)

    # Convert external links: [https://example.com label] -> label
    text = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://[^\]]+\]", " ", text)

    # Remove simple template leftovers.
    text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.DOTALL)

    # Remove wiki bold/italic markers.
    text = text.replace("'''", "").replace("''", "")

    # Collapse whitespace.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def parse_inline_structure(text: str) -> Optional[Dict[str, Any]]:
    """
    Return parsed structured JSON only if this chunk is exactly a known
    inline structured MediaWiki block.
    """
    if not isinstance(text, str):
        return None

    stripped = text.strip()

    if not (
        stripped.startswith('{"type":"mediawiki_table"')
        or stripped.startswith('{"type": "mediawiki_table"')
        or stripped.startswith('{"type":"mediawiki_config"')
        or stripped.startswith('{"type": "mediawiki_config"')
    ):
        return None

    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, dict):
        return None

    if obj.get("type") not in {"mediawiki_table", "mediawiki_config"}:
        return None

    return obj


def _context_label(table: Dict[str, Any]) -> str:
    table_type = str(table.get("table_type") or "").strip()

    if table_type == "key_value_grid":
        return "tabella chiave-valore"

    columns = []
    headers = table.get("headers")
    if isinstance(headers, dict):
        raw_columns = headers.get("columns", [])
        if isinstance(raw_columns, list):
            columns = [clean_rendered_text(c) for c in raw_columns if clean_rendered_text(c)]

    joined_columns = " ".join(columns).lower()

    if any(marker in joined_columns for marker in ["raci", "responsabile", "accountable", "consultato", "informato"]):
        return "matrice RACI"

    return "tabella"


def _prefix(title: str, section: Optional[str], label: str) -> str:
    parts = [clean_rendered_text(title)]

    if section:
        cleaned_section = clean_rendered_text(section)
        if cleaned_section and cleaned_section.lower() != clean_rendered_text(title).lower():
            parts.append(cleaned_section)

    parts.append(label)

    return " — ".join(part for part in parts if part)


def _render_key_value_table(table: Dict[str, Any], title: str, section: Optional[str]) -> str:
    label = _context_label(table)
    prefix = _prefix(title, section, label)

    pairs: List[str] = []

    items = table.get("items")
    if isinstance(items, dict):
        for key, value in items.items():
            key_text = clean_rendered_text(key)
            value_text = clean_rendered_text(value)
            if key_text and value_text:
                pairs.append(f"{key_text} = {value_text}")

    # Fallback: build pairs from rows if items is missing or incomplete.
    if not pairs:
        rows = table.get("rows", [])
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue

                raw_cells = row.get("raw_cells", [])
                if isinstance(raw_cells, list):
                    non_empty = [clean_rendered_text(c) for c in raw_cells if clean_rendered_text(c)]
                    if len(non_empty) >= 2:
                        pairs.append(f"{non_empty[0]} = {' | '.join(non_empty[1:])}")
                    continue

                cells = row.get("cells", [])
                if isinstance(cells, list):
                    values = [
                        clean_rendered_text(cell.get("value"))
                        for cell in cells
                        if isinstance(cell, dict) and clean_rendered_text(cell.get("value"))
                    ]
                    if len(values) >= 2:
                        pairs.append(f"{values[0]} = {' | '.join(values[1:])}")

    notes = table.get("notes")
    if isinstance(notes, list):
        for note in notes:
            note_text = clean_rendered_text(note)
            if note_text:
                pairs.append(note_text)

    if pairs:
        return f"{prefix}: " + ", ".join(pairs)

    return prefix


def _cell_pairs_for_row(row: Dict[str, Any], columns: List[str]) -> Tuple[str, List[str]]:
    row_header = clean_rendered_text(row.get("row_header"))

    raw_cells = row.get("raw_cells", [])
    cells = row.get("cells", [])

    # Prefer structured cells because they preserve explicit column headers.
    pairs: List[str] = []

    if isinstance(cells, list) and cells:
        for cell in cells:
            if not isinstance(cell, dict):
                continue

            value = clean_rendered_text(cell.get("value"))
            if not value:
                continue

            col_header = clean_rendered_text(cell.get("column_header"))

            # Avoid repeating the row label as a normal value.
            if row_header and value == row_header and not col_header:
                continue

            if col_header:
                pairs.append(f"{col_header}={value}")
            else:
                col_index = cell.get("col_index")
                fallback_header = ""
                if isinstance(col_index, int) and 1 <= col_index <= len(columns):
                    fallback_header = columns[col_index - 1]

                if fallback_header:
                    pairs.append(f"{fallback_header}={value}")
                else:
                    pairs.append(value)

    # Fallback for rows where structured cells are missing.
    if not pairs and isinstance(raw_cells, list):
        cleaned = [clean_rendered_text(c) for c in raw_cells]
        cleaned = [c for c in cleaned if c]

        if cleaned:
            if not row_header:
                row_header = cleaned[0]

            data_values = cleaned[1:] if row_header and cleaned[0] == row_header else cleaned

            for idx, value in enumerate(data_values):
                header = columns[idx] if idx < len(columns) else ""
                if header:
                    pairs.append(f"{header}={value}")
                else:
                    pairs.append(value)

    if not row_header:
        row_index = row.get("row_index")
        row_header = f"Row {row_index}" if row_index is not None else "Row"

    return row_header, pairs


def _render_grid_table(table: Dict[str, Any], title: str, section: Optional[str]) -> str:
    label = _context_label(table)
    prefix = _prefix(title, section, label)

    headers = table.get("headers", {})
    columns: List[str] = []

    if isinstance(headers, dict):
        raw_columns = headers.get("columns", [])
        if isinstance(raw_columns, list):
            columns = [clean_rendered_text(c) for c in raw_columns if clean_rendered_text(c)]

    rendered_rows: List[str] = []
    rows = table.get("rows", [])

    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue

            row_header, pairs = _cell_pairs_for_row(row, columns)

            if pairs:
                rendered_rows.append(f"{row_header}: " + ", ".join(pairs))
            else:
                rendered_rows.append(row_header)

    if rendered_rows:
        return f"{prefix}: " + " | ".join(rendered_rows)

    return prefix


def _render_config(config: Dict[str, Any], title: str, section: Optional[str]) -> str:
    prefix = _prefix(title, section, "configurazione")

    lines = config.get("lines")
    if isinstance(lines, list):
        cleaned_lines = [clean_rendered_text(line) for line in lines if clean_rendered_text(line)]
        if cleaned_lines:
            return f"{prefix}:\n" + "\n".join(cleaned_lines)

    text = clean_rendered_text(config.get("text"))
    if text:
        return f"{prefix}:\n{text}"

    return prefix


def render_structure_to_text(
    obj: Dict[str, Any],
    title: str,
    section: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Return:
    - rendered text for embedding/LLM
    - content_type for payload filtering
    """
    obj_type = obj.get("type")

    if obj_type == "mediawiki_config":
        return _render_config(obj, title, section), "config"

    if obj_type != "mediawiki_table":
        return clean_rendered_text(json.dumps(obj, ensure_ascii=False)), "structured"

    table_type = str(obj.get("table_type") or "grid")

    if table_type == "key_value_grid":
        return _render_key_value_table(obj, title, section), "key_value_table"

    return _render_grid_table(obj, title, section), "grid_table"


def prepare_chunk_text_and_payload(
    chunk_text: str,
    title: str,
    section: Optional[str] = None,
) -> Tuple[str, Optional[Dict[str, Any]], str]:
    """
    Convert chunk text before building the final JSONL chunk.
    Returns:
    - text: clean human-readable text
    - raw_structure: original parsed table/config JSON, if this was structured
    - content_type: prose / key_value_table / grid_table / config
    """
    obj = parse_inline_structure(chunk_text)
    if obj is None:
        return clean_rendered_text(chunk_text), None, "prose"
    rendered_text, content_type = render_structure_to_text(
        obj=obj,
        title=title,
        section=section,
    )
    return rendered_text, obj, content_type  # ✅ REMOVE the clean_rendered_text() wrapper