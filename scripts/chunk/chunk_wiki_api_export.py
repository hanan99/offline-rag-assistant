#!/usr/bin/env python3
# scripts/chunk/chunk_wiki_api_export.py
"""
Run the with this code in Terminal

python3 scripts/chunk/chunk_wiki_api_export.py \
  --in data/export/Wikis_combined_2026-08-24.jsonl\
  --out data/export/Chunked/wiki_all_merged_2026-08-24.chunked.jsonl \
  --state data/export/state/wiki_all_merged_2026-08-24.chunk.state.json \
  --max-chars 700 \
  --overlap-chars 120 \
  --save-every 50 \
  --min-chunk-chars 100

"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List
from wiki_table_renderer import prepare_chunk_text_and_payload



def log(message: str) -> None:
    """
    Print progress to stderr so normal output files stay clean.
    """
    print(message, file=sys.stderr, flush=True)


def load_records(path: str) -> List[Dict[str, Any]]:
    """
    Load either:
    - JSON array file
    - JSONL file

    Returns:
        List of page-level MediaWiki export records.
    """
    with open(path, "r", encoding="utf-8") as f:
        first_non_ws = ""
        while True:
            ch = f.read(1)
            if not ch:
                break
            if not ch.isspace():
                first_non_ws = ch
                break

        f.seek(0)

        if first_non_ws == "[":
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("Expected a JSON array at top level.")
            return data

        records: List[Dict[str, Any]] = []
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e: 
                raise ValueError(f"Invalid JSONL at line {line_no}: {e}") from e
        return records


def normalize_text(text: str) -> str:
    """
    Light normalization before chunking.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    """
    Lightweight token estimate for chunking decisions.

    We avoid loading a tokenizer here because this script should stay simple
    and fast. For Italian/English enterprise text, this is good enough for
    deciding whether a table is small or large.
    """
    if not text:
        return 0

    # Count words, numbers, IP fragments, symbols/codes reasonably.
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def is_inline_table_block(block: str) -> bool:
    """
    Detect inline MediaWiki table JSON blocks inserted by the exporter.

    These blocks should not be split, because splitting them would break
    the table structure and make it harder for the LLM to understand.
    """
    block = block.strip()
    return (
        block.startswith('{"type":"mediawiki_table"')
        or block.startswith('{"type": "mediawiki_table"')
    )


def is_inline_structured_block(block: str) -> bool:
    """
    Detect structured JSON blocks that should not receive text overlap.
    """
    block = block.strip()
    return (
        block.startswith('{"type":"mediawiki_table"')
        or block.startswith('{"type": "mediawiki_table"')
        or block.startswith('{"type":"mediawiki_config"')
        or block.startswith('{"type": "mediawiki_config"')
    )

def _collect_table_text_values(value: Any) -> List[str]:
    """
    Recursively collect string values from a parsed table/config JSON object.
    Used for detecting and splitting large config-like chunks.
    """
    values: List[str] = []

    if isinstance(value, str):
        if value.strip():
            values.append(value.strip())

    elif isinstance(value, list):
        for item in value:
            values.extend(_collect_table_text_values(item))

    elif isinstance(value, dict):
        for item in value.values():
            values.extend(_collect_table_text_values(item))

    return values



def looks_like_business_lookup_table(obj: Dict[str, Any], title: str = "") -> bool:
    """
    Detect business/customer lookup tables.

    These tables must stay as mediawiki_table because the answer depends on:
    row = customer/company
    column = field/role/service
    value = answer

    This is general: it works for contract tables from any year, not only 2026.
    """
    if obj.get("type") != "mediawiki_table":
        return False

    title_l = (title or "").lower()

    headers = obj.get("headers", {})
    columns: List[str] = []

    if isinstance(headers, dict):
        raw_columns = headers.get("columns", [])
        if isinstance(raw_columns, list):
            columns = [str(c).strip().lower() for c in raw_columns if str(c).strip()]

    rows = obj.get("rows", [])
    if not isinstance(rows, list) or not rows:
        return False

    table_text_l = json.dumps(obj, ensure_ascii=False).lower()
    header_text_l = " ".join(columns)

    business_markers = [
        "cliente",
        "customer",
        "commerciale",
        "contratto",
        "contratti",
        "contract",
        "numero contratto",
        "control room",
        "backup room",
        "security room",
        "servizi",
        "servizio",
        "orari",
        "giorni di servizio",
        "monitoraggio",
        "scadenza",
        "offerta",
        "ordine",
        "template",
        "note stato",
        "conferma",
    ]

    header_hits = sum(1 for m in business_markers if m in header_text_l)
    table_hits = sum(1 for m in business_markers if m in table_text_l or m in title_l)

    # Strong signal: business headers.
    if header_hits >= 2:
        return True

    # General contract/customer lookup table signal.
    if table_hits >= 4 and len(rows) >= 2:
        return True

    # A table with many rows and business-like first column should stay table.
    first_col_values = []
    for row in rows[:20]:
        if not isinstance(row, dict):
            continue
        raw_cells = row.get("raw_cells", [])
        if isinstance(raw_cells, list) and raw_cells:
            first = str(raw_cells[0]).strip().lower()
            if first:
                first_col_values.append(first)

    if len(first_col_values) >= 5 and any(
        marker in table_text_l
        for marker in ["commerciale", "cliente", "customer", "contratto", "contract"]
    ):
        return True

    return False


def looks_like_config_block(block: str, title: str = "") -> bool:
    try:
        obj = json.loads(block)
    except json.JSONDecodeError:
        return False

    if looks_like_business_lookup_table(obj, title):
        return False

    title_l = (title or "").lower()
    table_text_l = json.dumps(obj, ensure_ascii=False).lower()

    # 1. Protect contract/customer lookup tables first.
    contract_table_markers = [
        "contratti",
        "contratto",
        "cliente",
        "commerciale",
        "control room",
        "backup room",
        "security room",
        "servizi ios",
        "orari e giorni di servizio",
        "scadenza attuale",
        "documenti offerta",
        "template contratto",
    ]

    contract_hits = sum(
        1 for marker in contract_table_markers
        if marker in table_text_l or marker in title_l
    )

    if contract_hits >= 3:
        return False

    values = _collect_table_text_values(obj)
    text = "\n".join(values)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False

    # 2. Strong config evidence.
    strong_patterns = [
        r"^(add|set|bind|unbind|rm|unset|show|enable|disable)\s+",
        r"\b(lb|cs|ssl|vpn|aaa|dns|gslb|serviceGroup|responder|rewrite|policy|vserver|certKey)\b",
        r"\bNetScaler\b",
        r"\bCitrix\s+ADC\b",
        r"\bns\.conf\b",
        r"\b(interface|hostname|route|gateway|subnet|vlan|nat|firewall|acl)\b",
        r"\b(listen|upstream|server_name|proxy_pass|location\s+/)\b",
        r"^\s*[A-Za-z0-9_.-]+\s*=\s*.+",
    ]

    # 3. Weak config words. Keep them, but do not trust them alone.
    weak_patterns = [
        r"\bconfig\b",
        r"\bconfiguration\b",
        r"\bserver\b",
        r"\bservice\b",
    ]

    strong_hits = 0
    weak_hits = 0

    for line in lines:
        if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in strong_patterns):
            strong_hits += 1
        elif any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in weak_patterns):
            weak_hits += 1

    title_config_hint = any(
        marker in title_l
        for marker in ["config", "configuration", "nsconf", "ns.conf", "netscaler", "citrix adc"]
    )

    # Strong title + some evidence is enough.
    if title_config_hint and (strong_hits >= 1 or weak_hits >= 3):
        return True

    # Real config dumps usually have repeated strong command/network patterns.
    if strong_hits >= 3:
        return True

    # Many weak words alone are not enough unless there is at least some strong evidence.
    if strong_hits >= 1 and weak_hits >= 5:
        return True

    # Ratio rule for long dumps.
    if len(lines) >= 15 and strong_hits / len(lines) >= 0.15:
        return True

    return False


def has_oversized_table_row(block: str, max_chars: int) -> bool:
    """
    Detect tables where at least one row is too large to fit into max_chars.

    This is important because split_table_block_by_rows() must not split inside
    a row. If a single row is huge, we need to route the table to the config/text
    splitter instead.
    """
    try:
        obj = json.loads(block)
    except json.JSONDecodeError:
        return False

    if obj.get("type") != "mediawiki_table":
        return False

    rows = obj.get("rows", [])
    if not isinstance(rows, list):
        return False

    for row in rows:
        row_text = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        if len(row_text) > max_chars:
            return True

    return False


def split_config_block(block: str, max_chars: int, overlap_chars: int) -> List[str]:
    """
    Split a huge config-like table into smaller config chunks.

    Rules:
    - Prefer config command boundaries.
    - If one config line is still too large, split it by character windows.
    - Avoid recursively duplicating the same table values too many times.
    """
    try:
        obj = json.loads(block)
    except json.JSONDecodeError:
        return [block]

    def collect_config_values_from_table(table_obj: Dict[str, Any]) -> List[str]:
        """
        For table JSON, prefer raw_cells from rows.
        This avoids collecting the same value multiple times from:
        rows -> cells -> value and rows -> raw_cells.
        """
        values: List[str] = []

        rows = table_obj.get("rows", [])
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue

                raw_cells = row.get("raw_cells")
                if isinstance(raw_cells, list):
                    for cell in raw_cells:
                        cell_text = str(cell).strip()
                        if cell_text:
                            values.append(cell_text)
                    continue

                cells = row.get("cells")
                if isinstance(cells, list):
                    for cell in cells:
                        if isinstance(cell, dict):
                            value = str(cell.get("value", "")).strip()
                            if value:
                                values.append(value)

        if values:
            return values

        return _collect_table_text_values(table_obj)

    def split_long_line(line: str) -> List[str]:
        """
        Split one oversized config line safely.

        First try to insert breaks before common config commands.
        If it is still too long, split by character windows with overlap.
        """
        line = line.strip()
        if not line:
            return []

        # Add line breaks before common NetScaler/config commands.
        line = re.sub(
            r"\s+(?=(add|set|bind|unbind|rm|unset|show|enable|disable)\s+)",
            "\n",
            line,
            flags=re.IGNORECASE,
        )

        command_parts = [part.strip() for part in line.splitlines() if part.strip()]
        final_parts: List[str] = []

        for part in command_parts:
            if len(part) <= max_chars:
                final_parts.append(part)
                continue

            start = 0
            while start < len(part):
                end = start + max_chars
                piece = part[start:end].strip()

                if piece:
                    final_parts.append(piece)

                if end >= len(part):
                    break

                start = max(0, end - overlap_chars)

        return final_parts

    values = collect_config_values_from_table(obj)
    raw_text = "\n".join(values)

    # Normalize escaped/newline-like separators often found in exported configs.
    raw_text = raw_text.replace("\\r\\n", "\n")
    raw_text = raw_text.replace("\\n", "\n")
    raw_text = raw_text.replace("\\r", "\n")
    raw_text = re.sub(
        r"\s*;\s*(?=(add|set|bind|unbind|rm|unset|show|enable|disable)\s+)",
        "\n",
        raw_text,
        flags=re.IGNORECASE,
    )
    raw_text = re.sub(
        r"\s+(?=(add|set|bind|unbind|rm|unset|show|enable|disable)\s+)",
        "\n",
        raw_text,
        flags=re.IGNORECASE,
    )

    original_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not original_lines:
        return [block]

    # Expand huge one-line configs into smaller lines/pieces.
    lines: List[str] = []
    for line in original_lines:
        if len(line) > max_chars:
            lines.extend(split_long_line(line))
        else:
            lines.append(line)

    if not lines:
        return [block]

    chunks_lines: List[List[str]] = []
    current_lines: List[str] = []

    def build_config_chunk(
        lines_part: List[str],
        part_index: int,
        part_total: int | None = None,
    ) -> str:
        config_obj: Dict[str, Any] = {
            "type": "mediawiki_config",
            "config_type": "detected_config",
            "source_table_index": obj.get("table_index"),
            "lines": lines_part,
            "text": "\n".join(lines_part),
            "split_part": part_index,
        }

        if part_total is not None:
            config_obj["split_total"] = part_total

        return json.dumps(config_obj, ensure_ascii=False, separators=(",", ":"))

    for line in lines:
        candidate = current_lines + [line]
        candidate_text = build_config_chunk(candidate, part_index=1)

        if len(candidate_text) <= max_chars:
            current_lines = candidate
            continue

        if current_lines:
            chunks_lines.append(current_lines)
            current_lines = [line]
        else:
            # This should now be rare, but keep a final fallback.
            chunks_lines.append([line])
            current_lines = []

    if current_lines:
        chunks_lines.append(current_lines)

    total_parts = len(chunks_lines)

    return [
        build_config_chunk(lines_part, part_index=i, part_total=total_parts)
        for i, lines_part in enumerate(chunks_lines, start=1)
    ]



def split_table_block_by_rows(
    block: str,
    max_rendered_tokens: int,
    title: str = "",
) -> List[str]:
    """
    Split one inline mediawiki_table JSON block into smaller valid JSON blocks.

    New rule:
    - First render the full table.
    - If the rendered table fits max_rendered_tokens, keep it as one chunk.
    - Only split large rendered tables.
    - Split only at row boundaries.
    - Keep column headers in every split.
    - Add split_part and split_total metadata.
    """
    block = block.strip()

    try:
        table = json.loads(block)
    except json.JSONDecodeError:
        return [block]

    if table.get("type") != "mediawiki_table":
        return [block]

    rows = table.get("rows", [])
    if not isinstance(rows, list) or not rows:
        return [block]

    # First check the rendered full table, not the raw JSON length.
    rendered_full, _, _ = prepare_chunk_text_and_payload(
        chunk_text=block,
        title=title,
        section=None,
    )

    if estimate_tokens(rendered_full) <= max_rendered_tokens:
        return [block]

    table_type = table.get("table_type", "grid")

    def rebuild_helpers(rows_part: List[Dict[str, Any]]) -> Dict[str, Any]:
        items: Dict[str, str] = {}
        notes: List[str] = []
        row_headers: List[str] = []

        for row in rows_part:
            row_header = row.get("row_header")
            if row_header:
                row_headers.append(str(row_header))

            raw_cells = row.get("raw_cells", [])
            if not isinstance(raw_cells, list):
                continue

            non_empty = [
                str(cell).strip()
                for cell in raw_cells
                if str(cell).strip()
            ]

            if len(non_empty) >= 2:
                key = non_empty[0]
                value = " | ".join(non_empty[1:]).strip()

                if key and value:
                    items[key] = value
                elif key:
                    notes.append(key)

            elif len(non_empty) == 1:
                notes.append(non_empty[0])

        return {
            "items": items,
            "notes": notes,
            "row_headers": row_headers,
        }

    def build_table(
        rows_part: List[Dict[str, Any]],
        part_index: int,
        part_total: int | None = None,
    ) -> str:
        helpers = rebuild_helpers(rows_part)

        original_headers = table.get("headers", {})
        if isinstance(original_headers, dict):
            headers = {
                # Keep all column headers in every split.
                "columns": original_headers.get("columns", []),
                # Keep only row headers that are inside this split.
                "rows": helpers["row_headers"],
            }
        else:
            headers = original_headers

        obj: Dict[str, Any] = {
            "type": "mediawiki_table",
            "table_index": table.get("table_index"),
            "table_type": table_type,
            "headers": headers,
            "rows": rows_part,
            "row_count": len(rows_part),
            "split_part": part_index,
        }

        if part_total is not None:
            obj["split_total"] = part_total

        if table_type == "key_value_grid":
            obj["items"] = helpers["items"]
            obj["notes"] = helpers["notes"]

        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    chunks_rows: List[List[Dict[str, Any]]] = []
    current_rows: List[Dict[str, Any]] = []

    for row in rows:
        candidate_rows = current_rows + [row]
        candidate_json = build_table(candidate_rows, part_index=1)

        candidate_rendered, _, _ = prepare_chunk_text_and_payload(
            chunk_text=candidate_json,
            title=title,
            section=None,
        )

        if estimate_tokens(candidate_rendered) <= max_rendered_tokens:
            current_rows = candidate_rows
            continue

        if current_rows:
            chunks_rows.append(current_rows)
            current_rows = [row]
        else:
            # One row alone is larger than the token limit.
            # Keep it as one row chunk; do not split inside a row.
            chunks_rows.append([row])
            current_rows = []

    if current_rows:
        chunks_rows.append(current_rows)

    total_parts = len(chunks_rows)

    return [
        build_table(rows_part, part_index=i, part_total=total_parts)
        for i, rows_part in enumerate(chunks_rows, start=1)
    ]



def split_into_blocks(text: str) -> List[str]:
    """
    Split text into paragraph-like blocks.
    Keeps sections and TABLE blocks as part of normal block flow.
    """
    text = normalize_text(text)
    if not text:
        return []

    blocks = re.split(r"\n\s*\n", text)
    return [b.strip() for b in blocks if b.strip()]



def pack_blocks_into_chunks(
    blocks: List[str],
    max_chars: int,
    overlap_chars: int,
    title: str = "",
) -> List[str]:
    """
    Pack blocks into chunks.

    Rules:
    - Normal text chunks can overlap by overlap_chars.
    - Inline mediawiki_table JSON blocks are never split.
    - If a table JSON block is bigger than max_chars, it is split by complete rows.
    """
    chunks: List[str] = []
    current = ""

    def flush_current() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Keep table JSON complete unless the rendered table is truly too large.
        if is_inline_table_block(block):
            flush_current()

            # Config-like tables are special: keep the old config splitter because
            # config dumps can be extremely long and command-like.
            if looks_like_config_block(block, title):
                rendered_config, _, _ = prepare_chunk_text_and_payload(
                    chunk_text=block,
                    title=title,
                    section=None,
                )

                if estimate_tokens(rendered_config) <= 600:
                    chunks.append(block)
                else:
                    chunks.extend(split_config_block(block, max_chars, overlap_chars))

            else:
                # Normal tables: split based on rendered text, not raw JSON size.
                chunks.extend(
                    split_table_block_by_rows(
                        block=block,
                        max_rendered_tokens=600,
                        title=title,
                    )
                )

            continue

        # Split only normal text blocks if they are too large.
        if len(block) > max_chars:
            flush_current()

            start = 0
            while start < len(block):
                end = start + max_chars
                piece = block[start:end].strip()

                if piece:
                    chunks.append(piece)

                if end >= len(block):
                    break

                start = max(0, end - overlap_chars)

            continue

        candidate = block if not current else current + "\n\n" + block

        if len(candidate) <= max_chars:
            current = candidate
        else:
            flush_current()
            current = block

    flush_current()

    # Add overlap only between normal text chunks.
    # Do not add overlap before/after table JSON chunks, because then the table
    # chunk would no longer be clean JSON.
    if overlap_chars > 0 and len(chunks) > 1:
        overlapped: List[str] = []

        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
                continue

            if is_inline_structured_block(chunk):
                overlapped.append(chunk)
                continue

            prev = chunks[i - 1]

            if is_inline_structured_block(prev):
                overlapped.append(chunk)
                continue

            prefix = prev[-overlap_chars:].strip()

            if prefix:
                overlapped.append((prefix + "\n\n" + chunk).strip())
            else:
                overlapped.append(chunk)

        chunks = overlapped

    return chunks


def build_chunk_record(
    page_record: Dict[str, Any],
    chunk_text: str,
    chunk_index: int,
    chunk_total: int,
) -> Dict[str, Any]:
    """
    Create one chunk-level record from one page-level record.

    Important:
    - Prose chunks keep normal cleaned text.
    - Table/config chunks are rendered into human-readable text.
    - The original structured JSON is preserved in raw_structure.
    """
    base_id = page_record.get("id")
    meta = dict(page_record.get("meta", {}))
    title = str(page_record.get("title") or "")

    rendered_text, raw_structure, content_type = prepare_chunk_text_and_payload(
        chunk_text=chunk_text,
        title=title,
        section=None,
    )

    meta.update(
        {
            "chunk_index": chunk_index,
            "chunk_total": chunk_total,
            "chunk_chars": len(rendered_text),
            "content_type": content_type,
        }
    )

    if raw_structure is not None:
        meta.update(
            {
                "table_index": raw_structure.get("table_index"),
                "table_type": raw_structure.get("table_type"),
                "split_part": raw_structure.get("split_part"),
                "split_total": raw_structure.get("split_total"),
            }
        )

    record = {
        "id": f"{base_id}#chunk-{chunk_index:04d}",
        "source": page_record.get("source"),
        "parent_id": page_record.get("parent_id"),
        "ticket_id": page_record.get("ticket_id"),
        "ticket_number": page_record.get("ticket_number"),
        "title": page_record.get("title"),
        "text": rendered_text,
        "content_type": content_type,
        "created": page_record.get("created"),
        "page_id": page_record.get("page_id"),
        "rev_id": page_record.get("rev_id"),
        "record_type": "mediawiki_page_chunk",
        "page_record_type": page_record.get("record_type"),
        "table_count": page_record.get("table_count", 0),
        "meta": meta,
        "url": page_record.get("url"),
    }

    if raw_structure is not None:
        record["raw_structure"] = raw_structure

    return record

def chunk_record(
    page_record: Dict[str, Any],
    max_chars: int,
    overlap_chars: int,
) -> List[Dict[str, Any]]:
    """
    Split one MediaWiki page record into chunk records.
    """
    text = normalize_text(page_record.get("text", ""))
    if not text:
        return []

    blocks = split_into_blocks(text)
    if not blocks:
        return []

    chunk_texts = pack_blocks_into_chunks(
        blocks=blocks,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        title=str(page_record.get("title") or ""),
    )
    total = len(chunk_texts)

    out: List[Dict[str, Any]] = []
    for idx, chunk_text in enumerate(chunk_texts, start=1):
        out.append(build_chunk_record(page_record, chunk_text, idx, total))
    return out


def load_state(path: str) -> Dict[str, Any]:
    """
    Load resumable state file if it exists.
    """
    if not os.path.exists(path):
        return {
            "next_page_index": 0,
            "pages_done": 0,
            "chunks_written": 0,
        }

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(path: str, state: Dict[str, Any]) -> None:
    """
    Save resumable state atomically.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable MediaWiki export chunker."
    )
    parser.add_argument(
        "--in",
        dest="input_path",
        required=True,
        help="Input MediaWiki export file (JSON array or JSONL).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output chunked JSONL file.",
    )
    parser.add_argument(
        "--state",
        required=True,
        help="Path to resumable state JSON file.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=2500,
        help="Maximum characters per chunk. Default: 2500",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=300,
        help="Overlap characters between neighboring chunks. Default: 300",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="Save state every N processed pages. Default: 25",
    )
    parser.add_argument(
        "--min-chunk-chars",
        type=int,
        default=100,
        help="Minimum characters per chunk. Skip smaller chunks. Default: 100",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    records = load_records(args.input_path)
    total_pages = len(records)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    state = load_state(args.state)
    start_idx = int(state.get("next_page_index", 0))
    pages_done = int(state.get("pages_done", 0))
    chunks_written = int(state.get("chunks_written", 0))

    if start_idx < 0 or start_idx > total_pages:
        raise ValueError(
            f"Invalid start index in state file: {start_idx} (total pages: {total_pages})"
        )

    log(
        f"Loaded state: next_page_index={start_idx}, "
        f"pages_done={pages_done}, chunks_written={chunks_written}"
    )

    mode = "a" if start_idx > 0 and os.path.exists(args.out) else "w"

    with open(args.out, mode, encoding="utf-8") as out_f:
        for idx in range(start_idx, total_pages):
            page_record = records[idx]
            page_title = page_record.get("title", "<no-title>")

            chunks = chunk_record(
                page_record=page_record,
                max_chars=args.max_chars,
                overlap_chars=args.overlap_chars,
            )

            skipped_chunks = 0
            for chunk in chunks:
                chunk_text = chunk.get("text", "")
                if len(chunk_text) < args.min_chunk_chars:
                    skipped_chunks += 1
                    continue  # Skip this chunk
                
                out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

            pages_done += 1
            chunks_written += len(chunks) - skipped_chunks  # ✅ Count only written chunks

            state = {
                "next_page_index": idx + 1,
                "pages_done": pages_done,
                "chunks_written": chunks_written,
            }

            if pages_done % args.save_every == 0:
                out_f.flush()
                save_state(args.state, state)
                log(
                    f"Progress: pages_done={pages_done}/{total_pages}, "
                    f"chunks_written={chunks_written}, "
                    f"last_title={page_title!r}"
                )

        out_f.flush()

    save_state(
        args.state,
        {
            "next_page_index": total_pages,
            "pages_done": pages_done,
            "chunks_written": chunks_written,
            "done": True,
        },
    )

    log(
        f"Done. Pages processed: {pages_done}/{total_pages} | "
        f"Chunks written: {chunks_written}"
    )


if __name__ == "__main__":
    main()