#!/usr/bin/env python3
# scripts/tools/wiki_markup_cleaner.py
from __future__ import annotations

import html
import re
from typing import List, Tuple


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+\n", "\n\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_inline(text: str) -> str:
    if not text:
        return ""

    text = html.unescape(text)

    # Remove struck-out content FIRST, before removing style/class attributes

    # Explicit HTML strike tags
    text = re.sub(r"<s\b[^>]*>.*?</s>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<strike\b[^>]*>.*?</strike>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<del\b[^>]*>.*?</del>", "", text, flags=re.IGNORECASE | re.DOTALL)

    # Elements styled with line-through
    text = re.sub(
        r"<([a-zA-Z0-9]+)\b[^>]*style\s*=\s*['\"][^'\"]*text-decoration\s*:\s*line-through[^'\"]*['\"][^>]*>.*?</\1>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<([a-zA-Z0-9]+)\b[^>]*style\s*=\s*['\"][^'\"]*line-through[^'\"]*['\"][^>]*>.*?</\1>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Remove loose HTML/wiki style noise
    text = re.sub(r'style\s*=\s*"[^"]*"', "", text, flags=re.IGNORECASE)
    text = re.sub(r"style\s*=\s*'[^']*'", "", text, flags=re.IGNORECASE)
    text = re.sub(r'class\s*=\s*"[^"]*"', "", text, flags=re.IGNORECASE)
    text = re.sub(r"class\s*=\s*'[^']*'", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r'(width|align|valign|cellspacing|cellpadding|border|colspan|rowspan)\s*=\s*"[^"]*"',
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(width|align|valign|cellspacing|cellpadding|border|colspan|rowspan)\s*=\s*'[^']*'",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # HTML list handling
    text = re.sub(r"</li>\s*", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li[^>]*>\s*", "- ", text, flags=re.IGNORECASE)
    text = re.sub(r"</?(ul|ol)[^>]*>", "\n", text, flags=re.IGNORECASE)

    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<ref[^/]*/\s*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

    # Wiki links
    text = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[(https?://[^\s\]]+)\s+([^\]]+)\]", r"\2", text)
    text = re.sub(r"\[(https?://[^\]]+)\]", r"\1", text)

    # Bold/italic wiki markup
    text = text.replace("'''", "").replace("''", "")

    # Remove harmless HTML tags but keep content
    text = re.sub(
        r"</?(span|div|small|big|center|nowiki|code|tt|sup|sub|p|font|b|strong|i|em|u)[^>]*>",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Remove any leftover HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Remove simple templates
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)

    return normalize_whitespace(text)


def find_matching_table_end(text: str, start: int) -> int:
    depth = 0
    i = start
    n = len(text)

    while i < n - 1:
        two = text[i:i + 2]
        if two == "{|":
            depth += 1
            i += 2
            continue
        if two == "|}":
            depth -= 1
            i += 2
            if depth == 0:
                return i
            continue
        i += 1

    return -1


def extract_tables(text: str) -> List[Tuple[int, int, str]]:
    out = []
    i = 0
    while True:
        start = text.find("{|", i)
        if start == -1:
            break
        end = find_matching_table_end(text, start)
        if end == -1:
            break
        out.append((start, end, text[start:end]))
        i = end
    return out


def split_cells_from_block(lines: List[str], header: bool) -> List[str]:
    """
    Parse one table row block into cells while keeping continuation lines
    inside the same cell.

    Important:
    - A new header cell starts at a new line beginning with !
    - A new normal cell starts at a new line beginning with |
    - Same-line separators !! and || also split cells
    - Plain lines without ! or | are continuation text of the current cell
    """
    cells: List[str] = []
    current_cell_parts: List[str] = []

    def strip_attr_prefix(cell: str) -> str:
        cell = cell.strip()
        if "|" in cell:
            left, right = cell.split("|", 1)
            if (
                "=" in left
                or "style" in left.lower()
                or "class" in left.lower()
                or "colspan" in left.lower()
                or "rowspan" in left.lower()
                or "width" in left.lower()
                or "align" in left.lower()
                or "valign" in left.lower()
            ):
                return right.strip()
        return cell

    def flush_cell() -> None:
        nonlocal current_cell_parts
        if not current_cell_parts:
            return

        joined = " ".join(part.strip() for part in current_cell_parts if part.strip())
        cleaned = clean_inline(joined)
        cells.append(cleaned)
        current_cell_parts = []

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue

        if header:
            if stripped.startswith("!"):
                content = stripped[1:].strip()
                parts = re.split(r"\s*!!\s*", content)

                # NEW: starting a new ! line means a new header cell
                if current_cell_parts:
                    flush_cell()

                for idx, part in enumerate(parts):
                    if idx > 0:
                        flush_cell()
                    current_cell_parts.append(strip_attr_prefix(part))
            else:
                # continuation of current header cell
                current_cell_parts.append(stripped)

        else:
            if stripped.startswith("|"):
                content = stripped[1:].strip()
                parts = re.split(r"\s*\|\|\s*", content)

                # NEW: starting a new | line means a new normal cell
                if current_cell_parts:
                    flush_cell()

                for idx, part in enumerate(parts):
                    if idx > 0:
                        flush_cell()
                    current_cell_parts.append(strip_attr_prefix(part))
            else:
                # continuation of current normal cell
                current_cell_parts.append(stripped)

    flush_cell()

    # Optional: if first header cell is empty, keep it or remove it based on preference
    return cells


def parse_table(table_text: str) -> Tuple[str, List[str], List[List[str]]]:
    lines = table_text.splitlines()

    caption = ""
    headers: List[str] = []
    rows: List[List[str]] = []

    current_lines: List[str] = []
    current_type: str | None = None

    def flush_current() -> None:
        nonlocal current_lines, current_type, headers, rows

        if not current_lines:
            return

        if current_type == "header":
            parsed = split_cells_from_block(current_lines, header=True)
            if parsed:
                headers = parsed
        elif current_type == "row":
            parsed = split_cells_from_block(current_lines, header=False)
            if parsed:
                rows.append(parsed)

        current_lines = []
        current_type = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        if line.startswith("{|") or line == "|}":
            continue

        if line.startswith("|+"):
            caption = clean_inline(line[2:].strip())
            continue

        if line.startswith("|-"):
            flush_current()
            continue

        if line.startswith("!"):
            if current_type not in (None, "header"):
                flush_current()
            current_type = "header"
            current_lines.append(line)
            continue

        if line.startswith("|"):
            if current_type not in (None, "row"):
                flush_current()
            current_type = "row"
            current_lines.append(line)
            continue

        if current_type is not None:
            current_lines.append(line)

    flush_current()
    return caption, headers, rows


def looks_like_header_row(row: List[str]) -> bool:
    """
    Simple heuristic:
    treat first row as headers if most cells look like labels
    rather than long numeric/content-heavy values.
    """
    if not row:
        return False

    numeric_cells = sum(1 for cell in row if re.search(r"\d", cell))
    long_cells = sum(1 for cell in row if len(cell) > 60)

    return numeric_cells <= max(1, len(row) // 2) and long_cells == 0


def row_to_object_with_headers(headers: List[str], row: List[str]) -> str:
    pairs = []
    for i, value in enumerate(row):
        key = headers[i] if i < len(headers) else f"Column{i+1}"
        pairs.append(f"({key}: {value})")
    return "{" + ", ".join(pairs) + "}"


def row_to_object_without_headers(row: List[str]) -> str:
    values = [f"({value})" for value in row]
    return "{" + ", ".join(values) + "}"

def detect_table_shape(headers: List[str], rows: List[List[str]]) -> str:
    """
    Decide how this table should be formatted.

    Returns one of:
    - 'header_table'
    - 'key_value'
    - 'plain_rows'
    """
    if headers and rows:
        return "header_table"

    if not rows:
        return "plain_rows"

    # If almost all rows have exactly 2 columns, this is probably key-value
    two_col_rows = sum(1 for r in rows if len(r) == 2)
    if two_col_rows >= max(1, len(rows) - 1):
        return "key_value"

    # Infer headers only if first row looks like labels and later rows have same width
    if len(rows) >= 2:
        first = rows[0]
        same_width_later = sum(1 for r in rows[1:] if len(r) == len(first))

        short_cells = sum(1 for c in first if len(c) <= 40)
        numeric_cells = sum(1 for c in first if re.search(r"\d", c))

        if (
            len(first) >= 2
            and same_width_later >= 1
            and short_cells == len(first)
            and numeric_cells <= max(1, len(first) // 2)
        ):
            return "header_table"

    return "plain_rows"


def format_header_table(headers: List[str], rows: List[List[str]]) -> str:
    objects = []
    for row in rows:
        pairs = []
        for i, value in enumerate(row):
            key = headers[i].strip() if i < len(headers) and headers[i].strip() else f"Column{i+1}"
            pairs.append(f"({key}: {value})")
        objects.append("{" + ", ".join(pairs) + "}")
    return "\n".join(objects)

def format_key_value_table(rows: List[List[str]]) -> str:
    merged_pairs = []
    current_key = None
    current_value_parts = []

    for row in rows:
        if len(row) == 0:
            continue

        if len(row) == 1:
            key = ""
            value = row[0]
        else:
            key = row[0].strip()
            value = row[1].strip()

        # continuation row
        if not key:
            if current_key is not None and value:
                current_value_parts.append(value)
            continue

        # flush previous key
        if current_key is not None:
            merged_pairs.append((current_key, ", ".join(v for v in current_value_parts if v)))

        current_key = key.rstrip(":")
        current_value_parts = [value] if value else []

    if current_key is not None:
        merged_pairs.append((current_key, ", ".join(v for v in current_value_parts if v)))

    return "{" + ", ".join(f"({k}: {v})" for k, v in merged_pairs) + "}"


def format_plain_rows(rows: List[List[str]]) -> str:
    objects = []
    for row in rows:
        values = [f"({value})" for value in row if value]
        if values:
            objects.append("{" + ", ".join(values) + "}")
    return "\n".join(objects)


def table_to_text(table_text: str) -> str:
    caption, headers, rows = parse_table(table_text)
    shape = detect_table_shape(headers, rows)

    if shape == "header_table":
        if headers:
            result = format_header_table(headers, rows)
        else:
            result = format_header_table(rows[0], rows[1:])

    elif shape == "key_value":
        result = format_key_value_table(rows)

    else:
        result = format_plain_rows(rows)

    if caption:
        return f"TABLE: {caption}\n{result}"
    return f"TABLE:\n{result}"

def replace_tables(text: str) -> str:
    tables = extract_tables(text)
    if not tables:
        return text

    parts = []
    last = 0
    for start, end, table in tables:
        parts.append(text[last:start])
        parts.append("\n\n" + table_to_text(table) + "\n\n")
        last = end
    parts.append(text[last:])
    return "".join(parts)


def clean_full_wiki_text(text: str) -> str:
    text = replace_tables(text)

    def replace_heading(match: re.Match) -> str:
        heading = match.group(1).strip()
        return f"\n\nSection: {heading}\n"

    text = re.sub(
        r"^\s*=+\s*(.*?)\s*=+\s*$",
        replace_heading,
        text,
        flags=re.MULTILINE,
    )

    text = re.sub(r"^\*+\s*", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"^#+\s*", "- ", text, flags=re.MULTILINE)

    text = clean_inline(text)
    return normalize_whitespace(text)

