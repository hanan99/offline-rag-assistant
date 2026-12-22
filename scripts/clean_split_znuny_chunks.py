# scripts/clean_split_znuny_chunks.py
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List


HEADER_RE = re.compile(
    r"(?i)^\s*(from|sent|subject|to|cc|da|inviato|oggetto|a)\s*:"
)

FOOTER_RE = re.compile(
    r"(?i)\b(confidential|disclaimer|privacy|riservat|informativa|please consider the environment)\b"
)

SEPARATOR_RE = re.compile(r"^\s*[-_=]{5,}\s*$")


def normalize_line_for_dedupe(line: str) -> str:
    line = line.strip().lower()
    line = re.sub(r"\s+", " ", line)
    return line


def clean_ticket_text(text: str) -> tuple[str, Dict[str, int]]:
    lines = text.splitlines()

    cleaned: List[str] = []
    seen = set()
    blank_count = 0

    stats = {
        "original_lines": len(lines),
        "removed_headers": 0,
        "removed_footers": 0,
        "removed_separators": 0,
        "removed_duplicate_lines": 0,
    }

    for line in lines:
        raw = line.rstrip()
        stripped = raw.strip()

        if not stripped:
            blank_count += 1
            if blank_count <= 1:
                cleaned.append("")
            continue

        blank_count = 0

        if HEADER_RE.search(stripped):
            stats["removed_headers"] += 1
            continue

        if SEPARATOR_RE.search(stripped):
            stats["removed_separators"] += 1
            continue

        if FOOTER_RE.search(stripped):
            stats["removed_footers"] += 1
            continue

        key = normalize_line_for_dedupe(stripped)

        if len(key) > 20 and key in seen:
            stats["removed_duplicate_lines"] += 1
            continue

        if len(key) > 20:
            seen.add(key)

        cleaned.append(stripped)

    out = "\n".join(cleaned)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()

    stats["cleaned_lines"] = len(out.splitlines())
    stats["original_chars"] = len(text)
    stats["cleaned_chars"] = len(out)

    return out, stats


def split_text_by_lines(text: str, max_chars: int) -> List[str]:
    lines = text.splitlines()
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1

        if current and current_len + line_len > max_chars:
            chunks.append("\n".join(current).strip())
            current = []
            current_len = 0

        # If one single line is too large, split it hard.
        if line_len > max_chars:
            for i in range(0, len(line), max_chars):
                part = line[i:i + max_chars].strip()
                if part:
                    chunks.append(part)
            continue

        current.append(line)
        current_len += line_len

    if current:
        chunks.append("\n".join(current).strip())

    return [c for c in chunks if c]


def make_split_id(base_id: str, part: int) -> str:
    base = re.sub(r"#ticket-chunk-\d+$", "", base_id or "")
    return f"{base}#ticket-clean-split-{part:04d}"


def process_file(in_path: Path, out_path: Path, max_chars: int) -> None:
    total_in = 0
    total_out = 0
    znuny_cleaned = 0
    znuny_split = 0
    max_out_chars = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            if not line.strip():
                continue

            obj = json.loads(line)
            total_in += 1

            source = str(obj.get("source") or "").lower()
            content_type = str(obj.get("content_type") or obj.get("type") or "").lower()
            text = obj.get("text") or ""

            is_znuny_ticket = source == "znuny" and content_type == "ticket_thread"

            if not is_znuny_ticket:
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                total_out += 1
                max_out_chars = max(max_out_chars, len(text))
                continue

            cleaned, stats = clean_ticket_text(text)
            znuny_cleaned += 1

            if len(cleaned) <= max_chars:
                new_obj = dict(obj)
                new_obj["text"] = cleaned
                new_obj["cleaning_stats"] = stats
                new_obj["split_part"] = 1
                new_obj["split_total"] = 1

                fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
                total_out += 1
                max_out_chars = max(max_out_chars, len(cleaned))
                continue

            parts = split_text_by_lines(cleaned, max_chars=max_chars)
            znuny_split += 1

            for idx, part in enumerate(parts, start=1):
                new_obj = dict(obj)
                new_obj["id"] = make_split_id(str(obj.get("id") or f"line-{line_no}"), idx)
                new_obj["text"] = part
                new_obj["cleaning_stats"] = stats
                new_obj["split_part"] = idx
                new_obj["split_total"] = len(parts)
                new_obj["parent_chunk_id"] = obj.get("id")

                fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
                total_out += 1
                max_out_chars = max(max_out_chars, len(part))

    print("input chunks:", total_in)
    print("output chunks:", total_out)
    print("znuny tickets cleaned:", znuny_cleaned)
    print("znuny tickets split:", znuny_split)
    print("max output chars:", max_out_chars)
    print("output file:", out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--out", dest="out_path", required=True)
    parser.add_argument("--max-chars", type=int, default=4000)
    args = parser.parse_args()

    process_file(
        in_path=Path(args.in_path),
        out_path=Path(args.out_path),
        max_chars=args.max_chars,
    )


if __name__ == "__main__":
    main()
