#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional


def log(msg: str) -> None:
    """
    Prints progress and warning messages to stderr immediately.
    """
    print(msg, file=sys.stderr, flush=True)


def load_state(path: str) -> Dict[str, Any]:
    """
    Loads the resume state from disk.

    If the state file does not exist yet, returns a default empty state.
    """
    if not os.path.exists(path):
        return {
            "last_processed_line": 0,
            "docs_processed": 0,
            "chunks_written": 0,
            "updated_at": None,
        }

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(path: str, state: Dict[str, Any]) -> None:
    """
    Saves the state atomically to avoid partial/corrupted writes.
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def ensure_parent_dir(path: str) -> None:
    """
    Ensures that the parent directory of the given path exists.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def normalize_whitespace(text: str) -> str:
    """
    Cleans extra whitespace while preserving paragraphs.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> List[str]:
    """
    Splits text into paragraph-like blocks using blank lines.
    """
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Splits text into overlapping chunks.

    Strategy:
    - split by paragraph first
    - if a paragraph is too large, split it by character window
    """
    text = normalize_whitespace(text)
    if not text:
        return []

    paragraphs = split_paragraphs(text)
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        candidate = para if not current else current + "\n\n" + para

        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)

        if len(para) > chunk_size:
            start = 0
            step = max(1, chunk_size - overlap)
            while start < len(para):
                piece = para[start:start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                start += step
            current = ""
        else:
            current = para

    if current:
        chunks.append(current)

    return [c.strip() for c in chunks if c.strip()]


def build_chunk_rows(doc: Dict[str, Any], chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    """
    Converts one source document into chunk rows ready for embedding.
    """
    parent_id = doc.get("parent_id") or doc.get("id")
    source_id = doc.get("id")
    source = doc.get("source")
    text = doc.get("text", "")
    title = doc.get("title")
    created = doc.get("created")
    page_id = doc.get("page_id")
    rev_id = doc.get("rev_id")
    ticket_id = doc.get("ticket_id")
    ticket_number = doc.get("ticket_number")
    url = doc.get("url")
    meta = doc.get("meta", {})

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    out: List[Dict[str, Any]] = []

    for idx, ch in enumerate(chunks):
        row: Dict[str, Any] = {
            "id": f"{source_id}#chunk{idx}",
            "parent_id": parent_id,
            "source": source,
            "chunk_id": idx,
            "title": title,
            "text": ch,
            "created": created,
            "page_id": page_id,
            "rev_id": rev_id,
            "ticket_id": ticket_id,
            "ticket_number": ticket_number,
            "url": url,
            "meta": meta,
        }
        out.append(row)

    return out


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> int:
    """
    Appends chunk rows to the output JSONL file immediately.

    Returns:
        Number of rows written.
    """
    written = 0
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
        f.flush()
        os.fsync(f.fileno())
    return written


def main() -> None:
    """
    Reads an input JSONL file line by line, chunks each document, appends
    chunk rows to the output JSONL, and saves resume state after every input row.

    This makes the script suitable for nohup/background execution and safe restart.
    """
    ap = argparse.ArgumentParser(description="Resumable JSONL chunker for embedding.")
    ap.add_argument("--in", dest="input_path", required=True, help="Input merged JSONL file")
    ap.add_argument("--out", required=True, help="Output chunked JSONL file")
    ap.add_argument("--state", required=True, help="Resume state file path")
    ap.add_argument("--chunk-size", type=int, default=1200, help="Target chunk size in characters")
    ap.add_argument("--overlap", type=int, default=200, help="Chunk overlap in characters")
    ap.add_argument("--log-every", type=int, default=1000, help="Log progress every N processed input documents")
    args = ap.parse_args()

    ensure_parent_dir(args.out)
    ensure_parent_dir(args.state)

    state = load_state(args.state)
    last_processed_line = int(state.get("last_processed_line", 0))
    docs_processed = int(state.get("docs_processed", 0))
    chunks_written = int(state.get("chunks_written", 0))

    log(
        f"Loaded state: last_processed_line={last_processed_line} "
        f"docs_processed={docs_processed} chunks_written={chunks_written}"
    )

    with open(args.input_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if line_no <= last_processed_line:
                continue

            line = line.strip()
            if not line:
                state["last_processed_line"] = line_no
                state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_state(args.state, state)
                continue

            try:
                doc = json.loads(line)
            except Exception as e:
                log(f"[WARN] Invalid JSON at input line {line_no}: {e}")
                state["last_processed_line"] = line_no
                state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_state(args.state, state)
                continue

            if not isinstance(doc, dict):
                log(f"[WARN] Non-object JSON at input line {line_no}, skipping")
                state["last_processed_line"] = line_no
                state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_state(args.state, state)
                continue

            rows = build_chunk_rows(doc, chunk_size=args.chunk_size, overlap=args.overlap)
            written_now = append_jsonl(args.out, rows)

            docs_processed += 1
            chunks_written += written_now

            state["last_processed_line"] = line_no
            state["docs_processed"] = docs_processed
            state["chunks_written"] = chunks_written
            state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save_state(args.state, state)

            if docs_processed % args.log_every == 0:
                log(
                    f"[INFO] docs_processed={docs_processed} "
                    f"chunks_written={chunks_written} "
                    f"last_processed_line={line_no}"
                )

    log(
        f"[DONE] docs_processed={docs_processed} "
        f"chunks_written={chunks_written} output={args.out}"
    )


if __name__ == "__main__":
    main()