#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, os, re
from typing import Any, Dict, Iterable, List

import mwparserfromhell


def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_text(wikitext: str) -> str:
    code = mwparserfromhell.parse(wikitext or "")
    txt = code.strip_code(normalize=True, collapse=True)

    # remove leftover HTML-ish fragments/entities
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = txt.replace("&nbsp;", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def chunk_text(text: str, max_chars: int, overlap: int) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + max_chars)

        # try to cut at a sentence boundary if possible
        cut = text.rfind(". ", i, j)
        if cut != -1 and cut > i + 300:
            j = cut + 1

        ch = text[i:j].strip()
        if ch:
            chunks.append(ch)

        if j >= n:
            break
        i = max(0, j - overlap)
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--max-chars", type=int, default=1200)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--min-chars", type=int, default=200)
    args = ap.parse_args()

    out_rows: List[Dict[str, Any]] = []
    pages_seen = 0
    chunks_out = 0

    for page in read_jsonl(args.inp):
        pages_seen += 1

        text = clean_text(page.get("wikitext", ""))
        if len(text) < args.min_chars:
            continue

        chunks = chunk_text(text, args.max_chars, args.overlap)
        title = page.get("title", "")
        title_raw = (page.get("title_raw") or title).replace(" ", "_")

        for idx, ch in enumerate(chunks):
            chunks_out += 1
            out_rows.append({
                "source": page.get("source"),
                "title": title,
                "page_id": page.get("page_id"),
                "rev_id": page.get("rev_id"),
                "chunk_id": idx,
                "text": ch,
                "url_title": title_raw,
            })

        if pages_seen % 2000 == 0:
            print(f"[chunk] pages_seen={pages_seen} chunks_out={chunks_out}")

    write_jsonl(args.out, out_rows)
    print(f"[chunk] DONE pages_seen={pages_seen} chunks_out={chunks_out} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
