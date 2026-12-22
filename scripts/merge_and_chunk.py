#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge + chunk + (optional) cap JSONL docs for embedding.

Inputs (JSONL):
  - WIKI  : /home/hanna/company-chatbot/data/export/wiki/wiki_all.jsonl
  - ZNUNY : /home/hanna/company-chatbot/app/data/export/znuny/znuny_clean.jsonl

Outputs:
  --out-raw    : merged + normalized JSONL (fields: id, source, title, text, link)
  --out-chunks : chunked JSONL (fields: id, parent_id, chunk_id, source, title, text, link)
  --stats      : small JSON file with counters

Chunking:
  Tries to import chunk_by_sentences from scripts/chunking_utils.py.
  If missing, falls back to a simple sentence splitter.

Example:
  python scripts/merge_and_chunk.py \
    --inputs /home/hanna/company-chatbot/data/export/wiki/wiki_all.jsonl \
             /home/hanna/company-chatbot/app/data/export/znuny/znuny_clean.jsonl \
    --out-raw app/data/export/merged/all_docs_raw.jsonl \
    --out-chunks app/data/export/merged/all_docs_chunks.jsonl \
    --stats app/data/export/merged/all_docs_stats.json \
    --max-chars 3000 --overlap 350 --min-chars 120 --cap-chunks 300000
"""

from __future__ import annotations
import os, sys, json, argparse
from typing import Dict, Iterable, Iterator, List, Optional

# add near the top
def is_prechunked(o: dict) -> bool:
    m = o.get("metadata") or {}
    return isinstance(m.get("chunk_index"), int)

def to_chunk_record_from_prechunk(o: dict) -> dict:
    m = o.get("metadata") or {}
    page_id = m.get("page_id")
    rev_id  = m.get("revision_id")
    parent  = f"mw:{page_id}:{rev_id}" if page_id is not None and rev_id is not None else (o.get("parent_id") or o.get("id"))
    cid     = int(m.get("chunk_index", 0))
    title   = m.get("title") or o.get("title") or "(untitled)"
    source  = m.get("source") or o.get("source") or "mediawiki"
    link    = m.get("view_url") or o.get("link") or o.get("url")
    text    = o.get("text") or o.get("body") or ""
    rid     = o.get("id") or f"{parent}#c{cid:04d}"
    return {
        "id": rid,
        "parent_id": str(parent),
        "chunk_id": cid,
        "source": str(source),
        "title": str(title),
        "text": str(text),
        "link": link,
    }

# improve normalize() so it also reads from metadata (helps Znuny/Wiki titles & source)
def normalize(o: dict) -> Optional[dict]:
    m      = o.get("metadata") or {}
    id_    = o.get("id") or o.get("page_id") or m.get("page_id") or m.get("id")
    src    = o.get("source") or m.get("source") or "unknown"
    title  = o.get("title") or o.get("subject") or m.get("title") or "(untitled)"
    text   = o.get("text") or o.get("body") or m.get("text") or ""
    link   = o.get("link") or o.get("url") or o.get("view_url") or m.get("view_url")
    if not id_ or not (text or "").strip():
        return None
    return {"id": str(id_), "source": str(src), "title": str(title), "text": str(text), "link": link}


# ---------------------- try to import your chunker ----------------------
def _fallback_split(text: str) -> List[str]:
    # very simple sentence fallback
    import re
    text = (text or "").strip()
    if not text:
        return []
    # split on [.?!] followed by space+uppercase/digit
    parts = re.split(r"(?<=[\.!\?])\s+(?=[A-Z0-9À-ÖØ-Ý])", text)
    out = []
    for p in parts:
        s = p.strip()
        if s:
            out.append(s)
    return out

def _fallback_chunk(text: str, max_chars: int, overlap: int, min_chars: int) -> List[str]:
    sents = _fallback_split(text)
    if not sents:
        return []
    chunks, buf = [], ""

    def flush():
        nonlocal buf
        if buf and len(buf) >= min_chars:
            chunks.append(buf)
        buf = ""

    for s in sents:
        if not buf:
            if len(s) <= max_chars:
                buf = s
            else:
                # hard split long sentence
                i = 0
                step = max(1, max_chars - overlap)
                while i < len(s):
                    frag = s[i:i+max_chars]
                    if len(frag) >= min_chars:
                        chunks.append(frag)
                    i += step
        else:
            if len(buf) + 1 + len(s) <= max_chars:
                buf += "\n" + s
            else:
                flush()
                if len(s) <= max_chars:
                    buf = s
                else:
                    i = 0
                    step = max(1, max_chars - overlap)
                    while i < len(s):
                        frag = s[i:i+max_chars]
                        if len(frag) >= min_chars:
                            chunks.append(frag)
                        i += step
    flush()
    return chunks

try:
    # prefer your project chunker
    from scripts.chunking_utils import chunk_by_sentences as _project_chunker  # type: ignore
    def chunk_text(text: str, max_chars: int, overlap: int, min_chars: int, lang: str="it") -> List[str]:
        return _project_chunker(text, max_chars=max_chars, overlap=overlap, min_chars=min_chars, lang=lang)
except Exception:
    def chunk_text(text: str, max_chars: int, overlap: int, min_chars: int, lang: str="it") -> List[str]:
        return _fallback_chunk(text, max_chars=max_chars, overlap=overlap, min_chars=min_chars)

# ---------------------- utils ----------------------
def iter_jsonl(path: str) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def normalize(o: dict) -> Optional[dict]:
    """
    Map arbitrary input to the standard schema used downstream.
    Keep only if we have id + non-empty text.
    """
    id_    = o.get("id") or o.get("page_id")
    src    = o.get("source") or "unknown"
    title  = o.get("title") or o.get("subject") or "(untitled)"
    text   = o.get("text") or o.get("body") or ""
    link   = o.get("link") or o.get("url") or o.get("view_url")
    if not id_ or not (text or "").strip():
        return None
    return {"id": str(id_), "source": str(src), "title": str(title), "text": str(text), "link": link}

# ---------------------- main ----------------------
def main():
    ap = argparse.ArgumentParser(description="Merge, chunk, and optionally cap Znuny+Wiki JSONL inputs.")
    ap.add_argument("--inputs", nargs="+", required=True, help="Input JSONL paths (e.g., wiki_all.jsonl znuny_clean.jsonl)")
    ap.add_argument("--out-raw", required=True, help="Output JSONL path for merged normalized docs")
    ap.add_argument("--out-chunks", required=True, help="Output JSONL path for chunked docs")
    ap.add_argument("--stats", default=None, help="Optional JSON stats path")
    # chunk params
    ap.add_argument("--max-chars", type=int, default=3000, help="Chunk max characters")
    ap.add_argument("--overlap", type=int, default=350, help="Chunk overlap (characters)")
    ap.add_argument("--min-chars", type=int, default=120, help="Minimum chunk length to keep")
    ap.add_argument("--lang", default="it", help="Language hint for sentence segmentation")
    # caps
    ap.add_argument("--cap-chunks", type=int, default=None, help="Stop after emitting this many chunks (total)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_raw) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_chunks) or ".", exist_ok=True)
    if args.stats:
        os.makedirs(os.path.dirname(args.stats) or ".", exist_ok=True)
    
    
    # in main(), right before the "1) Merge" loop, open both outputs
with open(args.out_raw, "w", encoding="utf-8") as raw_out, \
     open(args.out_chunks, "w", encoding="utf-8") as ck_out:

    # 1) Merge + normalize + dedup by id (but pass through prechunked)
    seen_ids = set()
    merge_counts = {"in": 0, "out": 0, "empty": 0, "dup": 0}
    by_source = {}
    chunk_counts = {"docs_in": 0, "chunks_out": 0, "skipped_short": 0}
    cap = args.cap_chunks if args.cap_chunks and args.cap_chunks > 0 else None

    for path in args.inputs:
        for obj in iter_jsonl(path):
            merge_counts["in"] += 1
            if is_prechunked(obj):
                ck = to_chunk_record_from_prechunk(obj)
                if ck["text"].strip():
                    ck_out.write(json.dumps(ck, ensure_ascii=False) + "\n")
                    chunk_counts["chunks_out"] += 1
                continue

            n = normalize(obj)
            if not n:
                merge_counts["empty"] += 1
                continue
            if n["id"] in seen_ids:
                merge_counts["dup"] += 1
                continue
            seen_ids.add(n["id"])
            raw_out.write(json.dumps(n, ensure_ascii=False) + "\n")
            merge_counts["out"] += 1
            by_source[n["source"]] = by_source.get(n["source"], 0) + 1

    # 2) Chunk *only* what we wrote to out-raw
    for obj in iter_jsonl(args.out_raw):
        chunk_counts["docs_in"] += 1
        text = obj["text"] or ""
        if not text.strip():
            chunk_counts["skipped_short"] += 1
            continue
        chunks = chunk_text(text, max_chars=args.max_chars, overlap=args.overlap, min_chars=args.min_chars, lang=args.lang)
        for idx, ch in enumerate(chunks):
            ck = {
                "id": f"{obj['id']}#c{idx:04d}",
                "parent_id": obj["id"],
                "chunk_id": idx,
                "source": obj["source"],
                "title": obj["title"],
                "text": ch,
                "link": obj.get("link"),
            }
            ck_out.write(json.dumps(ck, ensure_ascii=False) + "\n")
            chunk_counts["chunks_out"] += 1
            if cap is not None and chunk_counts["chunks_out"] >= cap:
                break
        if cap is not None and chunk_counts["chunks_out"] >= cap:
            break


    # 13) Merge + normalize + dedup by id
    seen_ids = set()
    merge_counts: Dict[str, int] = {"in": 0, "out": 0, "empty": 0, "dup": 0}
    by_source: Dict[str, int] = {}

    with open(args.out_raw, "w", encoding="utf-8") as raw_out:
        for path in args.inputs:
            for obj in iter_jsonl(path):
                merge_counts["in"] += 1
                n = normalize(obj)
                if not n:
                    merge_counts["empty"] += 1
                    continue
                if n["id"] in seen_ids:
                    merge_counts["dup"] += 1
                    continue
                seen_ids.add(n["id"])
                raw_out.write(json.dumps(n, ensure_ascii=False) + "\n")
                merge_counts["out"] += 1
                src = n["source"]
                by_source[src] = by_source.get(src, 0) + 1

    # 4) Chunk
    chunk_counts: Dict[str, int] = {
        "docs_in": merge_counts["out"],
        "chunks_out": 0,
        "skipped_short": 0,
    }

    cap = args.cap_chunks if args.cap_chunks and args.cap_chunks > 0 else None

    with open(args.out_chunks, "w", encoding="utf-8") as ck_out:
        for obj in iter_jsonl(args.out_raw):
            parent_id = obj["id"]
            text = obj["text"] or ""
            if not text.strip():
                chunk_counts["skipped_short"] += 1
                continue
            chunks = chunk_text(text, max_chars=args.max_chars, overlap=args.overlap, min_chars=args.min_chars, lang=args.lang)
            for idx, ch in enumerate(chunks):
                ck = {
                    "id": f"{parent_id}#c{idx:04d}",
                    "parent_id": parent_id,
                    "chunk_id": idx,
                    "source": obj["source"],
                    "title": obj["title"],
                    "text": ch,
                    "link": obj.get("link"),
                }
                ck_out.write(json.dumps(ck, ensure_ascii=False) + "\n")
                chunk_counts["chunks_out"] += 1
                if cap is not None and chunk_counts["chunks_out"] >= cap:
                    break
            if cap is not None and chunk_counts["chunks_out"] >= cap:
                break

    # 5) Stats
    if args.stats:
        with open(args.stats, "w", encoding="utf-8") as sf:
            json.dump({
                "merge": {**merge_counts, "by_source": by_source},
                "chunk": chunk_counts,
                "params": {
                    "max_chars": args.max_chars,
                    "overlap": args.overlap,
                    "min_chars": args.min_chars,
                    "cap_chunks": cap,
                }
            }, sf, ensure_ascii=False, indent=2)

    # small console summary
    print("[merge]", json.dumps({**merge_counts, "by_source": by_source}, ensure_ascii=False))
    print("[chunk]", json.dumps(chunk_counts, ensure_ascii=False))

if __name__ == "__main__":
    main()
