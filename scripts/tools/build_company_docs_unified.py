#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, os, re, uuid
from typing import Any, Dict, Iterable, List


NS = uuid.UUID("2b6b0b7e-9c15-4d47-9b59-3c2e1a6f4b5a")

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

def norm_ws(s: str) -> str:
    s = (s or "").replace("\x00", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    text = norm_ws(text)
    if not text:
        return []
    out = []
    i, n = 0, len(text)
    while i < n:
        j = min(n, i + max_chars)
        cut = text.rfind(". ", i, j)
        if cut != -1 and cut > i + 300:
            j = cut + 1
        ch = text[i:j].strip()
        if ch:
            out.append(ch)
        if j >= n:
            break
        i = max(0, j - overlap)
    return out

def make_id(kind: str, parts: List[Any]) -> str:
    base = "|".join([kind] + [str(p) for p in parts])
    return str(uuid.uuid5(NS, base))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--wiki2", default="path/to/wiki2_chunks_from_dump.jsonl")                # <-- Replace with real path
    ap.add_argument("--wiki39", default="path/to/wiki39_chunks_from_dump.jsonl")              # <-- Replace with real path
    ap.add_argument("--znuny", default="path/to/znuny_all.jsonl")                             # <-- Replace with real path
    ap.add_argument("--znuny_docling", default="path/to/znuny_attachments_docling.jsonl")     # <-- Replace with real path
    ap.add_argument("--attach-max-chars", type=int, default=1200)
    ap.add_argument("--attach-overlap", type=int, default=200)
    ap.add_argument("--min-chars", type=int, default=200)
    args = ap.parse_args()

    rows: List[Dict[str, Any]] = []
    n_wiki = n_ticket = n_att = 0

    # ---- wiki chunks (already chunked)
    for path in (args.wiki2, args.wiki39):
        for r in read_jsonl(path):
            text = norm_ws(r.get("text", ""))
            if len(text) < args.min_chars:
                continue
            source = r.get("source") or "wiki"
            page_id = r.get("page_id")
            rev_id = r.get("rev_id")
            chunk_id = r.get("chunk_id")
            title = r.get("title") or ""
            url_title = r.get("url_title") or title.replace(" ", "_")
            uid = make_id("wiki", [source, page_id, rev_id, chunk_id])

            rows.append({
                "id": uid,
                "source": source,
                "title": title,
                "text": text,
                "page_id": page_id,
                "rev_id": rev_id,
                "ticket_id": None,
                "ticket_number": None,
                "article_id": None,
                "attachment_id": None,
                "link": url_title,  # UI/API can map via MEDIAWIKI_VIEW_URL
            })
            n_wiki += 1

    # ---- znuny tickets (already one text per record; we keep as-is)
    for r in read_jsonl(args.znuny):
        text = norm_ws(r.get("text", ""))
        if len(text) < args.min_chars:
            continue
        uid = make_id("znuny_ticket", [r.get("ticket_id"), r.get("id"), r.get("page_id")])
        rows.append({
            "id": uid,
            "source": r.get("source") or "znuny",
            "title": r.get("title") or "",
            "text": text,
            "page_id": r.get("page_id"),
            "rev_id": None,
            "ticket_id": r.get("ticket_id"),
            "ticket_number": r.get("ticket_number"),
            "article_id": None,
            "attachment_id": None,
            "link": r.get("link"),  # UI/API can map via ZNUNY_TICKET_URL
        })
        n_ticket += 1

    # ---- znuny attachments extracted by docling (chunk text because attachments can be long)
    for r in read_jsonl(args.znuny_docling):
        full = norm_ws(r.get("text", ""))
        if len(full) < args.min_chars:
            continue
        chunks = chunk_text(full, max_chars=args.attach_max_chars, overlap=args.attach_overlap)
        for idx, ch in enumerate(chunks):
            uid = make_id("znuny_attach", [r.get("attachment_id"), idx])
            rows.append({
                "id": uid,
                "source": r.get("source") or "znuny_attachment",
                "title": r.get("filename") or "",
                "text": ch,
                "page_id": None,
                "rev_id": None,
                "ticket_id": None,
                "ticket_number": None,
                "article_id": r.get("article_id"),
                "attachment_id": r.get("attachment_id"),
                "link": r.get("path"),
            })
            n_att += 1

    write_jsonl(args.out, rows)
    print(f"[unified] DONE rows={len(rows)} wiki={n_wiki} tickets={n_ticket} attachments_chunks={n_att} out={args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
