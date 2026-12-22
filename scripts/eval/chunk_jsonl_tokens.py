#!/usr/bin/env python3
# /app/scripts/chunk/chunk_jsonl_tokens.py
import os, sys, json, math, argparse, re
from typing import List, Dict, Any

def try_get_encoder():
    # Prefer tiktoken if present; otherwise word-ish fallback (~4 chars/token heuristic)
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None

def split_tokens(text: str, max_tokens: int, overlap_tokens: int, enc=None) -> List[str]:
    text = text or ""
    if not text.strip():
        return []

    if enc is None:
        # Fallback: approximate tokens by whitespace words; chunk by word-count
        words = re.findall(r"\S+", text)
        if not words: return []
        chunks, i = [], 0
        step = max(1, max_tokens - overlap_tokens)
        while i < len(words):
            piece = " ".join(words[i : i + max_tokens])
            chunks.append(piece)
            i += step
        return chunks

    toks = enc.encode(text)
    chunks, i = [], 0
    step = max(1, max_tokens - overlap_tokens)
    while i < len(toks):
        piece = enc.decode(toks[i : i + max_tokens])
        chunks.append(piece)
        i += step
    return chunks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input JSONL (must have title,text)")
    ap.add_argument("--out", dest="outp", required=True, help="Output JSONL of chunks")
    ap.add_argument("--tokens", type=int, default=400, help="Target tokens per chunk (default 400)")
    ap.add_argument("--overlap", type=float, default=0.25, help="Overlap ratio 0..1 (default 0.25)")
    ap.add_argument("--title-field", default="title")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--source-field", default="source")
    ap.add_argument("--id-field", default="id")
    args = ap.parse_args()

    enc = try_get_encoder()
    max_tokens = max(50, int(args.tokens))
    overlap_tokens = int(round(max_tokens * max(0.0, min(1.0, args.overlap))))

    os.makedirs(os.path.dirname(args.outp), exist_ok=True)
    out = open(args.outp, "w", encoding="utf-8")

    n_in, n_out = 0, 0
    with open(args.inp, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            title = obj.get(args.title_field) or ""
            text  = obj.get(args.text_field) or ""
            source= obj.get(args.source_field) or obj.get("src") or ""
            pid   = obj.get(args.id_field) or obj.get("doc_id") or obj.get("uuid") or ""

            # keep title close to text (prepend title to first chunk)
            parts = split_tokens(text, max_tokens, overlap_tokens, enc=enc)
            if not parts:
                continue
            for j, chunk in enumerate(parts):
                ctext = f"{title}\n\n{chunk}" if j == 0 and title else chunk
                out.write(json.dumps({
                    "id": f"{pid}::ch{j}",
                    "parent_id": pid,
                    "title": title,
                    "source": source,
                    "text": ctext,
                }, ensure_ascii=False) + "\n")
                n_out += 1
            n_in += 1
    out.close()
    print(f"[chunk] docs_in={n_in} chunks_out={n_out} to={args.outp}", flush=True)

if __name__ == "__main__":
    main()
