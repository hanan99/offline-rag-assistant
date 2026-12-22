from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def estimate_tokens(text: str) -> int:
    return len(TOKEN_RE.findall(text or ""))


def tokens_to_text(tokens: List[str]) -> str:
    out = " ".join(tokens)
    out = re.sub(r"\s+([,.;:!?%)\]\}])", r"\1", out)
    out = re.sub(r"([\(\[\{])\s+", r"\1", out)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


def split_text_token_windows(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    tokens = TOKEN_RE.findall(text or "")
    if not tokens:
        return []

    overlap_tokens = max(0, min(overlap_tokens, max_tokens // 2))
    step = max_tokens - overlap_tokens
    if step <= 0:
        step = max_tokens

    chunks = []
    start = 0

    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        part = tokens_to_text(tokens[start:end])
        if part:
            chunks.append(part)

        if end >= len(tokens):
            break

        start += step

    return chunks


def make_split_id(old_id: str, part: int) -> str:
    return f"{old_id}#wiki-split-{part:04d}"


def should_split(obj: Dict[str, Any], token_threshold: int) -> bool:
    source = str(obj.get("source") or "").lower()
    if not source.startswith("wiki"):
        return False

    text = obj.get("text") or ""
    return estimate_tokens(text) > token_threshold


def process(
    input_path: Path,
    output_path: Path,
    sidecar_path: Path,
    token_threshold: int,
    max_tokens: int,
    overlap_tokens: int,
    raw_structure_sidecar_threshold: int,
) -> None:
    total_in = 0
    total_out = 0
    split_input_chunks = 0
    sidecar_records = 0
    max_output_tokens = 0
    max_output_chars = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout, \
         sidecar_path.open("w", encoding="utf-8") as sidecar:

        for line_no, line in enumerate(fin, start=1):
            if not line.strip():
                continue

            obj = json.loads(line)
            total_in += 1

            if not should_split(obj, token_threshold=token_threshold):
                text = obj.get("text") or ""
                max_output_tokens = max(max_output_tokens, estimate_tokens(text))
                max_output_chars = max(max_output_chars, len(text))

                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                total_out += 1
                continue

            old_id = str(obj.get("id") or f"line-{line_no}")
            text = obj.get("text") or ""
            parts = split_text_token_windows(
                text,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )

            if not parts:
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                total_out += 1
                continue

            split_input_chunks += 1

            raw_structure = obj.get("raw_structure")
            raw_structure_size = (
                len(json.dumps(raw_structure, ensure_ascii=False))
                if raw_structure is not None
                else 0
            )

            raw_structure_ref = None

            if raw_structure is not None and raw_structure_size > raw_structure_sidecar_threshold:
                raw_structure_ref = f"{old_id}#raw_structure"

                sidecar.write(json.dumps({
                    "raw_structure_ref": raw_structure_ref,
                    "source_chunk_id": old_id,
                    "source": obj.get("source"),
                    "parent_id": obj.get("parent_id"),
                    "page_id": obj.get("page_id"),
                    "rev_id": obj.get("rev_id"),
                    "title": obj.get("title"),
                    "content_type": obj.get("content_type"),
                    "raw_structure": raw_structure,
                }, ensure_ascii=False) + "\n")

                sidecar_records += 1

            for idx, part in enumerate(parts, start=1):
                new_obj = dict(obj)

                new_obj["id"] = make_split_id(old_id, idx)
                new_obj["text"] = part
                new_obj["parent_chunk_id"] = old_id
                new_obj["split_part"] = idx
                new_obj["split_total"] = len(parts)
                new_obj["wiki_split_method"] = "token_window_after_row_split"
                new_obj["max_tokens"] = max_tokens
                new_obj["overlap_tokens"] = overlap_tokens

                meta = new_obj.get("meta")
                if not isinstance(meta, dict):
                    meta = {}

                meta["parent_chunk_id"] = old_id
                meta["split_part"] = idx
                meta["split_total"] = len(parts)
                meta["wiki_split_method"] = "token_window_after_row_split"
                meta["max_tokens"] = max_tokens
                meta["overlap_tokens"] = overlap_tokens

                if raw_structure_ref:
                    new_obj.pop("raw_structure", None)
                    new_obj["raw_structure_ref"] = raw_structure_ref
                    meta["raw_structure_ref"] = raw_structure_ref

                new_obj["meta"] = meta

                max_output_tokens = max(max_output_tokens, estimate_tokens(part))
                max_output_chars = max(max_output_chars, len(part))

                fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
                total_out += 1

    print("input rows:", total_in)
    print("output rows:", total_out)
    print("split input wiki chunks:", split_input_chunks)
    print("sidecar raw_structure records:", sidecar_records)
    print("max output text chars:", max_output_chars)
    print("max output text tokens:", max_output_tokens)
    print("output:", output_path)
    print("sidecar:", sidecar_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_path", required=True)
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--token-threshold", type=int, default=1200)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--overlap-tokens", type=int, default=80)
    parser.add_argument("--raw-structure-sidecar-threshold", type=int, default=100000)
    args = parser.parse_args()

    process(
        input_path=Path(args.input_path),
        output_path=Path(args.output_path),
        sidecar_path=Path(args.sidecar),
        token_threshold=args.token_threshold,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        raw_structure_sidecar_threshold=args.raw_structure_sidecar_threshold,
    )


if __name__ == "__main__":
    main()
