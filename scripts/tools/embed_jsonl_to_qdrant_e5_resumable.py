#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, os, time, uuid
from typing import Any, Dict, List, Union

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from qdrant_client.http.exceptions import UnexpectedResponse
from sentence_transformers import SentenceTransformer


def load_state(path: str) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {
            "line_no": 0,        # last line successfully COMMITTED to Qdrant
            "upserted": 0,
            "started_at": time.strftime("%F %T"),
            "last_id": None,
            "pending_until": 0,  # informational: last line buffered
        }
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(path: str, st: Dict[str, Any]) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)
    os.replace(tmp, path)


def build_text(rec: Dict[str, Any]) -> str:
    title = (rec.get("title") or "").strip()
    text = (rec.get("text") or "").strip()
    record_type = (rec.get("record_type") or "").strip()

    parts = []

    if title:
        parts.append(f"Title: {title}")

    if record_type:
        parts.append(f"Record type: {record_type}")

    if text:
        parts.append(text)

    return "\n\n".join(parts).strip()

def qdrant_point_id(raw_id: Any, fallback_line_no: int) -> Union[int, str]:
    # Qdrant supports: uint or UUID string
    if isinstance(raw_id, int) and raw_id >= 0:
        return raw_id

    if isinstance(raw_id, str) and raw_id:
        try:
            uuid.UUID(raw_id)  # keep real UUIDs as-is
            return raw_id
        except Exception:
            pass

    if raw_id is None or raw_id == "":
        raw_id = f"line:{fallback_line_no}"

    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(raw_id)))


def ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    try:
        info = client.get_collection(name)
        existing_dim = info.config.params.vectors.size

        if existing_dim != dim:
            raise RuntimeError(
                f"Collection {name!r} already exists with vector size {existing_dim}, "
                f"but model produces size {dim}. Use a new collection or delete/recreate it."
            )

        return

    except UnexpectedResponse as e:
        if getattr(e, "status_code", None) != 404:
            raise

    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input JSONL")
    ap.add_argument("--collection", required=True)
    ap.add_argument("--qdrant-url", required=True)
    ap.add_argument("--model", required=True, help="Local path to multilingual-e5-large")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--state", required=True, help="State JSON for resume")
    ap.add_argument("--wait", action="store_true", help="Wait for Qdrant upsert to be applied (safer)")
    args = ap.parse_args()

    state = load_state(args.state)
    committed_line = int(state.get("line_no") or 0)
    upserted = int(state.get("upserted") or 0)

    client = QdrantClient(url=args.qdrant_url, timeout=120)
    model = SentenceTransformer(args.model, device="cpu")

    # E5 models are trained with 512 tokens max
    model.max_seq_length = 512

    dim = model.get_sentence_embedding_dimension()
    ensure_collection(client, args.collection, dim)

    batch_ids: List[Union[int, str]] = []
    batch_payloads: List[Dict[str, Any]] = []
    batch_texts: List[str] = []
    batch_last_line: int = committed_line

    def flush() -> None:
        nonlocal upserted, committed_line, batch_last_line
        if not batch_ids:
            return

        inputs = ["passage: " + t for t in batch_texts]
        vecs = model.encode(
            inputs,
            batch_size=args.batch,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        points = [
            PointStruct(id=pid, vector=v.tolist(), payload=payload)
            for pid, payload, v in zip(batch_ids, batch_payloads, vecs)
        ]

        client.upsert(collection_name=args.collection, points=points, wait=args.wait)

        upserted += len(points)

        committed_line = batch_last_line
        state["line_no"] = committed_line
        state["pending_until"] = committed_line
        state["upserted"] = upserted
        state["last_id"] = str(batch_ids[-1])
        save_state(args.state, state)

        batch_ids.clear()
        batch_payloads.clear()
        batch_texts.clear()

    with open(args.inp, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if i <= committed_line:
                continue

            line = line.strip()
            if not line:
                continue

            rec = json.loads(line)
            txt = build_text(rec)
            if not txt:
                continue

            pid = qdrant_point_id(rec.get("id"), i)

            batch_ids.append(pid)
            batch_payloads.append(rec)
            batch_texts.append(txt)

            batch_last_line = i
            state["pending_until"] = i
            save_state(args.state, state)

            if len(batch_ids) >= args.batch:
                flush()

        flush()

    print(f"[DONE] lines={state.get('line_no')} upserted={upserted} collection={args.collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
