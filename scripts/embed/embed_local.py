# scripts/embed/embed_local.py
#!/usr/bin/env python3

"""
cd /path/to/offline-rag-assistant
nohup docker compose exec -T api python /app/scripts/embed/embed_local.py \
  --input /data/export/All_combined_2026-08-24.jsonl \
  --collection e5-large_v2 \
  --qdrant-url http://qdrant:6333 \
  > data/export/logs/embed_$(date +%Y%m%d).log 2>&1 &
"""

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


POINT_NAMESPACE = uuid.UUID("2b6b0b7e-9c15-4d47-9b59-3c2e1a6f4b5a")


def stable_point_id(record_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, str(record_id)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed JSONL chunks with multilingual-e5-large and upsert to Qdrant."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL file containing at least id and text.",
    )

    parser.add_argument(
        "--model",
        default=os.getenv(
            "EMBED_MODEL",
            "/models/hf/intfloat__multilingual-e5-large",
        ),
        help="Local SentenceTransformer model path.",
    )

    parser.add_argument(
        "--collection",
        default=os.getenv(
            "QDRANT_COLLECTION",
            "gb10_e5-large_vv",
        ),
        help="Qdrant collection name.",
    ) 

    parser.add_argument(
        "--qdrant-url",
        default=os.getenv(
            "QDRANT_URL",
            "http://qdrant:6333",
        ),
        help="Qdrant URL.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size.",
    )

    parser.add_argument(
        "--upsert-batch-size",
        type=int,
        default=100,
        help="Qdrant upsert batch size.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of records to process. 0 means all.",
    )

    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection before ingestion.",
    )

    return parser.parse_args()


def read_jsonl(path: Path, limit: int = 0) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"[WARN] line={line_no} invalid JSON: {exc}",
                    file=sys.stderr,
                )
                continue

            record_id = record.get("id")
            text = record.get("text")

            if record_id is None or str(record_id).strip() == "":
                print(
                    f"[WARN] line={line_no} missing id; skipped",
                    file=sys.stderr,
                )
                continue

            if text is None or not str(text).strip():
                print(
                    f"[WARN] line={line_no} missing/empty text; skipped",
                    file=sys.stderr,
                )
                continue

            records.append(record)

            if limit > 0 and len(records) >= limit:
                break

    return records


def get_existing_vector_size(
    client: QdrantClient,
    collection_name: str,
) -> int:
    info = client.get_collection(collection_name)

    vectors = info.config.params.vectors

    if hasattr(vectors, "size"):
        return vectors.size

    raise RuntimeError(
        f"Collection '{collection_name}' does not use a single unnamed vector."
    )


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    embedding_dim: int,
    recreate: bool,
) -> None:

    exists = client.collection_exists(collection_name)

    if recreate and exists:
        print(
            f"[WARN] Deleting existing collection '{collection_name}'"
        )
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        print(
            f"[INFO] Creating collection '{collection_name}' "
            f"dim={embedding_dim}, distance=Cosine"
        )

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=embedding_dim,
                distance=Distance.COSINE,
            ),
        )

        return

    current_dim = get_existing_vector_size(
        client,
        collection_name,
    )

    if current_dim != embedding_dim:
        raise RuntimeError(
            f"Vector dimension mismatch: "
            f"collection={current_dim}, model={embedding_dim}"
        )

    print(
        f"[INFO] Collection '{collection_name}' exists "
        f"with dimension={current_dim}"
    )


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model path not found: {model_path}"
        )

    print("=" * 70)
    print("[INFO] E5 embedding -> Qdrant")
    print("=" * 70)
    print(f"[INFO] Input:      {input_path}")
    print(f"[INFO] Model:      {model_path}")
    print(f"[INFO] Collection: {args.collection}")
    print(f"[INFO] Qdrant:     {args.qdrant_url}")
    print()

    print("[INFO] Loading embedding model...")

    model = SentenceTransformer(
        str(model_path),
        trust_remote_code=True,
    )

    embedding_dim = model.get_sentence_embedding_dimension()

    if embedding_dim is None:
        raise RuntimeError(
            "Could not determine embedding dimension."
        )

    print(
        f"[INFO] Model loaded. Dimension={embedding_dim}"
    )

    client = QdrantClient(
        url=args.qdrant_url,
        timeout=60,
    )

    ensure_collection(
        client=client,
        collection_name=args.collection,
        embedding_dim=embedding_dim,
        recreate=args.recreate,
    )

    print(f"[INFO] Reading {input_path}")

    records = read_jsonl(
        input_path,
        limit=args.limit,
    )

    if not records:
        print("[DONE] No valid records found.")
        return

    print(f"[INFO] Valid records={len(records)}")

    uploaded = 0
    start_time = time.time()

    for start in range(
        0,
        len(records),
        args.batch_size,
    ):

        batch = records[
            start:start + args.batch_size
        ]

        texts = [
            f"passage: {str(record['text']).strip()}"
            for record in batch
        ]

        embeddings = model.encode(
            texts,
            batch_size=args.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        points: List[PointStruct] = []

        for record, vector in zip(
            batch,
            embeddings,
        ):
            record_id = str(record["id"])

            points.append(
                PointStruct(
                    id=stable_point_id(record_id),
                    vector=vector.tolist(),
                    payload=record,
                )
            )

        for p_start in range(
            0,
            len(points),
            args.upsert_batch_size,
        ):

            upload_points = points[
                p_start:p_start + args.upsert_batch_size
            ]

            client.upsert(
                collection_name=args.collection,
                points=upload_points,
                wait=True,
            )

            uploaded += len(upload_points)

        elapsed = time.time() - start_time
        speed = (
            uploaded / elapsed
            if elapsed > 0
            else 0
        )

        print(
            f"[PROGRESS] "
            f"{uploaded}/{len(records)} "
            f"| {speed:.2f} chunks/sec"
        )

    total_time = time.time() - start_time

    print()
    print("[DONE] Embedding finished")
    print(f"[DONE] Points uploaded: {uploaded}")
    print(
        f"[DONE] Total time: "
        f"{total_time:.1f} seconds"
    )


if __name__ == "__main__":
    main()
