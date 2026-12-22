#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, os, sqlite3, sys, time, uuid
from typing import Any, Dict, List, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer


def load_state(path: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"line_no": 0, "upserted": 0, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_state(path: str, st: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def ensure_cache(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("CREATE TABLE IF NOT EXISTS emb (id TEXT PRIMARY KEY, vec BLOB NOT NULL);")
    return conn


def cache_get_many(conn: sqlite3.Connection, ids: List[str]) -> Dict[str, np.ndarray]:
    if not ids:
        return {}
    out: Dict[str, np.ndarray] = {}
    step = 900
    for i in range(0, len(ids), step):
        chunk = ids[i:i+step]
        q = "SELECT id, vec FROM emb WHERE id IN (%s)" % ",".join(["?"] * len(chunk))
        for _id, blob in conn.execute(q, chunk):
            out[_id] = np.frombuffer(blob, dtype=np.float32)
    return out


def cache_put_many(conn: sqlite3.Connection, items: List[Tuple[str, np.ndarray]]) -> None:
    if not items:
        return
    rows = [(k, v.astype(np.float32).tobytes()) for k, v in items]
    conn.executemany("INSERT OR REPLACE INTO emb(id, vec) VALUES(?, ?)", rows)
    conn.commit()


def stable_point_id(text_id: str) -> str:
    # deterministic UUID from your source id string
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "company_docs:" + text_id))


def ensure_collection(qc: QdrantClient, name: str, dim: int) -> None:
    # idempotent create
    try:
        qc.get_collection(name)
        return
    except Exception:
        pass
    qc.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--qdrant-url", default="http://localhost:6333")
    ap.add_argument("--embed-model", default="/path/to/intfloat__multilingual-e5-large")    # <-- Replace with real path
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--state", default="path/to/embed_company_docs_unified_e5.json")        # <-- Replace with real path
    ap.add_argument("--cache", default="path/to/company_docs_unified_e5.sqlite")            # <-- Replace with real path
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--recreate", action="store_true", help="create collection if missing")
    ap.add_argument("--wait", action="store_true", help="wait for qdrant upserts to commit")
    args = ap.parse_args()

    if not os.path.exists(args.inp):
        print(f"ERROR: input not found: {args.inp}", file=sys.stderr)
        return 2

    st = load_state(args.state)
    start_line = int(st.get("line_no", 0))

    print(f"[embed] input={args.inp}")
    print(f"[embed] collection={args.collection} qdrant={args.qdrant_url}")
    print(f"[embed] model={args.embed_model} batch={args.batch}")
    print(f"[embed] resume_from_line={start_line} state={args.state}")
    print(f"[embed] cache={args.cache}")

    model = SentenceTransformer(args.embed_model, device="cpu")
    dim = model.get_sentence_embedding_dimension()

    qc = QdrantClient(url=args.qdrant_url)
    if args.recreate:
        ensure_collection(qc, args.collection, dim)

    cache = ensure_cache(args.cache)

    processed = 0
    upserted = int(st.get("upserted", 0))

    batch_rows: List[Dict[str, Any]] = []
    batch_ids: List[str] = []

    with open(args.inp, "r", encoding="utf-8") as f:
        for _ in range(start_line):
            if not f.readline():
                print("[embed] reached EOF while skipping; nothing to do.")
                return 0

        line_no = start_line
        while True:
            line = f.readline()
            if not line:
                break
            line_no += 1

            row = json.loads(line)
            src_id = str(row.get("id", "")).strip()
            text = (row.get("text") or "").strip()
            if not src_id or not text:
                st["line_no"] = line_no
                save_state(args.state, st)
                continue

            batch_rows.append(row)
            batch_ids.append(src_id)

            if len(batch_rows) >= args.batch:
                cached = cache_get_many(cache, batch_ids)
                missing_idx = [i for i, _id2 in enumerate(batch_ids) if _id2 not in cached]

                new_items: List[Tuple[str, np.ndarray]] = []
                if missing_idx:
                    texts = [("passage: " + (batch_rows[i].get("text") or "").strip()) for i in missing_idx]
                    vecs = model.encode(
                        texts,
                        batch_size=min(32, len(texts)),
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                    for j, i in enumerate(missing_idx):
                        _id2 = batch_ids[i]
                        cached[_id2] = vecs[j].astype(np.float32)
                        new_items.append((_id2, cached[_id2]))
                    cache_put_many(cache, new_items)

                points: List[PointStruct] = []
                for r in batch_rows:
                    pid_src = str(r["id"])
                    vec = cached[pid_src]
                    payload = dict(r)
                    payload["text_id"] = pid_src  # keep original id explicitly
                    points.append(PointStruct(id=stable_point_id(pid_src), vector=vec.tolist(), payload=payload))

                qc.upsert(collection_name=args.collection, points=points, wait=args.wait)

                upserted += len(points)
                processed += len(points)

                st["line_no"] = line_no
                st["upserted"] = upserted
                save_state(args.state, st)

                if upserted % 5000 == 0:
                    print(f"[embed] upserted={upserted} line_no={line_no}")

                batch_rows.clear()
                batch_ids.clear()

                if args.limit and processed >= args.limit:
                    print(f"[embed] LIMIT reached: processed={processed}")
                    break

    if batch_rows:
        cached = cache_get_many(cache, batch_ids)
        missing_idx = [i for i, _id2 in enumerate(batch_ids) if _id2 not in cached]
        new_items: List[Tuple[str, np.ndarray]] = []
        if missing_idx:
            texts = [("passage: " + (batch_rows[i].get("text") or "").strip()) for i in missing_idx]
            vecs = model.encode(
                texts,
                batch_size=min(32, len(texts)),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for j, i in enumerate(missing_idx):
                _id2 = batch_ids[i]
                cached[_id2] = vecs[j].astype(np.float32)
                new_items.append((_id2, cached[_id2]))
            cache_put_many(cache, new_items)

        points: List[PointStruct] = []
        for r in batch_rows:
            pid_src = str(r["id"])
            vec = cached[pid_src]
            payload = dict(r)
            payload["text_id"] = pid_src
            points.append(PointStruct(id=stable_point_id(pid_src), vector=vec.tolist(), payload=payload))

        qc.upsert(collection_name=args.collection, points=points, wait=args.wait)

        upserted += len(points)
        st["line_no"] = line_no
        st["upserted"] = upserted
        save_state(args.state, st)

    print(f"[embed] DONE upserted={upserted} state={args.state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
