#!/usr/bin/env python3
"""
embed_upsert.py – Embed a JSONL corpus and upsert to Qdrant.

Env:
  QDRANT_URL (default http://qdrant:6333)
  EMBED_MODEL (default /models/bge-m3)
  CPU_THREADS (optional; default uses OS)
Args:
  --in <file>             Input JSONL (id, text, source, title, parent_id)
  --collection <name>     Qdrant collection
  --reset                 Drop & recreate collection before upsert
  --batch <N>             Encode batch size (default 64; lower if RAM is tight)

Example:
  env EMBED_BATCH=8 CPU_THREADS=2 \\
  python /app/scripts/embed_upsert.py \\
     --in /app/data/export/parent_plus_wiki_chunks.jsonl \\
     --collection parent_plus_wiki --reset --batch 8
"""
import argparse, hashlib, json, os, pathlib, time, gc
import numpy as np, requests
from sentence_transformers import SentenceTransformer

def stable_int_id(s: str) -> int:
    h = hashlib.sha1(s.encode("utf-8", "ignore")).digest()
    return int.from_bytes(h[:8], "big", signed=False)

def l2_norm(m):
    m = np.asarray(m, dtype="float32")
    n = np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    return (m / n).astype("float32")

def ensure_collection(q, coll, size=1024, distance="Cosine", reset=False):
    r = requests.get(f"{q}/collections/{coll}", timeout=10)
    if r.status_code == 200 and reset:
        requests.delete(f"{q}/collections/{coll}", timeout=30).raise_for_status()
        r = requests.get(f"{q}/collections/{coll}", timeout=10)
    if r.status_code != 200:
        requests.put(f"{q}/collections/{coll}",
                     json={"vectors": {"size": size, "distance": distance}},
                     timeout=30).raise_for_status()

def count_points(q, coll):
    r = requests.post(f"{q}/collections/{coll}/points/count", json={"exact": True}, timeout=20)
    r.raise_for_status()
    return r.json()["result"]["count"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--batch", type=int, default=int(os.getenv("EMBED_BATCH", "64")))
    args = ap.parse_args()

    Q = os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/")
    M = os.getenv("EMBED_MODEL", "/models/bge-m3")

    # limit CPU threads if set
    try:
        import torch
        if os.getenv("CPU_THREADS"):
            torch.set_num_threads(int(os.getenv("CPU_THREADS")))
    except Exception:
        pass

    src = pathlib.Path(args.inp)
    if not src.exists():
        raise SystemExit(f"Input not found: {src}")

    ensure_collection(Q, args.collection, 1024, "Cosine", reset=args.reset)

    model = SentenceTransformer(M, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    if dim != 1024:
        raise SystemExit(f"Model dim {dim} != 1024 (expected)")

    seen = upserts = 0
    t0 = time.time()
    batch_text, batch_meta = [], []

    with src.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            txt = (o.get("text") or "").strip()
            if not txt:
                continue
            pid = stable_int_id(o.get("id") or f"{o.get('source')}:{seen}")
            payload = {
                "source":    o.get("source"),
                "title":     o.get("title"),
                "parent_id": o.get("parent_id") or o.get("page_id"),
                "doc_id":    o.get("id"),
                "text":      txt,
            }
            batch_text.append(txt)
            batch_meta.append({"id": pid, "payload": payload})
            seen += 1

            if len(batch_text) >= args.batch:
                em = model.encode(batch_text, batch_size=args.batch, convert_to_numpy=True, normalize_embeddings=False)
                em = l2_norm(em)
                points = [{**m, "vector": v.tolist()} for m, v in zip(batch_meta, em)]
                requests.put(f"{Q}/collections/{args.collection}/points",
                             json={"points": points}, timeout=180).raise_for_status()
                upserts += len(points)
                if upserts % 200 == 0:
                    print(f"[prog] upserted={upserts} elapsed={time.time()-t0:.1f}s", flush=True)
                del em, points
                batch_text.clear(); batch_meta.clear()
                gc.collect()

    if batch_text:
        em = model.encode(batch_text, batch_size=args.batch, convert_to_numpy=True, normalize_embeddings=False)
        em = l2_norm(em)
        points = [{**m, "vector": v.tolist()} for m, v in zip(batch_meta, em)]
        requests.put(f"{Q}/collections/{args.collection}/points",
                     json={"points": points}, timeout=180).raise_for_status()
        upserts += len(points)
        print(f"[prog] upserted={upserts} elapsed={time.time()-t0:.1f}s", flush=True)

    cnt = count_points(Q, args.collection)
    print(f"[done] lines_seen={seen} upserted={upserts} qdrant_count={cnt} took={time.time()-t0:.1f}s collection={args.collection}")

if __name__ == "__main__":
    main()








"""After embedding, sanity check retrieval directly against Qdrant:

docker compose exec -T api python - <<'PY'
import os, requests, numpy as np
from sentence_transformers import SentenceTransformer

Q="http://qdrant:6333"
C="parent_plus_wiki"
MODEL=os.getenv("EMBED_MODEL","/models/bge-m3")

def l2(v):
    v=np.asarray(v, dtype="float32"); n=np.linalg.norm(v)+1e-12
    return (v/n).astype("float32")

    # encode a query
query="reverse proxy or Endpoint Central"
m=SentenceTransformer(MODEL, device="cpu")
qv=l2(m.encode([query], convert_to_numpy=True, normalize_embeddings=False)[0])
r=requests.post(f"{Q}/collections/{C}/points/search",
                json={"vector":qv.tolist(),"limit":5,"with_payload":True})
print("HTTP", r.status_code)
for i,x in enumerate(r.json().get("result",[]),1):
    p=x["payload"]; print(i, f"score={x['score']:.3f}", p.get("source"), p.get("title"))
PY


"""