#!/usr/bin/env bash
set -euo pipefail
red(){ printf "\e[31m%s\e[0m\n" "$*"; }; green(){ printf "\e[32m%s\e[0m\n" "$*"; }

echo "[1] api health"; docker compose exec -T api python - <<'PY'
import urllib.request; print(urllib.request.urlopen("http://127.0.0.1:8000/health").read().decode())
PY

echo "[2] embedder dim"; docker compose exec -T api python - <<'PY'
import os; from sentence_transformers import SentenceTransformer as ST
m=ST(os.getenv("EMBED_MODEL")); print("dim=",m.get_sentence_embedding_dimension())
PY

echo "[3] qdrant collections"; docker compose exec -T api python - <<'PY'
import json, urllib.request; print(urllib.request.urlopen("http://qdrant:6333/collections").read().decode()[:200])
PY

echo "[4] retrieve"; docker compose exec -T api python - <<'PY'
from retrieval.retriever import retrieve
hs=retrieve("VPN password policy",k=4); print("hits:",len(hs)); assert hs and all(h.get("text") for h in hs)
PY

echo "[5] chat"; docker compose exec -T api python - <<'PY'
import json, urllib.request; req=urllib.request.Request("http://127.0.0.1:8000/chat",
    data=json.dumps({"q":"According to IT:Password-Policy, what is the minimum password length? Quote and cite."}).encode(),
    headers={"Content-Type":"application/json"})
data=json.loads(urllib.request.urlopen(req).read().decode()); print(data["answer"][:120]); assert data.get("sources")
PY
green "OK: smoke tests passed"
