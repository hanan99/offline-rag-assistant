#!/usr/bin/env bash
set -euo pipefail

BASIC_USER="${BASIC_USER:?Set BASIC_USER}"
BASIC_PASS="${BASIC_PASS:?Set BASIC_PASS}"
API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-443}"
SINCE="${SINCE:-10m}"

echo "== docker compose ps =="
docker compose ps

echo -e "\n== Gateway / Basic Auth check =="
set +e
curl -skI https://${API_HOST}:${API_PORT}/ | head -n 5
set -e

echo -e "\n== API /api/health (through gateway) =="
set +e
curl -sk -u "${BASIC_USER}:${BASIC_PASS}" https://${API_HOST}:${API_PORT}/api/health; echo
set -e

echo -e "\n== API /api/chat ping (LLM only; won't need retrieval) =="
set +e
curl -sk -u "${BASIC_USER}:${BASIC_PASS}" -H 'Content-Type: application/json' \
  -d '{"q":"Say ping once."}' https://${API_HOST}:${API_PORT}/api/chat; echo
set -e

echo -e "\n== Ollama reachable & models =="
set +e
curl -s http://127.0.0.1:11434/api/tags | jq '.models[].name' 2>/dev/null || curl -s http://127.0.0.1:11434/api/tags
set -e

echo -e "\n== Qdrant reachable & collections =="
set +e
docker compose exec -T api python - <<'PY'
import requests
try:
    r = requests.get("http://qdrant:6333/collections", timeout=5)
    print("Qdrant status:", r.status_code)
    print((r.text or "")[:400])
except Exception as e:
    print("Qdrant check error:", e)
PY
set -e

echo -e "\n== API logs (errors in last ${SINCE}) =="
set +e
docker compose logs --since=${SINCE} api | grep -iE 'error|exception|traceback|critical' || echo "no recent api errors"
set -e

echo -e "\n== Gateway logs (errors in last ${SINCE}) =="
set +e
docker compose logs --since=${SINCE} gateway | grep -iE 'error|crit|alert|emerg' || echo "no recent gateway errors"
set -e

echo -e "\n== UI container responding (internal) =="
set +e
docker compose exec -T api python - <<'PY'
import requests
try:
    r = requests.get("http://ui:8501", timeout=5)
    print("UI status:", r.status_code)
except Exception as e:
    print("UI check error:", e)
PY
set -e

echo -e "\n== Exporter outputs present (host bind) =="
ls -lh data/export || true
wc -l data/export/*.jsonl 2>/dev/null || echo "no jsonl files yet"

echo -e "\n== Compose config (volumes under api) =="
docker compose config | awk '/^  api:/{flag=1} flag{print} /^  [a-zA-Z0-9_-]+:/{if($2!~/:/ && $1!="api:") exit}'

echo -e "\n== Disk space and Docker usage =="
df -h | sed -n '1,5p'
docker system df
