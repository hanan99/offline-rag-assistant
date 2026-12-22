#!/usr/bin/env sh
set -e

APP="app.api.server:app"
HOST="0.0.0.0"
PORT="${PORT:-8000}"

if command -v gunicorn >/dev/null 2>&1; then
  echo "[entrypoint] starting gunicorn on :$PORT"
  exec gunicorn -k uvicorn.workers.UvicornWorker "$APP" --bind "$HOST:$PORT" --timeout 180
else
  echo "[entrypoint] gunicorn not found; falling back to uvicorn on :$PORT"
  exec uvicorn "$APP" --host "$HOST" --port "$PORT" --timeout-keep-alive 120
fi
