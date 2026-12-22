# Install GLiNER only when explicitly enabled (requires internet if not already installed).
#!/bin/sh

set -eu

# Force offline/local behavior for Hugging Face / Transformers.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"

# Default local GLiNER model path inside Docker.
export GLINER_MODEL_PATH="${GLINER_MODEL_PATH:-/models/gliner/gliner_medium-v2.1-local}"

# Install GLiNER only when explicitly enabled.
# Installation uses only local wheels mounted under /models.
if [ "${USE_GLINER:-false}" = "true" ] || [ "${USE_GLINER:-false}" = "1" ]; then
    echo "[entrypoint] USE_GLINER enabled"

    python - <<'PY' || {
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("gliner") else 1)
PY
        echo "[entrypoint] Installing GLiNER from PyPI..."
        python -m pip install onnxruntime sentencepiece gliner
    }

    echo "[entrypoint] Checking GLiNER import..."
    python - <<'PY'
from gliner import GLiNER
print("[entrypoint] GLiNER import OK")
PY
else
    echo "[entrypoint] USE_GLINER disabled"
fi

exec "$@"
