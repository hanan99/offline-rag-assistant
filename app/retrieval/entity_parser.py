# app/retrieval/entity_parser.py
from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

# Force local/offline behavior for GLiNER/Transformers.
# This prevents accidental Hugging Face downloads in production.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

logger = logging.getLogger("rag.usage")

DEFAULT_GLINER_MODEL_PATH = os.getenv(
    "GLINER_MODEL_PATH",
    "/models/gliner/gliner_medium-v2.1",
)

USE_GLINER = os.getenv("USE_GLINER", "false").lower() in {
    "1",
    "true",
    "yes",
    "on",
}

GLINER_LABELS = [
    "company",
    "customer",
    "person",
    "software product",
    "system",
    "server",
    "hostname",
    "network device",
]


def _normalize_entity_text(text: str) -> str:
    text = (text or "").strip()
    text = text.strip(" .,:;?!()[]{}<>\"'")
    return " ".join(text.split())


@lru_cache(maxsize=1)
def get_gliner_model() -> Optional[Any]:
    """
    Lazily load local GLiNER model.

    Important:
    - Uses a local path only.
    - If the model/package is missing, returns None instead of crashing API.
    """
    if not USE_GLINER:
        logger.info("[entity-parser] GLiNER disabled by USE_GLINER=false")
        return None

    model_path = DEFAULT_GLINER_MODEL_PATH

    if not os.path.exists(model_path):
        logger.warning("[entity-parser] GLiNER model path not found: %s", model_path)
        return None

    try:
        from gliner import GLiNER
    except Exception as e:
        logger.warning("[entity-parser] GLiNER package not available: %s", e)
        return None

    try:
        logger.warning("[entity-parser] loading GLiNER model from %s", model_path)
        model = GLiNER.from_pretrained(model_path)
        logger.warning("[entity-parser] GLiNER loaded")
        return model
    except Exception as e:
        logger.exception("[entity-parser] failed to load GLiNER: %s", e)
        return None


def parse_entities_with_gliner(
    query: str,
    *,
    threshold: float = 0.35,
) -> Dict[str, Any]:
    """
    Extract soft entity candidates from the query.

    This never creates hard filters.
    It only returns soft signals for later retrieval boosting.
    """
    query = query or ""
    model = get_gliner_model()

    result: Dict[str, Any] = {
        "enabled": USE_GLINER,
        "available": model is not None,
        "entities": [],
        "company_candidates": [],
        "person_candidates": [],
        "software_candidates": [],
        "system_candidates": [],
        "server_candidates": [],
        "hostname_candidates": [],
        "network_device_candidates": [],
    }

    if model is None or not query.strip():
        return result

    try:
        entities = model.predict_entities(
            query,
            GLINER_LABELS,
            threshold=threshold,
        )
    except Exception as e:
        logger.exception("[entity-parser] GLiNER prediction failed: %s", e)
        return result

    cleaned_entities: List[Dict[str, Any]] = []

    for ent in entities or []:
        text = _normalize_entity_text(str(ent.get("text") or ""))
        label = str(ent.get("label") or "").lower().strip()

        try:
            score = float(ent.get("score") or 0.0)
        except Exception:
            score = 0.0

        if not text or not label:
            continue

        item = {
            "text": text,
            "label": label,
            "score": score,
        }

        cleaned_entities.append(item)

        if label in {"company", "customer"}:
            result["company_candidates"].append(item)
        elif label == "person":
            result["person_candidates"].append(item)
        elif label == "software product":
            result["software_candidates"].append(item)
        elif label == "system":
            result["system_candidates"].append(item)
        elif label == "server":
            result["server_candidates"].append(item)
        elif label == "hostname":
            result["hostname_candidates"].append(item)
        elif label == "network device":
            result["network_device_candidates"].append(item)

    result["entities"] = cleaned_entities
    return result


def best_entity_text(items: List[Dict[str, Any]]) -> Optional[str]:
    """
    Return highest-score entity text from a candidate list.
    """
    if not items:
        return None

    items = sorted(
        items,
        key=lambda x: float(x.get("score") or 0.0),
        reverse=True,
    )

    return items[0].get("text")