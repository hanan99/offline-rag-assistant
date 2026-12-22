# app/api/routes/diag.py
# ✅✅
from __future__ import annotations

from fastapi import APIRouter

from core.settings import (
    RETRIEVAL_DISABLED,
    TOP_K,
    MIN_S,
    STRICT_MIN_TOP_SCORE,
    STRICT_MIN_AVG_TOPK,
    STRICT_AVG_K,
    USE_RERANKER,
    QDRANT_COLLECTION,

)
from services.retrieval_service import get_retriever
from utils.text import json_safe

router = APIRouter(tags=["diag"])


@router.get("/diag/retriever")
def retriever_diag():
    """
    Diagnostic endpoint to check whether the retriever is ready
    and which retrieval settings are currently active.
    """
    retr = get_retriever()
    if retr is None:
        return {"ready": False, "reason": "RETR not initialized"}

    # actual retriever state, if exposed by the retriever object
    use_reranker_attr = None
    for attr in ("use_reranker", "rerank_enabled", "enable_rerank"):
        if hasattr(retr, attr):
            try:
                use_reranker_attr = bool(getattr(retr, attr))
            except Exception:
                use_reranker_attr = None
            break

    return {
        "ready": True,

        # retrieval defaults from loaded settings
        "retrieval_disabled": RETRIEVAL_DISABLED,
        "top_k_default": TOP_K,
        "min_score_default": MIN_S,
        "default_scope": getattr(retr, "default_scope", "mixed"),

        # reranker: configured vs actual
        "use_reranker": {
            "env": USE_RERANKER,
            "retriever": use_reranker_attr,
            "keep_top": getattr(retr, "keep_top", None),
        },

        # active collections from settings
        "collection": QDRANT_COLLECTION,
        "scope_behavior": {
            "mixed": "no source filter",
            "wiki": "filter source in ['wiki39', 'wiki2']",
            "znuny": "filter source = 'znuny'",
        },

        # last retrieval metrics, made JSON-safe
        "last_metrics": json_safe(getattr(retr, "last_metrics", {})),

        # strict abstention thresholds
        "strict": {
            "min_top_score": STRICT_MIN_TOP_SCORE,
            "min_avg_topk": STRICT_MIN_AVG_TOPK,
            "avg_k": STRICT_AVG_K,
        },
    }