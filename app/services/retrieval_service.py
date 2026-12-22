# app/services/retrieval_service.py
from __future__ import annotations

import logging
from typing import Optional, List, Dict, Any, Tuple, Union
from retrieval.query_parser import parse_query

from core.settings import (
    RETRIEVAL_DISABLED,
    TOP_K,
    MIN_S,
    DEFAULT_SCOPE,
)

logger = logging.getLogger("rag.usage")

RawHit = Dict[str, Any]
RetrievalMetrics = Dict[str, Any]
RetrievalResult = Union[List[RawHit], Tuple[List[RawHit], RetrievalMetrics]]

# Initialize retriever once at import time
try:
    from retrieval.retriever import get_retriever as get_retriever_impl
    _RETR = get_retriever_impl()
except Exception as e:
    _RETR = None
    logger.exception("[retrieval-service] retriever init failed: %s", e)


def get_retriever():
    """
    Return singleton retriever instance, or None if initialization failed.
    """
    return _RETR


def close_retriever() -> None:
    """
    Best-effort cleanup on shutdown.
    """
    global _RETR
    try:
        if _RETR is not None and hasattr(_RETR, "close_lex_con"):
            _RETR.close_lex_con()
    except Exception:
        logger.exception("[retrieval-service] retriever cleanup failed")


def normalize_scope(scope: Optional[str]) -> str:
    """
    Normalize scope to one of: mixed, wiki, znuny.
    Fallback to DEFAULT_SCOPE for invalid input.
    """
    s = (scope or DEFAULT_SCOPE).strip().lower()
    return s if s in {"mixed", "wiki", "znuny"} else DEFAULT_SCOPE


def do_retrieve(
    query: str,
    top_k: Optional[int] = None,
    min_score: Optional[float] = None,
    source_filter: Optional[str] = None,
    parent_filter: Optional[str] = None,
    scope: Optional[str] = None,
    for_chat: bool = False,
    return_metrics: bool = False,
) -> RetrievalResult:
    """
    Thin wrapper around retriever.search() with a stable return shape.

    Returns:
      - List[hits] when return_metrics=False
      - (List[hits], metrics_dict) when return_metrics=True
    """
    retr = get_retriever()

    if retr is None or RETRIEVAL_DISABLED or not (query or "").strip():
        return ([], {}) if return_metrics else []

    try:
        parsed = parse_query(query)

        logger.warning(
            "[query-parser] reason=%s hard_filters=%s soft_signals=%s cleaned_query=%r original_query=%r",
            parsed.reason,
            parsed.hard_filters,
            parsed.soft_signals,
            parsed.cleaned_query,
            parsed.original_query,
        )
        result = retr.search(
            query=query,
            top_k=top_k if top_k is not None else TOP_K,
            min_score=min_score if min_score is not None else MIN_S,
            source_filter=source_filter,
            parent_filter=parent_filter,
            scope=normalize_scope(scope),
            for_chat=for_chat,
            return_metrics=return_metrics,
            hard_filters=parsed.hard_filters,
        )

        if return_metrics:
            hits, metrics = result
            metrics = dict(metrics or {})

            metrics["query_parser"] = {
                "company_candidate": parsed.company_candidate,
                "company_confidence": (
                    parsed.soft_signals
                    .get("company_candidate", {})
                    .get("confidence")
                    if isinstance(parsed.soft_signals, dict)
                    else None
                ),
                "software_candidate": (
                    parsed.soft_signals.get("software_candidate")
                    if isinstance(parsed.soft_signals, dict)
                    else None
                ),
                "cleaned_query": parsed.cleaned_query,
                "reason": parsed.reason,
            }

            return hits or [], metrics

        return result or []

    except Exception:
        logger.exception(
            "[retrieval-service] retrieval failed | query=%r scope=%r for_chat=%s return_metrics=%s",
            query,
            scope,
            for_chat,
            return_metrics,
        )
        return ([], {}) if return_metrics else []