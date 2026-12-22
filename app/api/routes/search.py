# app/api/routes/search.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter

from api.schemas import SearchReq
from services.retrieval_flow_service import run_retrieval_flow
from core.settings import (
    ZNUNY_TICKET_URL,
    MEDIAWIKI2_VIEW_URL,
    MEDIAWIKI39_VIEW_URL,
    MEDIAWIKI_VIEW_URL,
)
from utils.links import znuny_url, mediawiki_url
from utils.text import normalize_query

router = APIRouter(tags=["search"])


def _clean_id(x: Any) -> str:
    s = "" if x is None else str(x).strip()
    return "" if s.lower() in ("none", "null") else s


@router.post("/search")
def search(req: SearchReq) -> List[Dict[str, Any]]:
    """
    Retrieval preview endpoint (no LLM).

    Returns normalized hits with:
      - link
      - title / source / text
      - score / rerank_score / lex_score
      - provenance fields
    """
    qn = normalize_query(req.q or "")

    result = run_retrieval_flow(
        qn,
        req.scope,
        original_query=req.q,
        retr_metrics=False,
        for_chat=bool(req.for_chat),
    )

    hits = result.get("hits") or []
    if not hits:
        return []

    max_k = req.k if req.k is not None else 5
    max_k = min(max_k, len(hits))

    out: List[Dict[str, Any]] = []

    for h in hits[:max_k]:
        meta = h.get("meta", {}) or {}

        title = h.get("title") or "(untitled)"
        source = h.get("source") or ""
        text = h.get("text") or ""

        ticket_number = meta.get("ticket_number") or ""
        ticket_id = meta.get("ticket_id") or ""
        parent_id = meta.get("parent_id") or ""
        page_id = meta.get("page_id")
        rev_id = meta.get("rev_id") or meta.get("revision_id")

        src_l = source.lower()
        wiki_name = (meta.get("wiki") or "").strip().lower()

        url: Optional[str] = None
        raw_link = str(meta.get("url") or meta.get("link") or "").strip()

        if raw_link.startswith(("http://", "https://")):
            url = raw_link
        elif "znuny" in src_l:
            url = znuny_url(
                ZNUNY_TICKET_URL,
                parent_id=parent_id,
                ticket_number=ticket_number or ticket_id,
            )
        elif wiki_name == "wiki39":
            url = mediawiki_url(MEDIAWIKI39_VIEW_URL or MEDIAWIKI_VIEW_URL, title)
        elif wiki_name == "wiki2":
            url = mediawiki_url(MEDIAWIKI2_VIEW_URL or MEDIAWIKI_VIEW_URL, title)
        elif "mediawiki" in src_l:
            url = mediawiki_url(MEDIAWIKI_VIEW_URL, title)

        score = float(h.get("score") or 0.0)
        rerank_score = h.get("rerank_score")

        dense_score = meta.get("_dense")
        lex_score = meta.get("_lex")
        rrf_score = meta.get("_rrf")

        effective_score = meta.get("_effective_score")
        company_boost = meta.get("_company_boost")
        query_boost = meta.get("_query_boost")

        text_out = text if req.full_text else (text[:1200] + ("…" if len(text) > 1200 else ""))

        out.append({
            "link": url or "",
            "source": source,
            "title": title,
            "text": text_out,
            "score": round(float(score), 6),
            "dense_score": round(float(dense_score), 6) if isinstance(dense_score, (int, float)) else None,
            "rerank_score": round(float(rerank_score), 6) if isinstance(rerank_score, (int, float)) else None,
            "lex_score": round(float(lex_score), 6) if isinstance(lex_score, (int, float)) else None,
            "rrf_score": (
                round(float(rrf_score), 6)
                if isinstance(rrf_score, (int, float))
                else None
            ),
            # useful debug/ranking fields
            "effective_score": round(float(effective_score), 6) if isinstance(effective_score, (int, float)) else None,
            "company_boost": round(float(company_boost), 6) if isinstance(company_boost, (int, float)) else None,
            "query_boost": round(float(query_boost), 6) if isinstance(query_boost, (int, float)) else None,

            # provenance
            "ticket_number": _clean_id(ticket_number),
            "ticket_id": _clean_id(ticket_id),
            "parent_id": _clean_id(parent_id),
            "page_id": _clean_id(page_id),
            "rev_id": _clean_id(rev_id),
            "id": _clean_id(meta.get("id")),
            "created": meta.get("created") or "",
        })

    return out