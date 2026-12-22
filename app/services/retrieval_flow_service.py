# app/services/retrieval_flow_service.py
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from core.settings import (
    STRICT_AVG_K,
    OLLAMA_URL,
    TEMPORAL_INTENT_ENABLED,
    TEMPORAL_INTENT_LLM_MODEL,
    TEMPORAL_INTENT_TIMEOUT,
    QUERY_PLANNER_ENABLED,
    QUERY_PLANNER_URL,
    QUERY_PLANNER_MODEL,
    QUERY_PLANNER_TIMEOUT,
)
from services.aggregation_service import group_hits_by_page

from retrieval.query_parser import build_query_plan
from services.retrieval_service import do_retrieve, get_retriever
from utils.extractors import (
    company_match_strength,
    filter_hits_by_company,
    norm_company_tokens,
    target_company_from_query,
)
from utils.text import json_safe
from utils.temporal_intent import detect_temporal_intent

logger = logging.getLogger("rag.usage")


_QUERY_RANK_STOPWORDS = {
    "who", "what", "which", "where", "when", "how",
    "chi", "cosa", "quale", "quali", "come", "dove", "quando",
    "is", "are", "was", "were", "sono", "e", "ed", "and",
    "the", "a", "an", "il", "lo", "la", "i", "gli", "le",
    "of", "for", "in", "per", "di", "del", "della", "dei", "degli", "delle",
    "company", "azienda", "cliente", "client", "customer",
    "have", "abbiamo", "there", "here",
    "it", "its",
}

_QUERY_RANK_SYNONYMS = {
    # English query terms -> Italian document terms
    "responsible": {
        "responsible",
        "responsabile",
        "referente",
    },
    "person": {
        "person",
        "persona",
        "personale",
        "nominativo",
    },
    "contact": {
        "contact",
        "contatto",
        "referente",
    },
    "manager": {
        "manager",
        "responsabile",
    },

    # Italian query terms -> English document terms
    "responsabile": {
        "responsabile",
        "responsible",
        "manager",
        "owner",
    },
    "referente": {
        "referente",
        "contact",
        "representative",
    },
    "persona": {
        "persona",
        "person",
        "personale",
        "nominativo",
    },
    "contatto": {
        "contatto",
        "contact",
        "referente",
    },
}

def _to_float(x: Any) -> Optional[float]:
    try:
        return float(x) if x is not None else None
    except Exception:
        return None


def _first_non_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def gate_score(hit: Dict[str, Any]) -> float:
    rerank_score = hit.get("rerank_score")
    if isinstance(rerank_score, (int, float)):
        return float(rerank_score)

    meta = hit.get("meta") or {}
    dense_score = meta.get("_dense")
    if isinstance(dense_score, (int, float)):
        return float(dense_score)

    raw_score = hit.get("score")
    return float(raw_score) if isinstance(raw_score, (int, float)) else 0.0


def raw_gate_score(hit: Dict[str, Any]) -> float:
    """
    Dense-only confidence used for answer gating / abstention.
    This should stay conservative and should not include lexical or product boosts.
    """
    meta = hit.get("meta") or {}

    dense_score = meta.get("_dense")
    if isinstance(dense_score, (int, float)):
        return float(dense_score)

    retrieval_kind = meta.get("_retrieval") or hit.get("_retrieval")
    if hit.get("_rrf") is not None or meta.get("_rrf") is not None or retrieval_kind == "bm25":
        return 0.0

    raw_score = hit.get("score")
    return float(raw_score) if isinstance(raw_score, (int, float)) else 0.0


def normalize_hit(raw_hit: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize a raw retriever hit into a stable shape:

      {
        "title": str,
        "source": str,
        "text": str,
        "score": float,
        "rerank_score": Optional[float],
        "meta": {...}
      }
    """
    payload = raw_hit.get("payload") if isinstance(raw_hit.get("payload"), dict) else {}

    nested_meta: Dict[str, Any] = {}
    if isinstance(payload.get("meta"), dict):
        nested_meta = payload.get("meta")
    elif isinstance(payload.get("metadata"), dict):
        nested_meta = payload.get("metadata")

    title = _first_non_none(
        payload.get("title"),
        payload.get("page_title"),
        payload.get("name"),
        nested_meta.get("title"),
        nested_meta.get("page_title"),
        raw_hit.get("title"),
        raw_hit.get("page_title"),
        "(untitled)",
    )

    source = _first_non_none(
        payload.get("source"),
        nested_meta.get("source"),
        raw_hit.get("source"),
        "doc",
    )

    text = _first_non_none(
        payload.get("chunk"),
        payload.get("text"),
        payload.get("content"),
        payload.get("snippet"),
        nested_meta.get("chunk"),
        nested_meta.get("text"),
        nested_meta.get("content"),
        nested_meta.get("snippet"),
        raw_hit.get("text"),
        raw_hit.get("chunk"),
        raw_hit.get("content"),
        raw_hit.get("snippet"),
        "",
    )

    score = (
        _to_float(raw_hit.get("score"))
        or _to_float(payload.get("score"))
        or _to_float(nested_meta.get("score"))
        or 0.0
    )

    rerank_score = _first_non_none(
        _to_float(raw_hit.get("_rerank")),
        _to_float(raw_hit.get("rerank_score")),
        _to_float(payload.get("_rerank")),
        _to_float(payload.get("rerank_score")),
        _to_float(nested_meta.get("_rerank")),
        _to_float(nested_meta.get("rerank_score")),
    )

    dense_score = _first_non_none(
        _to_float(raw_hit.get("_dense")),
        _to_float(raw_hit.get("dense_score")),
        _to_float(payload.get("_dense")),
        _to_float(payload.get("dense_score")),
        _to_float(nested_meta.get("_dense")),
        _to_float(nested_meta.get("dense_score")),
    )

    lex_score = _first_non_none(
        _to_float(raw_hit.get("_lex")),
        _to_float(raw_hit.get("lex_score")),
        _to_float(payload.get("_lex")),
        _to_float(payload.get("lex_score")),
        _to_float(nested_meta.get("_lex")),
        _to_float(nested_meta.get("lex_score")),
    )

    rrf_score = _first_non_none(
        _to_float(raw_hit.get("_rrf")),
        _to_float(payload.get("_rrf")),
        _to_float(nested_meta.get("_rrf")),
    )

    meta: Dict[str, Any] = {}

    if dense_score is not None:
        meta["_dense"] = float(dense_score)
    if lex_score is not None:
        meta["_lex"] = float(lex_score)
    if rrf_score is not None:
        meta["_rrf"] = float(rrf_score)

    important_keys = (
        "ticket_number", "ticket_id", "page_id", "revision_id", "rev_id",
        "parent_id", "doc_id", "created", "id", "link", "url", "wiki",
        "customer_user", "queue", "state", "company", "client", "customer",
        "organization", "owner", "responsible", "department", "role", "roles",
        "group", "team", "namespace", "tags", "meta_source", "_retrieval",
    )

    for key in important_keys:
        value = _first_non_none(
            payload.get(key),
            nested_meta.get(key),
            raw_hit.get(key),
        )
        if value is not None:
            meta[key] = value

    for source_dict in (nested_meta, payload):
        for key, value in source_dict.items():
            if key in meta:
                continue
            if key in {"text", "chunk", "content", "snippet", "meta", "metadata", "vector"}:
                continue
            if isinstance(value, (str, int, float, bool)) or value is None:
                meta[key] = value

    return {
        "title": str(title).strip(),
        "source": str(source).strip(),
        "text": str(text).strip(),
        "score": float(score),
        "rerank_score": float(rerank_score) if isinstance(rerank_score, (int, float)) else None,
        "meta": meta,
    }


def _retrieval_source_bucket(source: str, meta: Optional[Dict[str, Any]] = None) -> str:
    meta = meta or {}
    joined = " ".join([
        str(source or "").lower(),
        str(meta.get("source") or "").lower(),
        str(meta.get("wiki") or "").lower(),
        str(meta.get("meta_source") or "").lower(),
    ])

    if any(x in joined for x in ("mediawiki", "wiki39", "wiki2", "docscomm")):
        return "mediawiki"
    if any(x in joined for x in ("znuny", "otrs")):
        return "znuny"
    return "other"


def _src_weight(hit: Dict[str, Any]) -> float:
    bucket = _retrieval_source_bucket(hit.get("source"), hit.get("meta") or {})
    if bucket == "mediawiki":
        return 0.12
    if bucket == "znuny":
        return -0.02
    return 0.0


def _query_is_rubrica_lookup(query: str) -> bool:
    q = (query or "").lower()
    return (
        "rubrica interna" in q
        or "rubrica" in q
        or "rubriche" in q
        or "numero interno" in q
        or "interno di" in q
        or "internal directory" in q
        or "internal number" in q
        or "internal extension" in q
        or "extension" in q
    )


def _clean_company_hint(company_hint: Optional[str], query: str) -> Optional[str]:
    """
    Clean bad company hints extracted from direct or rewritten queries.

    Examples:
    - "the IT person at CompanyA" -> "CompanyA"
    - "Mario Rossi di CompanyA" -> "CompanyA"
    - "contact information for the IT person at CompanyA" -> "CompanyA"
    """
    if not company_hint:
        return None

    h = re.sub(r"\s+", " ", str(company_hint)).strip()
    if not h:
        return None

    # If the extractor captured "Person di Company", keep the final company side.
    # This is important for:
    # "dimmi il Rubrica Interna di Mario Rossi di CompanyA"
    m = re.search(r"(?i)\bdi\s+(.+?)\s+di\s+(.+)$", h)
    if m:
        h = m.group(2).strip()

    # If extractor included query wording before at/per/for/di, keep only the likely company part.
    patterns = [
        r"(?i)\b(?:at|for|in|inside|presso|per|di)\s+(.+)$",
        r"(?i)\b(?:company|azienda|cliente|customer)\s+(.+)$",
    ]

    for p in patterns:
        m = re.search(p, h)
        if m:
            h = m.group(1).strip()
            break

    # Remove common role/contact words that are not company names.
    h = re.sub(
        r"(?i)\b("
        r"the|a|an|il|lo|la|i|gli|le|"
        r"it|ict|person|contact|information|responsible|owner|"
        r"persona|contatto|referente|responsabile|informazioni|"
        r"technical|tecnico|principale|main|"
        r"rubrica|interna|interno|numero|email|mail|telefono|phone"
        r")\b",
        " ",
        h,
    )

    h = re.sub(r"\s+", " ", h).strip(" -:;,.?")

    bad = {
        "dimmi", "dammi", "mostrami", "trova", "cerca",
        "who", "what", "which", "where", "there",
        "chi", "cosa", "quale", "dove", "loro",
        "email", "indirizzo email", "telefono", "numero",
    }

    if not h or h.lower() in bad:
        return None

    return h


def _normalize_entity_text(value: str) -> str:
    """
    Normalize company/entity text for comparison only.

    Case, punctuation and separators should not make entity matching fail.
    The original spelling is preserved separately for display/filtering.
    """
    value = (value or "").casefold()

    # Treat common separators as spaces.
    value = re.sub(r"[_./\\\-]+", " ", value)

    # Keep letters/numbers, including accented Unicode letters.
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)

    value = re.sub(r"\s+", " ", value).strip()
    return value


def _company_candidates_from_hit(hit: Dict[str, Any]) -> List[str]:
    """
    Derive possible company names from authoritative information already
    present in a retrieved document.

    This does NOT decide which company the user asked for. It only produces
    candidates that can later be validated against the user's query.
    """
    candidates: List[str] = []
    meta = hit.get("meta") or {}

    # Prefer explicit structured metadata when available.
    for key in ("company", "client", "customer", "organization"):
        value = str(meta.get(key) or "").strip()
        if value:
            candidates.append(value)

    title = str(hit.get("title") or "").strip()

    if title:
        # Znuny-style title:
        #   [CompanyName] aggiunta a backup
        bracket_match = re.match(r"^\s*\[([^\]]{2,120})\]", title)
        if bracket_match:
            candidates.append(bracket_match.group(1).strip())

        # MediaWiki-style title:
        #   CompanyName:Presidio
        #   CompanyName:Backup-CommVault
        #
        # This merely creates a candidate. It is NOT trusted until it is
        # matched against the actual user query.
        if ":" in title:
            prefix = title.split(":", 1)[0].strip()
            if prefix:
                candidates.append(prefix)

    # Deduplicate while keeping original spelling.
    output: List[str] = []
    seen = set()

    for candidate in candidates:
        normalized = _normalize_entity_text(candidate)

        if not normalized or normalized in seen:
            continue

        seen.add(normalized)
        output.append(candidate)

    return output


def _entity_is_mentioned_in_query(candidate: str, query: str) -> bool:
    """
    Return True only when a candidate derived from retrieved data is actually
    mentioned in the user's query.

    Matching is case-insensitive and separator-insensitive.
    """
    candidate_n = _normalize_entity_text(candidate)
    query_n = _normalize_entity_text(query)

    if not candidate_n or not query_n:
        return False

    candidate_tokens = candidate_n.split()
    query_tokens = query_n.split()

    if not candidate_tokens:
        return False

    # Contiguous token match avoids substring mistakes such as:
    #   "net" matching "internet".
    width = len(candidate_tokens)

    for index in range(len(query_tokens) - width + 1):
        if query_tokens[index:index + width] == candidate_tokens:
            return True

    return False


def _resolve_company_from_retrieved_hits(
    query: str,
    hits: List[Dict[str, Any]],
) -> Optional[str]:
    """
    Resolve an explicitly mentioned company using candidates derived from
    retrieved documents.

    Important:
    - no manually maintained company dictionary;
    - no open-ended grammatical guessing;
    - a candidate must come from retrieved source data;
    - that candidate must also appear in the user's query.
    """
    matches: Dict[str, Dict[str, Any]] = {}

    for rank, hit in enumerate(hits, start=1):
        for candidate in _company_candidates_from_hit(hit):
            if not _entity_is_mentioned_in_query(candidate, query):
                continue

            normalized = _normalize_entity_text(candidate)

            entry = matches.setdefault(
                normalized,
                {
                    "value": candidate,
                    "count": 0,
                    "best_rank": rank,
                },
            )

            entry["count"] += 1
            entry["best_rank"] = min(entry["best_rank"], rank)

    if not matches:
        return None

    # Prefer repeated evidence; use retrieval rank only as a tiebreaker.
    best = sorted(
        matches.values(),
        key=lambda item: (
            -item["count"],
            item["best_rank"],
        ),
    )[0]

    logger.warning(
        "[company-resolver] query=%r resolved=%r support_count=%d best_rank=%d",
        query[:160],
        best["value"],
        best["count"],
        best["best_rank"],
    )

    return str(best["value"]).strip()


def _query_terms_for_ranking(query: str, company_hint: Optional[str] = None) -> List[str]:
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", (query or "").lower())
    company_tokens = set(norm_company_tokens(company_hint or ""))

    out: List[str] = []
    seen = set()

    for token in tokens:
        if len(token) < 3:
            continue
        if token in _QUERY_RANK_STOPWORDS:
            continue
        if token in company_tokens:
            continue
        if token in seen:
            continue

        seen.add(token)
        out.append(token)

    return out[:8]


def _query_match_strength(hit: Dict[str, Any], query_terms: List[str]) -> float:
    if not query_terms:
        return 0.0

    title = (hit.get("title") or "").lower()
    text = (hit.get("text") or "")[:3000].lower()
    haystack = f"{title}\n{text}"

    body_hits = 0
    title_hits = 0

    for term in query_terms:
        alternatives = _QUERY_RANK_SYNONYMS.get(term, {term})

        matched_body = False
        matched_title = False

        for alternative in alternatives:
            pattern = rf"(?<!\w){re.escape(alternative)}(?!\w)"

            if re.search(pattern, haystack):
                matched_body = True

            if re.search(pattern, title):
                matched_title = True

        # Count each original query term only once,
        # even if several synonyms appear in the document.
        if matched_body:
            body_hits += 1

        if matched_title:
            title_hits += 1

    if body_hits == 0 and title_hits == 0:
        return 0.0

    ratio = body_hits / max(1, len(query_terms))
    title_bonus = min(title_hits, 5) * 0.15

    return min(1.0, ratio + title_bonus)


def _apply_scope_filter(hits: List[Dict[str, Any]], scope: str) -> List[Dict[str, Any]]:
    """
    Enforce explicit user scope by dropping wrong-source hits.
    Do not relabel sources.
    """
    if scope == "wiki":
        return [
            hit for hit in hits
            if _retrieval_source_bucket(hit.get("source"), hit.get("meta") or {}) == "mediawiki"
        ]

    if scope == "znuny":
        return [
            hit for hit in hits
            if _retrieval_source_bucket(hit.get("source"), hit.get("meta") or {}) == "znuny"
        ]

    return hits


def _apply_rubrica_source_policy(
    hits: List[Dict[str, Any]],
    *,
    rubrica_lookup: bool,
) -> List[Dict[str, Any]]:
    """
    Product rule:
    Rubrica Interna is authoritative in MediaWiki.
    Znuny tickets often contain emails/signatures that create wrong answers.
    """
    if not rubrica_lookup:
        return hits

    before = len(hits)

    mediawiki_hits = [
        h for h in hits
        if _retrieval_source_bucket(h.get("source"), h.get("meta") or {}) == "mediawiki"
    ]

    logger.warning(
        "[chat-flow] rubrica_source_filter before=%d after=%d",
        before,
        len(mediawiki_hits),
    )

    return mediawiki_hits


def _dedupe_hits_to_tickets(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Collapse chunk-level hits down to one representative hit per unique
    ticket. A single ticket can produce many chunks (full_thread,
    problem_request_part_N, resolution_workaround_part_N, ...) — counting
    or listing chunks directly would overcount/duplicate tickets.

    Preference order per ticket: full_thread > problem_request > any other.
    """
    by_ticket: Dict[str, Dict[str, Any]] = {}

    def _priority(hit: Dict[str, Any]) -> int:
        chunk_type = str((hit.get("meta") or {}).get("ticket_chunk_type") or "")
        if chunk_type == "full_thread":
            return 0
        if chunk_type.startswith("problem_request"):
            return 1
        return 2

    for hit in hits:
        meta = hit.get("meta") or {}
        ticket_id = str(
            meta.get("ticket_id")
            or meta.get("parent_id")
            or hit.get("id")
            or ""
        )
        if not ticket_id:
            continue

        existing = by_ticket.get(ticket_id)
        if existing is None or _priority(hit) < _priority(existing):
            by_ticket[ticket_id] = hit

    deduped = list(by_ticket.values())
    deduped.sort(
        key=lambda h: str((h.get("meta") or {}).get("created_date") or ""),
        reverse=True,
    )
    return deduped


def format_temporal_answer(hits: List[Dict[str, Any]], intent: Dict[str, Any]) -> str:
    """
    Deterministic, non-LLM formatting for temporal/aggregation results.

    Expects normalize_hit()-shaped dicts: {"title", "meta": {...}, ...}
    """
    if intent["kind"] == "most_recent":
        if not hits:
            return "No tickets found for this company."
        meta = hits[0].get("meta") or {}
        title = hits[0].get("title") or "(untitled)"
        ticket_number = meta.get("ticket_number") or meta.get("ticket_id") or "?"
        created = meta.get("created_date") or meta.get("created") or "unknown date"
        status = meta.get("status") or meta.get("state") or "unknown status"
        return (
            f"Most recent ticket: #{ticket_number} — {title}\n"
            f"Opened: {created}  |  Status: {status}"
        )

    total = len(hits)
    if total == 0:
        return "No tickets found for this time period."

    lines = [f"Found {total} ticket(s):"]
    show_limit = 50
    for hit in hits[:show_limit]:
        meta = hit.get("meta") or {}
        ticket_number = meta.get("ticket_number") or meta.get("ticket_id") or "?"
        title = hit.get("title") or "(untitled)"
        created = meta.get("created_date") or meta.get("created") or "unknown date"
        status = meta.get("status") or meta.get("state") or "unknown status"
        lines.append(f"- #{ticket_number} | {title} | {created} | {status}")

    if total > show_limit:
        lines.append(f"...and {total - show_limit} more.")

    return "\n".join(lines)


def _run_temporal_flow(
    query: str,
    intent: Dict[str, Any],
    *,
    company_hint: Optional[str],
) -> Dict[str, Any]:
    """
    Structured retrieval path for time-sensitive/aggregation queries.
    Bypasses semantic search, reranking, and LLM synthesis of facts entirely.

    Company matching reuses the existing filter_hits_by_company() fuzzy
    matcher (same logic used everywhere else in the app) rather than a
    Qdrant-level filter, because the customer_user payload field is not
    reliably a clean company name (confirmed: sometimes an email address,
    sometimes an internal slug).
    """
    retriever = get_retriever()

    company = (
        intent.get("company_hint")
        or _clean_company_hint(company_hint, query)
        or target_company_from_query(query)
    )
    company = _clean_company_hint(company, query) if company else None

    if intent["kind"] == "most_recent":
        # Company filtering must happen BEFORE truncating to "most recent",
        # so pull a reasonably wide window (1 year) and let the sort +
        # company filter narrow it down, rather than fetching only the
        # single globally-most-recent ticket (which may belong to a
        # different company).
        raw_hits = retriever.fetch_tickets_by_time(days=365)
        hits = [normalize_hit(h) for h in raw_hits]
        hits = _dedupe_hits_to_tickets(hits)
        if company:
            hits = filter_hits_by_company(hits, company)
        hits = hits[:1]  # already sorted desc by created_date

    elif intent["kind"] == "range":
        raw_hits = retriever.fetch_tickets_by_time(days=intent.get("days") or 7)
        hits = [normalize_hit(h) for h in raw_hits]
        hits = _dedupe_hits_to_tickets(hits)
        if company:
            hits = filter_hits_by_company(hits, company)

    else:  # list_all
        raw_hits = retriever.fetch_tickets_by_time(days=365)
        hits = [normalize_hit(h) for h in raw_hits]
        hits = _dedupe_hits_to_tickets(hits)
        if company:
            hits = filter_hits_by_company(hits, company)

    answer_text = format_temporal_answer(hits, intent)

    logger.warning(
        "[chat-flow] temporal_flow intent=%r company=%r raw_chunks=%d unique_tickets=%d",
        intent, company, len(raw_hits), len(hits),
    )

    return {
        "retr_query": query,
        "raw_hits": raw_hits,
        "hits": hits,
        # Bypass strict-score gating for structured results — there is no
        # semantic score to gate on, and the result set is deterministic.
        "top_score": 1.0 if hits else 0.0,
        "avgk": 1.0 if hits else 0.0,
        "top_score_raw": 1.0 if hits else 0.0,
        "avgk_raw": 1.0 if hits else 0.0,
        "top_score_effective": 1.0 if hits else 0.0,
        "avgk_effective": 1.0 if hits else 0.0,
        "retriever": {"mode": "temporal_structured", "intent": intent, "company": company},
        "temporal_answer": answer_text,
    }

def _effective_score_factory(
    *,
    query_terms: List[str],
    company_hint: Optional[str],
    rubrica_lookup: bool,
):
    def _effective_score(hit: Dict[str, Any]) -> float:
        base_score = gate_score(hit)
        query_match = _query_match_strength(hit, query_terms)

        company_boost = 0.0
        query_boost = 0.0
        source_boost = 0.0
        rubrica_boost = 0.0

        if base_score > 0.0:
            company_boost = 0.10 * company_match_strength(hit, company_hint) if query_match > 0 else 0.0
            query_boost = 0.15 * query_match
            source_boost = _src_weight(hit)
 
            if rubrica_lookup:
                bucket = _retrieval_source_bucket(hit.get("source"), hit.get("meta") or {})
                title_l = (hit.get("title") or "").lower()
                text_l = (hit.get("text") or "")[:3000].lower()

                if bucket == "mediawiki":
                    # Strong boost only for an actual Rubrica page or structured directory row.
                    if "rubrica" in title_l:
                        rubrica_boost = 1.0

                    elif (
                        "nominativo" in text_l
                        and (
                            "interno" in text_l
                            or "telefono" in text_l
                            or "cellulare" in text_l
                            or "email" in text_l
                            or "e-mail" in text_l
                        )
                    ):
                        rubrica_boost = 0.8

                    # A generic navigation page merely mentioning "Rubrica Interna"
                    # should receive only a small boost.
                    elif "rubrica interna" in text_l:
                        rubrica_boost = 0.05

        effective = base_score + company_boost + query_boost + source_boost + rubrica_boost

        meta = hit.get("meta") or {}
        meta["_company_boost"] = round(company_boost, 3)
        meta["_query_boost"] = round(query_boost, 3)
        meta["_rubrica_boost"] = round(rubrica_boost, 3)
        meta["_effective_score"] = round(effective, 3)
        hit["meta"] = meta

        return effective

    return _effective_score


def run_retrieval_flow(
    query: str,
    scope: str,
    *,
    original_query: Optional[str] = None,
    company_hint: Optional[str] = None,
    retr_metrics: bool = True,
    for_chat: bool = True,
) -> Dict[str, Any]:
    """
    Shared retrieval + normalization + ranking + company filtering + gate stats.

    Product-level order:
    0. Detect temporal/aggregation intent (short-circuits everything below).
    1. Detect structured Rubrica intent.
    2. For mixed Rubrica queries, retrieve from wiki to avoid Znuny noise.
    3. Normalize hits.
    4. Enforce source policy.
    5. Compute ranking boosts.
    6. Filter by company.
    7. Return stable metrics.
    """
    retr_query = query
    user_scope = scope
    rubrica_lookup = _query_is_rubrica_lookup(original_query or query)

    # Build the normalized query plan.
    #
    # At this stage the plan is observational only:
    # it is logged and available for later routing, but it does not yet
    # change retrieval behavior.
    query_plan = build_query_plan(
        retr_query,
        use_llm=QUERY_PLANNER_ENABLED,
        ollama_url=QUERY_PLANNER_URL,
        model=QUERY_PLANNER_MODEL,
        timeout_seconds=QUERY_PLANNER_TIMEOUT,
    )

    logger.warning(
        "[query-plan] mode=%r operation=%r source_scope=%r "
        "company=%r entity=%r entity_type=%r property=%r "
        "reason=%r soft_signals=%r",
        query_plan.mode,
        query_plan.operation,
        query_plan.source_scope,
        query_plan.company,
        query_plan.entity,
        query_plan.entity_type,
        query_plan.property,
        query_plan.reason,
        query_plan.soft_signals,
    )

    if query_plan.mode == "aggregate":
        try:
            retriever = get_retriever()

            aggregation_raw_hits = retriever.aggregation_search(
                query_plan.entity or "",
                scope_key=(
                    query_plan.source_scope
                    if query_plan.source_scope in {"wiki", "znuny"}
                    else "wiki"
                ),
                limit=5000,
            )

            aggregation_pages = group_hits_by_page(
                aggregation_raw_hits
            )

            logger.warning(
                "[aggregate-debug] entity=%r operation=%r "
                "raw_hits=%d pages=%d",
                query_plan.entity,
                query_plan.operation,
                len(aggregation_raw_hits),
                len(aggregation_pages),
            )

        except Exception:
            logger.exception(
                "[aggregate-debug] aggregation search failed; "
                "continuing with normal retrieval"
            )

    # Temporal/aggregation intent short-circuits the entire semantic pipeline.
    # These queries ("last 7 days", "most recent ticket", "all tickets") have
    # no meaningful embedding-similarity answer — they need structured
    # filter+sort, not vector search, reranking, or company-title merging.
    if TEMPORAL_INTENT_ENABLED and scope in {"mixed", "znuny"}:
        temporal_intent = detect_temporal_intent(
            original_query or query,
            ollama_url=OLLAMA_URL,
            llm_model=TEMPORAL_INTENT_LLM_MODEL,
            timeout=TEMPORAL_INTENT_TIMEOUT,
        )
        if temporal_intent:
            return _run_temporal_flow(query, temporal_intent, company_hint=company_hint)

    retrieval_scope = scope

    # If user selected mixed but asks Rubrica Interna, retrieve from wiki.
    # This avoids Znuny email tickets becoming top results.
    if rubrica_lookup and scope == "mixed":
        retrieval_scope = "wiki"
        logger.warning(
            "[chat-flow] rubrica_retrieval_scope_override user_scope=%r retrieval_scope=%r",
            user_scope,
            retrieval_scope,
        )

    # Always request retrieval metadata internally because it also carries the
    # structured query-parser output, including company/software separation.
    #
    # The retr_metrics argument controls only whether these diagnostics are exposed
    # in the final API response. It must not change retrieval correctness.
    raw_hits, metrics = do_retrieve(
        retr_query,
        for_chat=for_chat,
        scope=retrieval_scope,
        return_metrics=True,
    )

    raw_hits = raw_hits or []
    metrics = metrics or {}
        
    # For Rubrica lookups, run a second focused retrieval using the
    # expected MediaWiki page-title pattern.
    #
    # Example:
    #   original query:
    #     "dimmi la Rubrica Interna di Mario Rossi di CompanyName"
    #
    #   targeted query:
    #     "Rubrica Interna CompanyName"
    #
    # This helps retrieve the actual directory page instead of only a
    # navigation page that mentions it.
    if rubrica_lookup:
        targeted_raw_company = target_company_from_query(original_query or query)
        targeted_company = _clean_company_hint(
            targeted_raw_company,
            original_query or query,
        )

        if targeted_company:
            targeted_query = f"Rubrica Interna {targeted_company}"

            logger.warning(
                "[chat-flow] rubrica_targeted_query=%r company=%r",
                targeted_query,
                targeted_company,
            )

            targeted_raw_hits = do_retrieve(
                targeted_query,
                top_k=20,
                for_chat=True,
                scope="wiki",
                return_metrics=False,
            )

            # Merge and deduplicate raw Qdrant/BM25 hits before normalization.
            merged_raw_hits: List[Dict[str, Any]] = []
            seen_raw_ids = set()

            for raw_hit in list(raw_hits or []) + list(targeted_raw_hits or []):
                payload = (
                    raw_hit.get("payload")
                    if isinstance(raw_hit.get("payload"), dict)
                    else {}
                )

                raw_id = str(
                    raw_hit.get("id")
                    or payload.get("id")
                    or ""
                ).strip()

                if raw_id:
                    dedupe_key = ("id", raw_id)
                else:
                    dedupe_key = (
                        "fallback",
                        str(payload.get("source") or ""),
                        str(payload.get("title") or ""),
                        str(payload.get("text") or "")[:300],
                    )

                if dedupe_key in seen_raw_ids:
                    continue

                seen_raw_ids.add(dedupe_key)
                merged_raw_hits.append(raw_hit)

            logger.warning(
                "[chat-flow] rubrica_targeted_merge original=%d targeted=%d merged=%d",
                len(raw_hits or []),
                len(targeted_raw_hits or []),
                len(merged_raw_hits),
            )

            raw_hits = merged_raw_hits

    hits = [normalize_hit(hit) for hit in (raw_hits or [])]
    logger.warning(
        "[sibling-debug] normalized_hits=%d first_hits=%s",
        len(hits),
        [
            {
                "title": hit.get("title"),
                "source": hit.get("source"),
                "parent_id": (hit.get("meta") or {}).get("parent_id"),
                "page_id": (hit.get("meta") or {}).get("page_id"),
                "id": (hit.get("meta") or {}).get("id"),
                "meta_source": (hit.get("meta") or {}).get("meta_source"),
            }
            for hit in hits[:5]
        ],
    )

    #
    # Example:
    #   chunk-0001 = introductory prose
    #   chunk-0002 = grid table containing the actual answer
    #
    # Vector retrieval may return only chunk-0001. The sibling scroll adds
    # chunk-0002 before ranking and context selection.
    if retrieval_scope in {"wiki", "mixed"} and hits:
        parent_scores: Dict[str, float] = {}

        # Limit expansion to the strongest MediaWiki pages.
        for hit in hits[:5]:
            meta = hit.get("meta") or {}

            if _retrieval_source_bucket(hit.get("source"), meta) != "mediawiki":
                continue

            parent_id = str(meta.get("parent_id") or "").strip()

            # Some MediaWiki points expose page_id but not parent_id.
            # The indexed sibling chunks use parent_id in the form "mw:<page_id>".
            if not parent_id:
                page_id = str(meta.get("page_id") or "").strip()
                if page_id:
                    parent_id = f"mw:{page_id}"

            # Final fallback: derive the MediaWiki parent from the chunk ID.
            if not parent_id:
                chunk_id = str(meta.get("id") or "").strip()
                match = re.match(r"^(mw:\d+):", chunk_id)
                if match:
                    parent_id = match.group(1)

            if not parent_id:
                continue

            dense_score = raw_gate_score(hit)

            previous = parent_scores.get(parent_id)
            if previous is None or dense_score > previous:
                parent_scores[parent_id] = dense_score

        if parent_scores:
            try:
                retriever = get_retriever()

                sibling_raw_hits = retriever.fetch_sibling_chunks(
                    parent_scores,
                    scope=retrieval_scope,
                    limit=50,
                )

                sibling_hits = [
                    normalize_hit(raw_hit)
                    for raw_hit in sibling_raw_hits
                ]

                # Deduplicate original and sibling chunks.
                combined_hits: List[Dict[str, Any]] = []
                seen_chunk_ids = set()

                for hit in hits + sibling_hits:
                    meta = hit.get("meta") or {}

                    chunk_id = str(
                        meta.get("id")
                        or meta.get("chunk_id")
                        or ""
                    ).strip()

                    if chunk_id:
                        dedupe_key = ("id", chunk_id)
                    else:
                        dedupe_key = (
                            "fallback",
                            str(meta.get("parent_id") or ""),
                            hit.get("title") or "",
                            (hit.get("text") or "")[:300],
                        )

                    if dedupe_key in seen_chunk_ids:
                        continue

                    seen_chunk_ids.add(dedupe_key)
                    combined_hits.append(hit)

                logger.warning(
                    "[chat-flow] sibling_expansion parents=%d "
                    "original_hits=%d sibling_hits=%d combined_hits=%d",
                    len(parent_scores),
                    len(hits),
                    len(sibling_hits),
                    len(combined_hits),
                )

                hits = combined_hits

            except Exception:
                logger.exception(
                    "[chat-flow] sibling expansion failed; "
                    "continuing with original retrieval hits"
                )

    # Enforce explicit/current retrieval scope after normalization.
    hits = _apply_scope_filter(hits, retrieval_scope)

    # For Rubrica lookups, remove non-MediaWiki noise.
    hits = _apply_rubrica_source_policy(
        hits,
        rubrica_lookup=rubrica_lookup,
    )

    raw_user_query = (original_query or query or "").strip()
    ranking_query = (query or raw_user_query).strip()
    
    parser_info = (
        metrics.get("query_parser")
        if isinstance(metrics, dict)
        else {}
    ) or {}

    parser_company_hint = str(
        parser_info.get("company_candidate")
        or ""
    ).strip()

    try:
        parser_company_confidence = float(
            parser_info.get("company_confidence")
            or 0.0
        )
    except (TypeError, ValueError):
        parser_company_confidence = 0.0

    logger.warning(
        "[chat-flow] parser_company_candidate=%r confidence=%.3f "
        "software_candidate=%r",
        parser_company_hint,
        parser_company_confidence,
        parser_info.get("software_candidate"),
    )

    # Resolve a company explicitly mentioned in the current user query by
    # validating it against companies/entities observed in the initial
    # retrieved documents.
    #
    # This is preferred over grammatical/regex guessing because the candidate
    # must both:
    #   1. come from retrieved source data, and
    #   2. actually appear in the user's current query.
    retrieved_company_hint = _resolve_company_from_retrieved_hits(
        raw_user_query,
        hits,
    )

    # If normal semantic retrieval did not surface the company, use the
    # LLM planner's company candidate only as a seed for corpus validation.
    #
    # The LLM candidate is never trusted directly:
    #   1. Qdrant must contain MediaWiki pages whose titles match it.
    #   2. The resolved company from those retrieved hits must also appear
    #      in the current user's query.
    if not retrieved_company_hint:
        llm_company_candidate = str(
            (query_plan.soft_signals or {}).get(
                "llm_company_candidate"
            )
            or ""
        ).strip()

        if llm_company_candidate and retrieval_scope in {"wiki", "mixed"}:
            try:
                retriever = get_retriever()

                validation_raw_hits = (
                    retriever.fetch_company_title_chunks(
                        ranking_query,
                        llm_company_candidate,
                        scope=retrieval_scope,
                        limit=10,
                    )
                )

                validation_hits = [
                    normalize_hit(raw_hit)
                    for raw_hit in validation_raw_hits
                ]

                candidate_in_query = _entity_is_mentioned_in_query(
                    llm_company_candidate,
                    raw_user_query,
                )

                candidate_in_retrieved_title = any(
                    _normalize_entity_text(llm_company_candidate)
                    in _normalize_entity_text(hit.get("title") or "")
                    for hit in validation_hits
                )

                validated_company_hint = None

                if (
                    candidate_in_query
                    and candidate_in_retrieved_title
                    and validation_hits
                ):
                    validated_company_hint = llm_company_candidate
                    retrieved_company_hint = llm_company_candidate

                logger.warning(
                    "[chat-flow] llm_company_validation "
                    "candidate=%r validation_hits=%d validated=%r",
                    llm_company_candidate,
                    len(validation_hits),
                    validated_company_hint,
                )

            except Exception:
                logger.exception(
                    "[chat-flow] LLM company validation failed; "
                    "continuing without company filter"
                )

    logger.warning(
        "[chat-flow] retrieved_company_hint=%r",
        retrieved_company_hint,
    )

    # The caller may provide the active company from conversation state.
    # This is authoritative for follow-up questions.
    supplied_company_hint = _clean_company_hint(
        company_hint,
        company_hint or "",
    )

    # Company-resolution priority:
    #
    # 1. Company explicitly resolved from retrieved source data + current query.
    # 2. Conversation state for follow-up questions where the company is omitted.
    # 3. Otherwise, do not apply a company filter.
    #
    # Query-parser and regex guesses are intentionally not authoritative here.
    # The retrieved-data resolver is the preferred path because it does not
    # require a manually maintained company catalogue and does not infer
    # companies from grammatical position alone.
    if retrieved_company_hint:
        company_detection_query = "<retrieved-entity>"
        raw_company_hint = retrieved_company_hint
        resolved_company_hint = retrieved_company_hint

    elif supplied_company_hint:
        company_detection_query = "<conversation-state>"
        raw_company_hint = company_hint

        resolved_company_hint = _clean_company_hint(
            supplied_company_hint,
            raw_user_query,
        )

    else:
        # Do not turn grammar-based/parser guesses into an authoritative
        # company filter.
        #
        # The parser output is still available in metrics/logging and can later
        # be used as a weak ranking/query-understanding signal, but it must not
        # cause company-title retrieval or hard company filtering.
        company_detection_query = "<none>"
        raw_company_hint = None
        resolved_company_hint = None


    logger.warning(
        "[chat-flow] company_detection "
        "original_query=%r retr_query=%r used=%r "
        "supplied_company_hint=%r raw_company_hint=%r "
        "resolved_company_hint=%r",
        (original_query or "")[:120],
        (query or "")[:120],
        company_detection_query[:120],
        company_hint,
        raw_company_hint,
        resolved_company_hint,
    )

    # Supplement global semantic retrieval with a dense search restricted to
    # MediaWiki titles matching the active company.
    #
    # This prevents similarly structured pages from unrelated companies from
    # occupying all global retrieval positions.
    if (
        resolved_company_hint
        and retrieval_scope in {"wiki", "mixed"}
    ):
        try:
            retriever = get_retriever()

            company_raw_hits = retriever.fetch_company_title_chunks(
                ranking_query,
                resolved_company_hint,
                scope=retrieval_scope,
                limit=30,
            )

            company_hits = [
                normalize_hit(raw_hit)
                for raw_hit in company_raw_hits
            ]

            original_count = len(hits)

            combined_hits: List[Dict[str, Any]] = []
            seen_company_merge_keys = set()

            for hit in list(hits or []) + company_hits:
                meta = hit.get("meta") or {}

                chunk_id = str(
                    meta.get("id")
                    or meta.get("chunk_id")
                    or ""
                ).strip()

                if chunk_id:
                    dedupe_key = ("id", chunk_id)
                else:
                    page_id = str(
                        meta.get("page_id")
                        or ""
                    ).strip()

                    parent_id = str(
                        meta.get("parent_id")
                        or ""
                    ).strip()

                    dedupe_key = (
                        "fallback",
                        str(hit.get("source") or "").strip().lower(),
                        page_id,
                        parent_id,
                        str(hit.get("title") or "").strip().lower(),
                        str(hit.get("text") or "")[:300],
                    )

                if dedupe_key in seen_company_merge_keys:
                    continue

                seen_company_merge_keys.add(dedupe_key)
                combined_hits.append(hit)

            hits = combined_hits

            logger.warning(
                "[chat-flow] company_title_dense_merge "
                "company=%r original=%d company_hits=%d merged=%d",
                resolved_company_hint,
                original_count,
                len(company_hits),
                len(hits),
            )

        except Exception:
            logger.exception(
                "[chat-flow] company-title dense retrieval failed; "
                "continuing with global retrieval candidates"
            )

    query_terms = _query_terms_for_ranking(
        ranking_query,
        resolved_company_hint,
    )

    effective_score = _effective_score_factory(
        query_terms=query_terms,
        company_hint=resolved_company_hint,
        rubrica_lookup=rubrica_lookup,
    )

    scored_hits = [(effective_score(hit), hit) for hit in hits]
    scored_hits.sort(key=lambda item: item[0], reverse=True)
    hits = [hit for _, hit in scored_hits]

    hits_before_company_filter = len(hits)
    hits_before_company_filter_list = list(hits)

    hits = filter_hits_by_company(
        hits,
        resolved_company_hint,
    )

    # Product safety:
    # For Rubrica queries, do not destroy all good wiki hits only because
    # company extraction was imperfect.
    if (
        rubrica_lookup
        and resolved_company_hint
        and not hits
        and hits_before_company_filter_list
    ):
        logger.warning(
            "[chat-flow] rubrica_company_filter_empty_fallback company_hint=%r before=%d",
            resolved_company_hint,
            len(hits_before_company_filter_list),
        )
        hits = hits_before_company_filter_list

    logger.warning(
        "[chat-flow] company_filter target=%r before=%d after=%d",
        resolved_company_hint,
        hits_before_company_filter,
        len(hits),
    )

    k = min(STRICT_AVG_K, len(hits))

    raw_scores = sorted((raw_gate_score(hit) for hit in hits), reverse=True)
    top_score_raw = raw_scores[0] if raw_scores else 0.0
    avgk_raw = (sum(raw_scores[:k]) / k) if raw_scores and k else 0.0

    effective_scores = sorted(
        (float((hit.get("meta") or {}).get("_effective_score") or 0.0) for hit in hits),
        reverse=True,
    )
    top_score_effective = effective_scores[0] if effective_scores else 0.0
    avgk_effective = (sum(effective_scores[:k]) / k) if effective_scores and k else 0.0

    logger.warning(
        "[chat-flow] company_hint=%r hits=%d ranking_mode=base_plus_boost top_raw=%.3f avgk_raw=%.3f top_eff=%.3f avgk_eff=%.3f",
        resolved_company_hint,
        len(hits),
        top_score_raw,
        avgk_raw,
        top_score_effective,
        avgk_effective,
    )

    logger.warning(
        "[chat-flow] top_hits=%s",
        [
            {
                "title": hit.get("title"),
                "source": hit.get("source"),
                "raw": round(raw_gate_score(hit), 3),
                "eff": round(float((hit.get("meta") or {}).get("_effective_score") or 0.0), 3),
                "company_boost": round(float((hit.get("meta") or {}).get("_company_boost") or 0.0), 3),
                "query_boost": round(float((hit.get("meta") or {}).get("_query_boost") or 0.0), 3),
                "rubrica_boost": round(float((hit.get("meta") or {}).get("_rubrica_boost") or 0.0), 3),
                "snippet": (hit.get("text") or "")[:180].replace("\n", " "),
            }
            for hit in hits[:5]
        ],
    )
    # For mixed requests, effective score is allowed because mixed combines
    # semantic + source + product-intent ranking. For strict wiki/znuny, keep raw.
    top_score = top_score_effective if user_scope == "mixed" else top_score_raw
    avgk = avgk_effective if user_scope == "mixed" else avgk_raw

    return {
        "retr_query": retr_query,
        "raw_hits": raw_hits or [],
        "hits": hits,
        "top_score": top_score,
        "avgk": avgk,
        "top_score_raw": top_score_raw,
        "avgk_raw": avgk_raw,
        "top_score_effective": top_score_effective,
        "avgk_effective": avgk_effective,
        "retriever": json_safe(metrics) if metrics else {},
    }