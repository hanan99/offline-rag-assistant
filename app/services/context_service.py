# app/services/context_service.py
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from core.settings import (
    ZNUNY_TICKET_URL,
    MEDIAWIKI_VIEW_URL,
    MEDIAWIKI39_VIEW_URL,
    MEDIAWIKI2_VIEW_URL,
    REDACT_UI_SNIPPETS,
)
from services.retrieval_flow_service import gate_score
from utils.links import znuny_url, mediawiki_url
from utils.text import clean_context_text

logger = logging.getLogger("rag.usage")

TRACKING_URLS = re.compile(r"https?://smex-ctp\.trendmicro\.com[^\s]+", re.I)
INLINE_IMAGE = re.compile(r"\[image:[^\]]+\]", re.I)
CTX_SNIPPET_CHARS = 1200


def _query_prefers_znuny(query: str) -> bool:
    q = (query or "").lower()
    if re.search(r"\b(ticket|znuny|otrs|queue|state|article|incident)\b", q):
        return True
    if re.search(r"\b\d{5,}\b", q):  # probable ticket number / long ID
        return True
    return False


def _query_prefers_wiki(query: str) -> bool:
    q = (query or "").lower()
    return any(k in q for k in [
        "rubrica interna", "interno", "internal extension", "internal number",
        "how to", "procedure", "procedura", "manual", "runbook",
        "documentation", "documentazione", "wiki",
        "responsabile", "referente", "contact person",
        "email", "phone", "ip", "config", "configuration",
    ])

def _query_is_rubrica_lookup(query: str) -> bool:
    q = (query or "").lower()
    return any(k in q for k in [
        "rubrica interna",
        "rubrica",
        "interno",
        "internal extension",
        "internal number",
    ])

def _ui_snippet(text: str) -> str:
    raw_snip = text[:300] + ("…" if len(text) > 300 else "")

    if not REDACT_UI_SNIPPETS:
        return raw_snip

    return re.sub(
        r"(?:\b\d{1,3}(?:\.\d{1,3}){3}\b)|([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})",
        "<REDACTED>",
        raw_snip,
    )

def _sanitize_text(source: str, text: str, *, keep_signature: bool = False) -> str:
    t = text or ""
    src = (source or "").lower()

    t = TRACKING_URLS.sub("", t)
    t = INLINE_IMAGE.sub("", t)
    bucket = ctx_source_bucket(source, {})
    if bucket == "znuny" and not keep_signature:
        for pat in [
            r"\n_{5,}\n",
            r"\nbest regards",
            r"\nkind regards",
            r"\ncordiali saluti",
            r"\ndistinti saluti",
        ]:
            m = re.search(pat, t, flags=re.I)
            if m:
                t = t[:m.start()]
                break

    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def ctx_source_bucket(src: str, meta: Optional[Dict[str, Any]] = None) -> str:
    meta = meta or {}
    s = " ".join(
        [
            str(src or "").lower(),
            str(meta.get("source") or "").lower(),
            str(meta.get("wiki") or "").lower(),
        ]
    )

    if any(x in s for x in ("mediawiki", "wiki39", "wiki2", "docscomm")):
        return "mediawiki"
    if any(x in s for x in ("znuny", "otrs")):
        return "znuny"
    return "other"


def ctx_doc_key(h: Dict[str, Any]) -> str:
    meta = h.get("meta") or {}
    bucket = ctx_source_bucket(h.get("source"), meta)

    if bucket == "mediawiki":
        raw_wiki = str(
            meta.get("wiki")
            or meta.get("source")
            or h.get("source")
            or "mediawiki"
        ).strip().lower()

        # Normalize aliases referring to the same MediaWiki instance.
        wiki_aliases = {
            "wiki39": "wiki39",
            "mediawiki39": "wiki39",
            "mediawiki_39": "wiki39",

            "wiki2": "wiki2",
            "mediawiki2": "wiki2",
            "mediawiki_2": "wiki2",
        }

        wiki_identity = wiki_aliases.get(raw_wiki, raw_wiki)

        # Always prefer the numeric page_id when available.
        raw_page_id = meta.get("page_id")

        if raw_page_id in (None, ""):
            raw_page_id = (
                meta.get("parent_id")
                or meta.get("doc_id")
                or meta.get("id")
                or h.get("title")
                or ""
            )

        page_id = str(raw_page_id).strip().lower()

        # Normalize:
        #   mw:312
        #   mw:312:303566#chunk-0002
        #   312
        # all to:
        #   312
        mw_match = re.match(r"^mw:(\d+)", page_id)
        if mw_match:
            page_id = mw_match.group(1)

        return f"mediawiki::{wiki_identity}::{page_id}"

    if bucket == "znuny":
        raw_ticket_id = (
            meta.get("ticket_id")
            or meta.get("ticket_number")
            or meta.get("parent_id")
            or meta.get("doc_id")
            or meta.get("id")
            or h.get("title")
            or ""
        )

        ticket_id = str(raw_ticket_id).strip().lower()

        znuny_match = re.match(
            r"^(?:zn|ticket|znuny|otrs):(\d+)",
            ticket_id,
        )
        if znuny_match:
            ticket_id = znuny_match.group(1)

        return f"znuny::{ticket_id}"

    raw_doc_id = (
        meta.get("parent_id")
        or meta.get("doc_id")
        or meta.get("id")
        or h.get("title")
        or ""
    )

    return f"other::{str(raw_doc_id).strip().lower()}"

def prepare_context_text(h: Dict[str, Any]) -> str:
    raw = _sanitize_text(h.get("source", ""), h.get("text", ""))
    txt = clean_context_text(raw).strip()
    txt = re.sub(r"\n{3,}", "\n\n", txt)

    if len(txt) > CTX_SNIPPET_CHARS:
        cut = txt[:CTX_SNIPPET_CHARS]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        txt = cut.rstrip() + "…"

    return txt


def _is_header_heavy_context(txt: str) -> bool:
    t = (txt or "").strip()
    if not t:
        return True

    lines = [ln.strip() for ln in t.splitlines() if ln.strip()][:8]
    header_lines = 0
    for ln in lines:
        if re.match(r"(?i)^(from|to|cc|bcc|subject|date|sent|mail|email)\s*:", ln):
            header_lines += 1

    head = t[:500].lower()
    header_hits = sum(
        1 for k in ("from:", "to:", "cc:", "bcc:", "subject:", "date:", "sent:")
        if k in head
    )

    return header_lines >= 2 or (header_hits >= 3 and len(t) < 700)

def build_context_and_citations(
    selected_ctx: List[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    numbered: List[str] = []
    citations: List[Dict[str, Any]] = []

    citation_number_by_doc: Dict[str, int] = {}
    citation_index_by_doc: Dict[str, int] = {}

    for h in selected_ctx:
        meta = dict(h.get("meta") or {})
        doc_key = ctx_doc_key(h)

        # Reuse the citation number already assigned during context selection.
        # Fall back to assigning one here for callers that invoke this function
        # directly without select_context_and_citations().
        ctx_n = meta.get("_ctx_n")

        if not isinstance(ctx_n, int) or ctx_n <= 0:
            if doc_key not in citation_number_by_doc:
                citation_number_by_doc[doc_key] = (
                    len(citation_number_by_doc) + 1
                )

            ctx_n = citation_number_by_doc[doc_key]
            meta["_ctx_n"] = ctx_n
            h["meta"] = meta
        else:
            citation_number_by_doc.setdefault(doc_key, ctx_n)

        wiki_name = str(meta.get("wiki") or "").strip().lower()
        snippet = prepare_context_text(h)

        # Keep every useful chunk in the LLM context, but chunks from the
        # same page/document use the same citation number.
        numbered.append(
            f"[{ctx_n}] "
            f"{h.get('source', 'doc')} — "
            f"{h.get('title', '(untitled)')}\n"
            f"{snippet}"
        )

        raw_link = str(
            meta.get("url")
            or meta.get("link")
            or ""
        ).strip()

        bucket = ctx_source_bucket(h.get("source"), meta)
        url = None

        if raw_link.startswith(("http://", "https://")):
            url = raw_link
        elif bucket == "znuny":
            url = znuny_url(
                ZNUNY_TICKET_URL,
                parent_id=meta.get("parent_id"),
                ticket_number=(
                    meta.get("ticket_number")
                    or meta.get("ticket_id")
                ),
            )
        elif wiki_name == "wiki39":
            url = mediawiki_url(
                MEDIAWIKI39_VIEW_URL or MEDIAWIKI_VIEW_URL,
                h.get("title"),
            )
        elif wiki_name == "wiki2":
            url = mediawiki_url(
                MEDIAWIKI2_VIEW_URL or MEDIAWIKI_VIEW_URL,
                h.get("title"),
            )
        elif bucket == "mediawiki":
            url = mediawiki_url(
                MEDIAWIKI_VIEW_URL,
                h.get("title"),
            )

        dense = (
            float(meta.get("_dense"))
            if isinstance(meta.get("_dense"), (int, float))
            else 0.0
        )
        lex = float(meta.get("_lex") or 0.0)
        effective = float(
            meta.get("_effective_score")
            or gate_score(h)
            or 0.0
        )

        citation = {
            "n": ctx_n,
            "score": round(effective, 3),
            "dense_score": round(dense, 3),
            "lex_score": round(lex, 3),
            "title": h.get("title"),
            "source": h.get("source"),
            "url": url or meta.get("link") or meta.get("url") or "",
            "link": url,
            "snippet": _ui_snippet(snippet),
            "full_text": snippet, 
            **{
                k: meta.get(k)
                for k in (
                    "parent_id",
                    "page_id",
                    "rev_id",
                    "ticket_number",
                    "ticket_id",
                    "created",
                    "id",
                )
                if k in meta
            },
        }

        if doc_key not in citation_index_by_doc:
            # First chunk from this page: create one UI source.
            citation_index_by_doc[doc_key] = len(citations)
            citations.append(citation)
        else:
            # Another chunk from the same page: keep only one UI source.
            # Update it only when this chunk has a better effective score.
            existing_index = citation_index_by_doc[doc_key]
            existing = citations[existing_index]

            if citation["score"] > existing["score"]:
                citations[existing_index] = citation

    citations.sort(key=lambda item: int(item.get("n") or 0))

    context = (
        "\n\n---\n\n".join(numbered)
        if numbered
        else "NO_CONTEXT"
    )

    return context, citations

def select_context_and_citations(
    hits: List[Dict[str, Any]],
    query: str,
) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
    logger.warning("[ctx-select-debug] received hits=%d titles=%s", len(hits), [h.get("title") for h in hits[:20]])
    scan_limit = min(40, len(hits))
    max_items = 8
    max_chars = 5000

    def _query_answer_type(q: str) -> str:
        ql = (q or "").lower()

        if any(k in ql for k in [
            "version",
            "versione",
            "release",
            "build",
        ]):
            return "version"

        if any(k in ql for k in [
            "rubrica",
            "email",
            "e-mail",
            "mail",
            "telefono",
            "telephone",
            "phone",
            "cellulare",
            "mobile",
            "responsabile",
            "referente",
            "contact",
            "contacts",
            "contatto",
            "contatti",
            "technician",
            "technicians",
            "tecnico",
            "tecnici",
            "it person",
        ]):
            return "contact"

        return "general"

    def _has_version_value(text: str) -> bool:
        return bool(
            re.search(
                r"(?i)\b(?:versione?|version|release|build|b\s*&\s*r)"
                r"\s*[:=\-]?\s*v?\d+(?:\.\d+){0,3}\b",
                text or "",
            )
        )

    def _looks_like_contact_chunk(text: str) -> bool:
        tl = (text or "").lower()

        return any(k in tl for k in [
            "nominativo",
            "nome e cognome",
            "e-mail",
            "email",
            "telefono",
            "telephone",
            "phone",
            "cellulare",
            "mobile",
            "rubrica interna",
            "responsabile",
            "referente",
            "tecnico",
            "technician",
        ])

    def _looks_like_inventory_chunk(text: str) -> bool:
        tl = (text or "").lower()

        inventory_signals = [
            "sw name",
            "hw=",
            "hardware",
            "serial number",
            "seriale",
            "firmware",
            "mac address",
            "ip address",
            "management access",
            "tipo=switch",
            "tipo = switch",
            "access point",
            "elenco apparati",
        ]

        return any(k in tl for k in inventory_signals)

    answer_type = _query_answer_type(query)


    candidates: List[Dict[str, Any]] = []
    for h in hits:
        txt = prepare_context_text(h)
        if not txt:
            continue

        hh = dict(h)
        hh["text"] = txt

        meta = dict(hh.get("meta") or {})
        selection_score = float(meta.get("_effective_score") or gate_score(hh) or 0.0)

        tl = txt.lower()

        # Penalize chunks that contain only a page title.
        if tl.startswith("title:") and len(txt.strip()) < 160:
            selection_score -= 1.0

        # Apply answer-type-aware scoring.
        if answer_type == "version":
            if _has_version_value(txt):
                selection_score += 1.5
            else:
                selection_score -= 0.5

        elif answer_type == "contact":
            has_contact_evidence = _looks_like_contact_chunk(txt)
            looks_like_inventory = _looks_like_inventory_chunk(txt)

            if has_contact_evidence:
                selection_score += 1.2

            if looks_like_inventory and not has_contact_evidence:
                selection_score -= 1.5

        # A table is only a weak structural signal.
        # It must not dominate semantic and reranker scores.
        if "table:" in tl or "tabella:" in tl:
            selection_score += 0.15

        # Give an additional boost to genuine contact tables only
        # when the query asks for people or contact information.
        if answer_type == "contact" and _looks_like_contact_chunk(txt):
            if "table:" in tl or "tabella:" in tl:
                selection_score += 0.35

        if answer_type == "contact" and "rubrica interna" in tl:
            selection_score += 0.5


        bucket = ctx_source_bucket(hh.get("source"), hh.get("meta") or {})

        if bucket == "znuny" and _is_header_heavy_context(txt):
            selection_score -= 0.25

        if _query_is_rubrica_lookup(query):
            title_l = (hh.get("title") or "").lower()
            text_l = (txt or "").lower()

            if bucket == "mediawiki":
                if "rubrica interna" in title_l or "rubrica interna" in text_l[:1500]:
                    selection_score += 1.0
                elif "rubrica" in title_l or "rubrica" in text_l[:1500]:
                    selection_score += 0.5

            elif bucket == "znuny":
                selection_score -= 1.0

        meta["_selection_score"] = round(selection_score, 3)
        hh["meta"] = meta
        candidates.append(hh)

        if len(candidates) >= scan_limit:
            break

    if not candidates:
        return [], "NO_CONTEXT", []

    candidates.sort(
        key=lambda h: float((h.get("meta") or {}).get("_selection_score") or 0.0),
        reverse=True,
    )

    if _query_prefers_znuny(query):
        source_limits = {"mediawiki": 1, "znuny": 4, "other": 1}
    elif _query_prefers_wiki(query):
        source_limits = {"mediawiki": 4, "znuny": 1, "other": 1}
    else:
        source_limits = {"mediawiki": 3, "znuny": 2, "other": 1}

    selected_ctx: List[Dict[str, Any]] = []
    seen_docs = set()
    selected_doc_counts: Dict[str, int] = {}
    total_chars = 0
    source_counts = {"mediawiki": 0, "znuny": 0, "other": 0}

    def _is_title_only_chunk(txt: str) -> bool:
        t = (txt or "").strip()
        return t.lower().startswith("title:") and len(t) < 160



    for h in candidates:
        bucket = ctx_source_bucket(h.get("source"), h.get("meta") or {})
        doc_key = ctx_doc_key(h)
        txt = h.get("text") or ""
        

        # Allow at most two useful chunks from the same document.
        # This applies to every query type, not only contact questions.
        if doc_key in seen_docs:
            if selected_doc_counts.get(doc_key, 0) >= 2:
                continue

            if _is_title_only_chunk(txt):
                continue

        if source_counts[bucket] >= source_limits[bucket]:
            continue

        if bucket == "znuny" and _is_header_heavy_context(txt):
            continue

        if selected_ctx and (total_chars + len(txt) > max_chars):
            continue

        # Do not waste context space on title-only chunks.
        if _is_title_only_chunk(txt) and selected_ctx:
            logger.warning(
                "[ctx-select] skipped_title_only_chunk doc_key=%r title=%r text=%r",
                doc_key,
                h.get("title"),
                txt[:180],
            )
            continue

        is_new_document = doc_key not in seen_docs

        selected_ctx.append(h)
        seen_docs.add(doc_key)
        selected_doc_counts[doc_key] = selected_doc_counts.get(doc_key, 0) + 1

        if is_new_document:
            source_counts[bucket] += 1

        total_chars += len(txt)

        if len(selected_ctx) >= max_items:
            break

    if not selected_ctx:
        selected_ctx = candidates[:3]

    # Assign one citation number per source document/page, not per chunk.
    doc_number_by_key: Dict[str, int] = {}

    for h in selected_ctx:
        doc_key = ctx_doc_key(h)

        if doc_key not in doc_number_by_key:
            doc_number_by_key[doc_key] = len(doc_number_by_key) + 1

        meta = dict(h.get("meta") or {})
        meta["_ctx_n"] = doc_number_by_key[doc_key]
        h["meta"] = meta

    logger.warning(
        "[ctx-select] selected=%d total_chars=%d source_counts=%s titles=%s",
        len(selected_ctx),
        total_chars,
        source_counts,
        [f"{h.get('source')}::{h.get('title')}" for h in selected_ctx],
    )

    context, citations = build_context_and_citations(selected_ctx)
    return selected_ctx, context, citations
