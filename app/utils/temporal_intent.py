# app/utils/temporal_intent.py
"""
This is the intent detector — it looks at a user's query and decides if it's asking about time.
It works in two stages: a fast regex check first (free, catches the obvious phrasings), and only
if that finds nothing, an LLM classifier call as a fallback (catches paraphrased or relative-date
queries like "tickets from last week" or "quello di ieri"). It fails safe — if the LLM call 
errors out for any reason, it just returns "not temporal" and the query proceeds through your 
normal pipeline untouched.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger("rag.usage")


# ---------------------------------------------------------------------------
# Fast regex pre-check (zero latency, catches the common explicit phrasings)
# ---------------------------------------------------------------------------

_LAST_N_DAYS_RE = re.compile(
    r"(?i)(?:last|ultim[ei])\s+(\d+)\s*(?:days?|giorni)"
)

_MOST_RECENT_RE = re.compile(
    r"(?i)\b(?:last|latest|most recent|ultimo|ultima|pi[uù] recente)\b.*\b(?:ticket|richiesta)\b"
    r"|\b(?:ticket|richiesta)\b.*\b(?:last|latest|most recent|ultimo|ultima)\b"
)

_LIST_ALL_RE = re.compile(
    r"(?i)\b(?:all|every|tutti|tutte)\b.*\b(?:tickets?|richieste)\b"
    r"|\bhow many\b|\bquanti\b"
)

_PLAUSIBLE_TEMPORAL_HINTS = re.compile(
    r"(?i)\b(ticket|richiest[ae]|last|ultim[oi]|recent|recente|giorni|days|week|settiman|month|mes[ei]|how many|quant[ei])\b"
)


def _detect_temporal_intent_regex(query: str) -> Optional[Dict[str, Any]]:
    q = query or ""

    m = _LAST_N_DAYS_RE.search(q)
    if m:
        return {"kind": "range", "days": int(m.group(1)), "company_hint": None}

    if _MOST_RECENT_RE.search(q):
        return {"kind": "most_recent", "days": None, "company_hint": None}

    if _LIST_ALL_RE.search(q):
        return {"kind": "list_all", "days": None, "company_hint": None}

    return None


def _plausibly_temporal(query: str) -> bool:
    """Cheap keyword gate so the LLM fallback isn't called on obviously unrelated queries."""
    return bool(_PLAUSIBLE_TEMPORAL_HINTS.search(query or ""))


# ---------------------------------------------------------------------------
# LLM fallback classifier (only called when regex misses and the query
# plausibly mentions tickets/time)
# ---------------------------------------------------------------------------

_TEMPORAL_INTENT_SYSTEM_PROMPT = """You classify IT support chatbot queries for temporal/aggregation intent.

Given a user question (Italian or English), determine if it is asking about:
- a time range of tickets (e.g. "last 7 days", "past two weeks", "questo mese")
- the single most recent ticket ("last ticket", "ultimo ticket")
- a full list/count of tickets ("all tickets", "how many tickets", "quanti ticket")
- none of the above (a normal factual/semantic question)

Also extract the company name if mentioned.

Respond with ONLY a JSON object, no markdown, no explanation:
{
  "intent": "range" | "most_recent" | "list_all" | "none",
  "days": <integer or null>,
  "company": "<string or null>"
}

Examples:
Q: "give me all tickets from Company X in the last 7 days"
A: {"intent": "range", "days": 7, "company": "Company X"}

Q: "what was the last ticket for Company Y"
A: {"intent": "most_recent", "days": null, "company": "Company Y"}

Q: "chi e il responsabile IT di Company Z"
A: {"intent": "none", "days": null, "company": null}

Q: "quanti ticket abbiamo aperto questo mese per Company W"
A: {"intent": "range", "days": 30, "company": "Company W"}
"""


def _classify_temporal_intent_llm(
    query: str,
    ollama_url: str,
    model: str,
    timeout: float,
) -> Optional[Dict[str, Any]]:
    """
    LLM fallback classifier. Fails open (returns None) on any error — this
    must never block or crash the normal retrieval pipeline.
    """
    try:
        resp = requests.post(
            f"{ollama_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": _TEMPORAL_INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        text = (resp.json().get("message") or {}).get("content", "").strip()
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()

        parsed = json.loads(text)
        intent = parsed.get("intent")

        if intent not in {"range", "most_recent", "list_all"}:
            return None

        return {
            "kind": intent,
            "days": parsed.get("days"),
            "company_hint": parsed.get("company"),
        }
    except Exception:
        logger.exception(
            "[temporal-intent] LLM classification failed; "
            "falling back to normal semantic search"
        )
        return None


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def detect_temporal_intent(
    query: str,
    *,
    ollama_url: Optional[str] = None,
    llm_model: Optional[str] = None,
    timeout: float = 8.0,
    use_llm_fallback: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Two-stage temporal/aggregation intent detection:
      1. Fast regex pass (zero cost) for explicit phrasings.
      2. LLM fallback (only if regex misses AND the query plausibly
         mentions tickets/time) for paraphrased/relative-date queries.

    Returns None if the query is not temporal, or a dict:
      {"kind": "range"|"most_recent"|"list_all", "days": int|None, "company_hint": str|None}
    """
    regex_result = _detect_temporal_intent_regex(query)
    if regex_result:
        logger.debug("[temporal-intent] regex_match=%r query=%r", regex_result, query[:120])
        return regex_result

    if not use_llm_fallback or not ollama_url:
        return None

    if not _plausibly_temporal(query):
        return None

    llm_result = _classify_temporal_intent_llm(query, ollama_url, llm_model or "mistral-nemo:12b", timeout)
    if llm_result:
        logger.debug("[temporal-intent] llm_match=%r query=%r", llm_result, query[:120])
    return llm_result