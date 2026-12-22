# app/services/rewrite_service.py
# ✅✅
from __future__ import annotations

import re
from typing import List, Dict

import requests

from core.settings import (
    OLLAMA_URL,
    OLLAMA_OPTIONS,
    LLM_MODEL,
    MEMORY_MODE,
    QUERY_REWRITE_MAX_TURNS,
    QUERY_REWRITE_ENABLE,
    QUERY_REWRITE_NUM_PREDICT,
)

_SESSION = requests.Session()  # Reuse HTTP connections for rewrite calls to Ollama.


_FOLLOWUP_HINT_RE = re.compile(
    r"\b(and|also|then|what about|that|this|it|they|he|she|his|her|their|him|them|its|our|"
    r"poi|allora|che dire di|quello|questa|questo|esso|lui|lei|suo|sua|loro)\b",
    re.IGNORECASE,
)  # Heuristic hints that often indicate a short follow-up question.


def looks_like_followup(q: str) -> bool:
    """
    Detect questions that depend on previous conversation context.

    Pronouns such as "sua", "his", and "her" are strong follow-up
    indicators even when the question contains more than six words.
    """
    s = (q or "").strip()

    if not s:
        return False

    word_count = len(s.split())
    hint = bool(_FOLLOWUP_HINT_RE.search(s))

    return hint and word_count <= 16

def _format_history_for_rewrite(history_msgs: List[Dict], max_msgs: int) -> str:  # Formats recent chat history into a simple User/Assistant text block for the rewrite prompt.
    tail = (history_msgs or [])[-max_msgs:]
    lines = []
    for m in tail:
        role = "User" if m.get("role") == "user" else "Assistant"
        content = (m.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _approx_tokens(text: str) -> int:  # Cheap token approximation used only for lightweight history budgeting.
    return max(1, len(text or "") // 4)


def _trim_history_token_budget(history_msgs: List[Dict], budget_tokens: int) -> List[Dict]:
    """
    Walk backwards from newest messages and keep only as much history
    as fits within the approximate token budget.
    """
    kept_rev: List[Dict] = []
    used = 0
    for m in reversed(history_msgs or []):
        c = (m.get("content") or "").strip()
        if not c:
            continue
        t = _approx_tokens(c)
        if used + t > budget_tokens:
            break
        kept_rev.append({"role": m.get("role"), "content": c})
        used += t
    return list(reversed(kept_rev))


def rewrite_query_with_history(original_q: str, history_msgs: List[Dict]) -> str:
    """
    Rewrites a short follow-up question into a standalone retrieval query.

    Returns original_q unchanged if:
      - rewrite feature is disabled
      - there is no usable history
      - the question does not look like a follow-up
      - Ollama request fails
      - model output is empty/too short
    """
    q = (original_q or "").strip()
    if not q:
        return q

    if not QUERY_REWRITE_ENABLE:  # Feature flag: skip rewrite entirely if disabled.
        return q

    if not history_msgs:  # No prior context means nothing to resolve.
        return q

    if not looks_like_followup(q):  # Only rewrite likely follow-ups; normal full questions should pass through unchanged.
        return q

    history_for_rewrite = history_msgs
    if MEMORY_MODE == "tokens":
        history_for_rewrite = _trim_history_token_budget(history_msgs, 400)  # Smaller budget than full chat memory to keep rewrite cheap.

    hist = _format_history_for_rewrite(history_for_rewrite, QUERY_REWRITE_MAX_TURNS)
    if not hist:
        return q

    print(
        f"[rewrite] enabled={QUERY_REWRITE_ENABLE} followup={looks_like_followup(q)} "
        f"hist_chars={len(hist)} orig='{q}'",
        flush=True,
    )  # Lightweight debug line for tracing rewrite decisions.

    prompt = (
        "You are a query rewriter for an internal RAG system.\n"
        "Task: rewrite the user question into a SINGLE standalone search query for internal documents.\n"
        "Use the conversation history to fill missing entities (names, company, system, ticket id, hostnames).\n"
        "Do NOT answer the question. Do NOT add facts not present in history.\n"
        "Return ONLY the rewritten query text (no quotes, no explanations).\n\n"
        f"Conversation history:\n{hist}\n\n"
        f"User question:\n{q}\n\n"
        "Rewritten standalone query:"
    )  # Rewrite prompt: strictly retrieval-oriented, not answer-oriented.

    opts = dict(OLLAMA_OPTIONS)
    opts["num_predict"] = QUERY_REWRITE_NUM_PREDICT  # Keep rewrite output short and focused.

    try:
        r = _SESSION.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": opts,
            },
            timeout=(5, 30),  # requests timeout=(connect, read)
        )
        r.raise_for_status()
        rewritten = (r.json().get("response") or "").strip()

        print(f"[rewrite] out='{rewritten}'", flush=True)

        if rewritten and len(rewritten) >= 3:
            return rewritten  # Use rewritten standalone query if the model returned something usable.
        return q

    except Exception as e:
        print(f"[rewrite] error={e}", flush=True)  # Fail closed: keep original query if rewrite fails.
        return q