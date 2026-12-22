# app/services/history_service.py
from __future__ import annotations

import os, re, json, time, uuid, logging
from typing import Dict, List, Optional, Tuple

from api.schemas import Turn
from storage.chat_store import add_message, get_messages, new_session
from utils.text import strip_persona_and_greeting

logger = logging.getLogger("rag.usage")

# RAM conversation store used by /chat/continue
CONV: Dict[str, List[Turn]] = {}



def resolve_db_session_id(*, user_id: str, requested_session_id: Optional[str]) -> str:
    """
    Reuse the exact session id provided by the client when present.
    Only create a new session when no valid id is provided.
    """
    raw_sid = (requested_session_id or "").strip()
    sid = new_session(user_id=user_id, session_id=raw_sid or None)

    logger.warning(
        "[chat-session] user_id=%r req.session_id=%r resolved_sid=%r",
        user_id,
        raw_sid,
        sid,
    )
    return sid


def _normalize_history_messages(
    items: List[dict],
    *,
    dont_know: str,
) -> List[Dict[str, str]]:
    """
    Convert stored messages into the normalized structure used by
    rewrite and LLM services.
    """
    out: List[Dict[str, str]] = []
    for item in items:
        role = item.get("role")
        content = item.get("content") or ""
        if role not in ("user", "assistant"):
            continue
        if not content.strip():
            continue

        out.append(
            {
                "role": role,
                "content": strip_persona_and_greeting(content, dont_know),
            }
        )
    return out


def load_db_history_messages(
    session_id: str,
    *,
    limit: int,
    dont_know: str,
) -> List[Dict[str, str]]:
    """
    Load and sanitize DB-backed chat history.
    """
    raw = get_messages(session_id, limit=limit) or []

    logger.warning(
        "[chat-history] sid=%r db_messages=%d",
        session_id,
        len(raw),
    )

    return _normalize_history_messages(raw, dont_know=dont_know)


def history_for_llm(
    history_msgs: List[Dict[str, str]],
    *,
    memory_mode: str,
    memory_max_messages: int,
) -> List[Dict[str, str]]:
    """
    Return only safe, short conversational history for the final LLM call.

    Important:
    - The final answer must be grounded in retrieved context, not old assistant text.
    - History is only for conversational continuity.
    - Full factual memory must come from Qdrant retrieval.
    """
    mode = (memory_mode or "window").lower().strip()

    if mode in ("off", "none", "disabled"):
        return []

    safe: List[Dict[str, str]] = []

    for msg in history_msgs:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()

        if role not in ("user", "assistant"):
            continue
        if not content:
            continue

        # Do not feed refusal/non-answer messages back to the LLM.
        lowered = content.lower()
        if "i don’t know based on the indexed documents" in lowered:
            continue
        if "i don't know based on the indexed documents" in lowered:
            continue
        if "non lo so in base ai documenti indicizzati" in lowered:
            continue

        # Avoid sending long old assistant answers as factual memory.
        if role == "assistant" and len(content) > 800:
            content = content[:800].rsplit(" ", 1)[0] + "..."

        safe.append({"role": role, "content": content})

    # Professional default: small sliding window.
    max_messages = max(0, int(memory_max_messages or 0))
    if max_messages <= 0:
        return []

    return safe[-max_messages:]


def history_for_rewrite(
    history_msgs: List[Dict[str, str]],
    *,
    max_messages: int = 6,
    max_chars_per_message: int = 500,
) -> List[Dict[str, str]]:
    """
    Return compact history only for follow-up query rewriting.

    This is used before retrieval to transform questions like:
    'what is his email?'
    into a standalone retrieval query.

    It must be short and must not include long assistant answers.
    """
    out: List[Dict[str, str]] = []

    for msg in history_msgs[-max_messages:]:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()

        if role not in ("user", "assistant"):
            continue
        if not content:
            continue

        lowered = content.lower()

        # Do not use refusal answers for rewriting.
        if "i don’t know based on the indexed documents" in lowered:
            continue
        if "i don't know based on the indexed documents" in lowered:
            continue
        if "non lo so in base ai documenti indicizzati" in lowered:
            continue

        # Remove citation markers like [1], [2].
        content = re.sub(r"\[\d+\]", "", content).strip()

        # Remove source-ish bracket text.
        content = re.sub(r"\[[^\]]{0,120}\]", "", content).strip()

        # Keep rewrite history compact.
        if len(content) > max_chars_per_message:
            content = content[:max_chars_per_message].rsplit(" ", 1)[0] + "..."

        if content:
            out.append({"role": role, "content": content})

    return out


def persist_db_exchange(
    session_id: str,
    *,
    user_query: str,
    assistant_answer: str,
) -> None:
    """
    Persist one user/assistant exchange to DB-backed history.
    """
    add_message(session_id, "user", user_query)
    add_message(session_id, "assistant", assistant_answer)


def get_or_create_ram_conversation(
    conversation_id: Optional[str],
) -> Tuple[str, List[Turn]]:
    """
    Return the RAM-backed conversation id and current turn list.
    """
    conv_id = conversation_id or str(uuid.uuid4())
    history = CONV.get(conv_id, [])
    return conv_id, history


def load_ram_history_messages(
    history: List[Turn],
    *,
    dont_know: str,
    limit: int,
) -> List[Dict[str, str]]:
    """
    Convert RAM-backed turn history into sanitized message dicts.
    """
    raw_items = [
        {"role": t.role, "content": t.content}
        for t in history[-limit:]
        if t.role in ("user", "assistant") and (t.content or "").strip()
    ]
    return _normalize_history_messages(raw_items, dont_know=dont_know)


def _save_ram_snapshot(
    *,
    conv_id: str,
    history: List[Turn],
    sessions_path: str,
) -> None:
    """
    Best-effort append-only snapshot of RAM conversations.
    Never crash the request on snapshot failure.
    """
    if not sessions_path:
        return

    try:
        dirpath = os.path.dirname(sessions_path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)

        with open(sessions_path, "a", encoding="utf-8") as f:
            rec = {
                "conversation_id": conv_id,
                "turns": [t.model_dump() for t in history],
                "ts": time.time(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        logger.exception("[chat-history] failed to snapshot RAM conversation")
        

def persist_ram_exchange(
    conv_id: str,
    history: List[Turn],
    *,
    user_query: str,
    assistant_answer: str,
    max_turns: int,
    sessions_path: str,
) -> List[Turn]:
    """
    Append one user/assistant exchange to RAM-backed history,
    trim to max_turns, update global store, and snapshot.
    """
    now = time.time()
    history = list(history)
    history.append(Turn(role="user", content=user_query, ts=now))
    history.append(Turn(role="assistant", content=assistant_answer, ts=time.time()))

    if len(history) > max_turns:
        history = history[-max_turns:]

    CONV[conv_id] = history
    _save_ram_snapshot(conv_id=conv_id, history=history, sessions_path=sessions_path)
    return history