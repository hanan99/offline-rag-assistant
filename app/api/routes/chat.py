# app/api/routes/chat.py
# ✅✅
from __future__ import annotations

import re, time
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
import asyncio

from api.schemas import ChatContinueIn, ChatRequest
import logging
logger = logging.getLogger("rag.usage")

from services.request_registry import (
    EXECUTOR,
    create_request,
    get_request,
    set_future,
    mark_running,
    mark_done,
    mark_error,
    cancel_request,
    is_cancelled,
)


from core.settings import (
    # LLM + generation
    LLM_MODEL,

    # Prompt
    SYSTEM_PROMPT_FILE, 
    DEFAULT_SYSTEM_PROMPT,

    # Memory
    MEMORY_DB_LIMIT,
    MAX_TURNS,
    SESSIONS_PATH,

    # retrieval gate
    STRICT_MIN_TOP_SCORE,
    STRICT_MIN_AVG_TOPK,

    CONTENT_RICHNESS_MIN_CHARS,
    ENABLE_JUNK_CHUNK_DEMOTION,
)

from services.history_service import (
    resolve_db_session_id,
    load_db_history_messages,
    history_for_rewrite,
    persist_db_exchange,
    get_or_create_ram_conversation,
    load_ram_history_messages,
    persist_ram_exchange,
)

from services.retrieval_service import normalize_scope
from services.retrieval_flow_service import run_retrieval_flow
from services.rewrite_service import rewrite_query_with_history
from services.llm_service import ollama_chat, ollama_generate, usage_zero
from services.language_service import decide_lang

from utils.text import (
    normalize_query,
    strip_persona_and_greeting,
    is_nonanswer,
    extract_answer_line,
    extract_evidence_line,
    evidence_in_context,
)

from services.evidence_service import (
    extract_structured_evidence,
    format_structured_answer,
)

from services.context_service import (
    ctx_doc_key,
    prepare_context_text,
    build_context_and_citations,
    select_context_and_citations,
)

from utils.extractors import (
    wants_contact,
    contact_kind,
    extract_contacts_from_selected,
    wants_ip,
    target_company_from_query,
    IP_RE,
)

router = APIRouter(tags=["chat"])


GENERIC_IP_WORDS = {
    "ip", "address", "server", "host", "hostname", "machine",
    "what", "which", "is", "the", "of", "for", "give", "me",
    "show", "find", "tell", "please", "can", "you", "version", "versione",
}
_KV_PATTERN = re.compile(r"[:=]\s*[^\s|:=]{2,}")  # a colon/equals followed by real content, not just another pipe/blank


def _find_ips_in_selected_ctx(
    selected_ctx: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    seen = set()

    for h in selected_ctx:
        meta = h.get("meta") or {}
        src_n = meta.get("_ctx_n")
        title = h.get("title") or ""
        text = h.get("text") or h.get("snippet") or h.get("content") or ""
        hay = f"{title}\n{text}"

        ips = IP_RE.findall(hay)

        logger.warning(
            "[ip-debug] title=%r ips=%s text_preview=%r",
            title,
            ips,
            hay[:500],
        )

        for ip in ips:
            key = (ip, src_n, title)
            if key in seen:
                continue
            seen.add(key)

            m = re.search(re.escape(ip), hay)
            if m:
                start = max(0, m.start() - 120)
                end = min(len(hay), m.end() + 120)
                evidence = hay[start:end].strip()
            else:
                evidence = ip

            found.append({
                "ip": ip,
                "src_n": src_n,
                "title": title,
                "evidence": evidence,
            })

    return found


def _answer_from_structured_data(
    *,
    system_prompt: str,
    lang_line: str,
    dont_know: str,
    data_lines: List[str],
    timeout_s: int = 120,
) -> str:
    logger.warning(
        "[chat-shortcut] answer_from_structured_data lines=%d",
        len(data_lines),
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt + "\n\n" + lang_line,
        },
        {
            "role": "user",
            "content": (
                "Rules:\n"
                "- Use ONLY the DATA below.\n"
                "- Do NOT invent anything.\n"
                "- Keep it short and helpful.\n"
                "- Preserve citations like [1] exactly.\n\n"
                "DATA:\n" + "\n".join(data_lines)
            ),
        },
    ]

    try:
        rr = ollama_chat(messages, timeout=timeout_s)
        out = strip_persona_and_greeting((rr.get("text") or "").strip(), dont_know).strip()
        if out and not is_nonanswer(out, dont_know):
            return out
    except Exception as e:
        logger.warning("[chat-shortcut] answer_from_structured_data failed: %s", e)

    return "\n".join(data_lines) if data_lines else dont_know
# ---------- System prompt loading (file-backed, strict) ----------
def load_system_prompt() -> str:
    try:
        with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as f:
            t = f.read().strip()
            return t or DEFAULT_SYSTEM_PROMPT
    except Exception as e:
        logger.warning("Failed to load SYSTEM_PROMPT_FILE=%s: %s", SYSTEM_PROMPT_FILE, e)
        return DEFAULT_SYSTEM_PROMPT

SYSTEM_PROMPT = load_system_prompt()


def _is_greeting(q: str) -> bool:
    qn = (q or "").strip().lower()
    return qn in {"hi", "hello", "hey", "ciao", "salve", "buongiorno", "buonasera"} \
        or re.fullmatch(r"(hi|hello|hey|ciao|salve|buongiorno|buonasera)[!.\s]*", qn) is not None

def _company_from_conversation(
    current_query: str,
    history_messages: List[Dict[str, Any]],
) -> Optional[str]:
    """
    Resolve the active company for the current conversation.

    Priority:
    1. Company explicitly mentioned in the current raw user question.
    2. Most recent company explicitly mentioned in a previous user message.

    Assistant answers and rewritten queries are intentionally ignored because
    they may contain person names, hostnames, products, or other entities.
    """

    def _extract_explicit_company(text: str) -> Optional[str]:
        text = (text or "").strip()
        if not text:
            return None

        candidate = target_company_from_query(text)
        if not candidate:
            return None

        candidate = re.sub(r"\s+", " ", str(candidate)).strip(" \t\r\n-:;,.?")

        if not candidate:
            return None

        # Reject candidates when the current text does not contain a clear
        # company relationship. This avoids treating words such as "Give",
        # person names, or products as company names.
        has_company_relation = bool(
            re.search(
                r"(?i)\b(?:"
                r"company|customer|client|azienda|cliente|"
                r"at|presso|for|per|in|di"
                r")\b",
                text,
            )
        )

        if not has_company_relation:
            return None

        return candidate

    
    # Retain company scope only from previous user messages.
    # The current query is resolved dynamically from retrieved source data
    # inside run_retrieval_flow().
    for message in reversed(history_messages or []):
        if not isinstance(message, dict):
            continue

        role = str(message.get("role") or "").strip().lower()
        if role != "user":
            continue

        content = message.get("content")

        # Support message formats where content may be a list of blocks.
        if isinstance(content, list):
            text_parts = []

            for item in content:
                if isinstance(item, dict):
                    value = item.get("text") or item.get("content")
                    if value:
                        text_parts.append(str(value))
                elif item:
                    text_parts.append(str(item))

            content = " ".join(text_parts)

        previous_company = _extract_explicit_company(str(content or ""))
        if previous_company:
            return previous_company

    return None

def _extract_structured_role_contacts(
    selected_ctx: List[Dict[str, Any]],
    query: str,
) -> Optional[str]:
    """
    Extract role/person/contact facts from structured MediaWiki sections.

    Handles questions like:
    - who is the IT person there?
    - who is the contact person for IT?
    - chi è il referente IT?
    - chi è il referente tecnico?
    """
    ql = (query or "").lower()

    wants_reference_person = bool(re.search(
        r"(?i)\b("
        r"who\s+is|"
        r"chi\s+è|"
        r"contact\s+person|"
        r"reference\s+person|"
        r"referente|"
        r"responsabile|"
        r"it\s+person|"
        r"technical\s+contact|"
        r"contatto\s+tecnico"
        r")\b",
        query or "",
    ))

    # Keep your previous specific case too.
    wants_specific_ind_server = bool(re.search(
        r"(?i)("
        r"referente\s+per\s+parte\s+industriale\s*\(ind\)\s*server|"
        r"referente\s+ind\s*server|"
        r"who\s+is\s+the\s+contact.*ind\s*server|"
        r"chi\s+è\s+il\s+referente.*ind\s*server"
        r")",
        query or "",
    ))

    if not wants_reference_person and not wants_specific_ind_server:
        return None

    def _clean_value(v: str) -> str:
        v = re.sub(r"\s+", " ", v or "").strip()
        return v.strip(" -:;|")

    def _extract_field(block: str, names: List[str]) -> str:
        # Works with both newline-style and flattened table-style text.
        field_alt = "|".join(re.escape(x) for x in names)
        next_fields = (
            r"Ruolo|Nominativo|Nome|Telefono|Cellulare|Mobile|E-?Mail|Email|"
            r"Note|Descrizione|Sede|Indirizzo|Referente"
        )

        m = re.search(
            rf"(?is)\b(?:{field_alt})\s*:\s*(.+?)(?=\s+\b(?:{next_fields})\s*:|$)",
            block or "",
        )
        return _clean_value(m.group(1)) if m else ""

    def _role_score(role: str, full_block: str) -> int:
        text = f"{role} {full_block}".lower()
        score = 0

        # Query asks IT-related person.
        if re.search(r"\b(it|ict|informatic|informatica|tecnico|technical|support|assistenza)\b", ql):
            if re.search(r"\b(it|ict|informatic|informatica|tecnico|technical|support|assistenza)\b", text):
                score += 20

        # Query asks server/industrial specific role.
        if "ind" in ql or "server" in ql:
            if "ind" in text:
                score += 15
            if "server" in text:
                score += 15

        # Generic good role words.
        if re.search(r"\b(referente|responsabile|contact|contatto)\b", text):
            score += 5

        return score

    candidates: List[Dict[str, Any]] = []

    for h in selected_ctx:
        meta = h.get("meta") or {}
        src_n = int(meta.get("_ctx_n") or 1)
        txt = h.get("text") or h.get("snippet") or h.get("content") or ""

        # Split into possible structured rows/blocks.
        blocks = re.split(r"(?i)(?=\bRuolo\s*:)", txt)

        for block in blocks:
            if not re.search(r"(?i)\bRuolo\s*:", block or ""):
                continue

            role = _extract_field(block, ["Ruolo"])
            name = _extract_field(block, ["Nominativo", "Nome"])
            email = _extract_field(block, ["E-Mail", "Email", "Mail"])
            tel = _extract_field(block, ["Telefono", "Phone"])
            cell = _extract_field(block, ["Cellulare", "Mobile"])

            if not role or not name:
                continue

            candidates.append({
                "score": _role_score(role, block),
                "src_n": src_n,
                "role": role,
                "name": name,
                "email": email,
                "tel": tel,
                "cell": cell,
            })

    if not candidates:
        return None

    # Prefer the candidate whose role best matches the query.
    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]

    # If the user asked IT/technical but no candidate matched that idea,
    # avoid returning a random person.
    if re.search(r"\b(it|ict|informatic|informatica|tecnico|technical|support|assistenza)\b", ql):
        if best["score"] < 20:
            logger.warning(
                "[chat-shortcut] structured_role found candidates but none matched IT/technical query: %s",
                candidates[:3],
            )
            return None

    src_n = best["src_n"]
    parts = [f"{best['role']}: {best['name']} [{src_n}]"]

    if best["email"] and best["email"] not in {"-", "—", "N/A", "n/a"}:
        parts.append(f"Email: {best['email']} [{src_n}]")
    if best["tel"] and best["tel"] not in {"-", "—", "N/A", "n/a"}:
        parts.append(f"Telefono: {best['tel']} [{src_n}]")
    if best["cell"] and best["cell"] not in {"-", "—", "N/A", "n/a"}:
        parts.append(f"Cellulare: {best['cell']} [{src_n}]")

    logger.warning(
        "[chat-shortcut] structured_role extracted role=%r name=%r src=%s score=%s",
        best["role"],
        best["name"],
        src_n,
        best["score"],
    )

    return "\n".join(parts)

def _normalize_person_name(value: str) -> str:
    value = re.sub(r"[^\wÀ-ÖØ-öø-ÿ'’-]+", " ", value or "")
    return re.sub(r"\s+", " ", value).strip().lower()


def _requested_person_names(query: str) -> List[str]:
    """
    Extract full person names from the rewritten retrieval query.

    Examples:
    - "What is the email of Mario Rossi?"
    - "Give me the contact details of Mario Rossi and Luca Bianchi."
    """
    names = re.findall(
        r"\b[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’-]+"
        r"(?:\s+[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’-]+)+\b",
        query or "",
    )

    result: List[str] = []
    seen = set()

    for name in names:
        normalized = _normalize_person_name(name)
        if not normalized or normalized in seen:
            continue

        seen.add(normalized)
        result.append(name.strip())

    return result


def _contact_matches_requested_person(
    contact: Dict[str, Any],
    requested_names: List[str],
) -> bool:
    """
    Return True only when the contact is explicitly associated with one of
    the people named in the current query.
    """
    if not requested_names:
        return True

    contact_person = _normalize_person_name(
        str(contact.get("person") or "")
    )

    if not contact_person:
        return False

    contact_tokens = set(contact_person.split())

    for requested_name in requested_names:
        requested_normalized = _normalize_person_name(requested_name)
        requested_tokens = set(requested_normalized.split())

        if contact_person == requested_normalized:
            return True

        # Allow harmless formatting differences, but require all meaningful
        # name tokens to match.
        if (
            len(requested_tokens) >= 2
            and requested_tokens.issubset(contact_tokens)
        ):
            return True

    return False

def _try_shortcuts(query, selected_ctx, *, system_prompt, lang_line, dont_know):
    """
    Keep shortcuts only for highly structured facts.
    Everything else should fall back to the generic grounded answer path.
    """
    

    structured_answer = _extract_structured_role_contacts(selected_ctx, query)
    if structured_answer is not None:
        logger.warning("[chat-shortcut] structured_role shortcut used")

        lines = [ln.strip() for ln in structured_answer.splitlines() if ln.strip()]
        if not lines:
            return None

        first = lines[0]
        m = re.match(r"(.+?):\s*(.+?)(\s*\[\d+\])?$", first)
        if not m:
            return None   # do NOT return the raw chunk

        role = m.group(1).strip()
        name = m.group(2).strip()
        cite = (m.group(3) or "").strip()

        email = ""
        phone = ""
        mobile = ""

        for ln in lines[1:]:
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            k = k.strip().lower()
            v = v.strip()

            if k in {"email", "e-mail"}:
                email = v
            elif k in {"telefono", "phone"}:
                phone = v
            elif k in {"cellulare", "mobile"}:
                mobile = v

        if lang_line.startswith("Lingua:"):
            parts = [f"Il referente {role} è {name} {cite}.".strip()]
            if email:
                parts.append(f"La sua email è {email}.")
            if phone:
                parts.append(f"Il telefono è {phone}.")
            if mobile:
                parts.append(f"Il cellulare è {mobile}.")
            return " ".join(parts)

        parts = [f"The {role} contact is {name} {cite}.".strip()]
        if email:
            parts.append(f"The email is {email}.")
        if phone:
            parts.append(f"The phone number is {phone}.")
        if mobile:
            parts.append(f"The mobile number is {mobile}.")
        return " ".join(parts)

    kind = contact_kind(query)

    contact_lookup = wants_contact(query) or kind == "internal_number"

    if contact_lookup:
        if kind not in ("email", "phone", "internal_number"):
            return None

        try:
            contacts = extract_contacts_from_selected(
                selected_ctx,
                query,
            )
        except Exception as e:
            logger.exception(
                "[chat-shortcut] contact extraction failed: %s",
                e,
            )
            return None

        requested_names = _requested_person_names(query)

        contacts = [
            contact
            for contact in contacts
            if contact.get("type") == kind
        ]

        if requested_names:
            matched_contacts = [
                contact
                for contact in contacts
                if _contact_matches_requested_person(
                    contact,
                    requested_names,
                )
            ]

            logger.warning(
                "[chat-shortcut] person_contact_filter "
                "requested_names=%s before=%d after=%d",
                requested_names,
                len(contacts),
                len(matched_contacts),
            )

            contacts = matched_contacts

            # The user asked about specific people, but no contact is explicitly
            # associated with them. Do not fall through to the LLM, because the
            # remaining context may contain another person's contact details.
            if not contacts:
                logger.warning(
                    "[chat-shortcut] no contact explicitly associated "
                    "with requested people=%s",
                    requested_names,
                )
                return dont_know

        if contacts:
            logger.warning("[chat-shortcut] contact shortcut used kind=%s count=%d", kind, len(contacts))

            if kind == "internal_number":
                contact = contacts[0]

                value = str(contact.get("value") or "").strip()
                person = str(contact.get("person") or "").strip()
                src_n = int(contact.get("src_n") or 1)

                if not value:
                    return dont_know

                if lang_line.startswith("Lingua:"):
                    if person:
                        return f"Il numero interno di {person} è {value} [{src_n}]."
                    return f"Il numero interno è {value} [{src_n}]."

                if person:
                    return f"The internal number of {person} is {value} [{src_n}]."
                return f"The internal number is {value} [{src_n}]."
            

            contact = contacts[0]

            value = str(contact.get("value") or "").strip()
            person = str(contact.get("person") or "").strip()
            src_n = int(contact.get("src_n") or 1)

            if not value:
                return dont_know

            if kind == "email":
                if lang_line.startswith("Lingua:"):
                    if person:
                        return f"L'email di {person} è {value} [{src_n}]."
                    return f"L'email è {value} [{src_n}]."

                if person:
                    return f"The email address of {person} is {value} [{src_n}]."
                return f"The email address is {value} [{src_n}]."

            if kind == "phone":
                if lang_line.startswith("Lingua:"):
                    if person:
                        return f"Il numero di telefono di {person} è {value} [{src_n}]."
                    return f"Il numero di telefono è {value} [{src_n}]."

                if person:
                    return f"The phone number of {person} is {value} [{src_n}]."
                return f"The phone number is {value} [{src_n}]."

            return dont_know

    if wants_ip(query):
        logger.warning("[chat-shortcut] ip shortcut used")

        ip_matches = _find_ips_in_selected_ctx(selected_ctx)

        # Only hard-abstain when we really have a strict host token
        # and no exact IP evidence was found.
        if not ip_matches:
            logger.warning("[chat-shortcut] ip shortcut found no IP, falling back to normal grounded flow")
            return None

        unique_ips: List[Dict[str, Any]] = []
        seen_ips = set()
        for item in ip_matches:
            ip = item["ip"]
            if ip in seen_ips:
                continue
            seen_ips.add(ip)
            unique_ips.append(item)

        if len(unique_ips) == 1:
            item = unique_ips[0]
            if lang_line.startswith("Lingua:"):
                return f"L'indirizzo IP risulta essere {item['ip']} [{item['src_n']}]."
            return f"The IP address appears to be {item['ip']} [{item['src_n']}]."

        ip_list = ", ".join(f"{x['ip']} [{x['src_n']}]" for x in unique_ips[:3])
        if lang_line.startswith("Lingua:"):
            return f"Ho trovato più indirizzi IP associati: {ip_list}."
        return f"I found multiple associated IP addresses: {ip_list}."

    return None

def _rewrite_query_safe(
    query: str,
    history_msgs: List[Dict[str, str]],
    *,
    dont_know: str,
) -> str:
    """
    Best-effort wrapper around rewrite_query_with_history().
    Falls back to the original normalized query if rewrite is unavailable,
    fails, or returns low-quality text.
    """
    base = normalize_query(query)

    if not history_msgs:
        return base

    rewritten = None

    try:
        rewritten = rewrite_query_with_history(query, history_msgs)
    except TypeError:
        try:
            rewritten = rewrite_query_with_history(query=query, history_msgs=history_msgs)
        except TypeError:
            try:
                rewritten = rewrite_query_with_history(query=query, history=history_msgs)
            except Exception as e:
                logger.warning("[chat-rewrite] rewrite failed, using original query: %s", e)
                return base
        except Exception as e:
            logger.warning("[chat-rewrite] rewrite failed, using original query: %s", e)
            return base
    except Exception as e:
        logger.warning("[chat-rewrite] rewrite failed, using original query: %s", e)
        return base

    if isinstance(rewritten, dict):
        rewritten = (
            rewritten.get("query")
            or rewritten.get("rewritten_query")
            or rewritten.get("text")
            or ""
        )

    rewritten = strip_persona_and_greeting(str(rewritten or "").strip(), dont_know).strip()

    # Remove editorial / assistant-style asides that should never be part of a retrieval query.
    # Example: "<name> (This was the right name) email" -> "<name> email"
    rewritten = re.sub(r"\([^)]{0,160}\)", " ", rewritten)
    rewritten = re.sub(r"\[[^\]]{0,80}\]", " ", rewritten)

    # Collapse whitespace after cleanup
    rewritten = re.sub(r"\s{2,}", " ", rewritten).strip()

    logger.warning("[chat-rewrite] cleaned=%r", rewritten)

    rewritten = normalize_query(rewritten)

    # reject clearly bad rewrite outputs
    if not rewritten:
        return base
    if is_nonanswer(rewritten, dont_know):
        return base
    if len(rewritten) < 3:
        return base
    if re.search(r"\[\d+\]", rewritten):
        return base

    return rewritten


def _answer_with_llm(
    *,
    query: str,
    context: str,
    history_msgs: List[Dict[str, str]],
    system_prompt: str,
    lang_line: str,
    dont_know: str,
    contact_kind_q: Optional[str] = None,
    trace_id: str = "",
):
    def _email_candidates(s: str) -> List[str]:
        t = s or ""
        t = re.sub(r"[<>]", "", t)
        t = re.sub(r"[\r\n\t]+", " ", t)

        # normalize spaced email forms
        t = re.sub(r"\s*@\s*", "@", t)
        t = re.sub(r"\s*\.\s*", ".", t)

        out = []
        for m in re.finditer(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", t):
            out.append(m.group(0).lower().strip(" .,:;()[]{}"))

        # dedupe while preserving order
        seen = set()
        uniq = []
        for x in out:
            if x in seen:
                continue
            seen.add(x)
            uniq.append(x)
        return uniq
    
    def _query_asks_person_specific_contact(q: str) -> bool:
        q = q or ""
        return bool(re.search(r"\b[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’-]+(?:\s+[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’-]+)+\b", q))
    
    def _citations_within_range(s: str, max_n: int) -> bool:
        """
        Validate both single and grouped citations:
        [1]
        [1, 2]
        [1,2,3]
        """
        groups = re.findall(
            r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]",
            s or "",
        )

        nums: List[int] = []

        for group in groups:
            nums.extend(
                int(value.strip())
                for value in group.split(",")
                if value.strip().isdigit()
            )

        if not nums:
            return False

        return all(1 <= n <= max_n for n in nums)

    def _contains_email(s: str) -> Optional[str]:
        vals = _email_candidates(s)
        return vals[0] if vals else None

    def _phone_candidates(s: str) -> List[Dict[str, str]]:
        """
        Extract phone-like values from text.

        Supports:
        - normal phone numbers
        - mobile numbers
        - internal/rubrica extensions like 123, 1234, 12345
        - numbers inside parentheses, e.g. (1234)

        Short numbers are accepted only when the query/context is clearly about
        rubrica/internal/contact data, to avoid accepting random years or IDs.
        """
        text = s or ""

        allow_short_internal = bool(re.search(
            r"(?i)\b(rubrica|interno|interna|internal|extension|ext|int\.?|telefono|phone|cellulare|mobile)\b",
            f"{query}\n{context}",
        ))

        found: List[Dict[str, str]] = []
        seen = set()

        # First: normal long phone/mobile numbers.
        for m in re.finditer(r"(?<!\d)(?:\+?\d[\d\s()./-]{6,}\d)(?!\d)", text):
            raw = m.group(0).strip()
            digits = re.sub(r"\D", "", raw)

            if 7 <= len(digits) <= 15:
                key = digits
                if key not in seen:
                    seen.add(key)
                    found.append({"raw": raw, "digits": digits})

        # Second: short internal/rubrica numbers.
        if allow_short_internal:
            for m in re.finditer(r"(?<!\d)\(?\d{3,6}\)?(?!\d)", text):
                raw = m.group(0).strip()
                digits = re.sub(r"\D", "", raw)

                if 3 <= len(digits) <= 6:
                    key = digits
                    if key not in seen:
                        seen.add(key)
                        found.append({"raw": raw, "digits": digits})

        return found


    def _contains_phone(s: str) -> Optional[str]:
        vals = _phone_candidates(s)
        return vals[0]["raw"] if vals else None

    def _contact_answer_supported(s: str) -> bool:
        ans_emails = set(_email_candidates(s))
        ctx_emails = set(_email_candidates(context))

        if ans_emails and (ans_emails & ctx_emails):
            return True

        ans_phones = _phone_candidates(s)
        ctx_digits_text = re.sub(r"\D", "", context or "")

        for p in ans_phones:
            digits = p.get("digits") or ""
            if digits and digits in ctx_digits_text:
                return True

        return False

    def _clean_answer_text(s: str) -> str:
        s = strip_persona_and_greeting((s or "").strip(), dont_know)

        lines = [ln.rstrip() for ln in s.splitlines()]

        if lines:
            first = lines[0].strip()
            if re.fullmatch(r"(?i)(hi|hello|ciao|salve|buongiorno|buonasera)[\s,!.:-]*", first):
                lines = lines[1:]

        s = "\n".join(lines).strip()
        s = re.sub(r"\n{3,}", "\n\n", s)
        return s

    def _has_citations(s: str) -> bool:
        """
        Accept citations such as:
        [1]
        [1, 2]
        [1,2,3]
        """
        return bool(re.search(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", s or ""))

    def _looks_grounded(s: str) -> bool:
        s = _clean_answer_text(s)
        if not s:
            return False
        if is_nonanswer(s, dont_know):
            return False
        if not _has_citations(s):
            return False

        body = re.sub(
            r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]",
            "",
            s,
        )
        body = re.sub(r"\s+", " ", body).strip()
        return len(body) >= 12

    def _looks_supported_by_context(s: str) -> bool:
        s = _clean_answer_text(s)
        if not s:
            return False
        if is_nonanswer(s, dont_know):
            return False

        try:
            ans_line = extract_answer_line(s) or s
        except Exception:
            ans_line = s

        try:
            ev_line = extract_evidence_line(s) or ans_line
        except Exception:
            ev_line = ans_line

        try:
            if ev_line and evidence_in_context(ev_line, context):
                return True
        except Exception:
            pass

        try:
            if ans_line and len(ans_line.strip()) >= 12 and evidence_in_context(ans_line, context):
                return True
        except Exception:
            pass

        return False

    def _is_generic_bad(s: str) -> bool:
        body = re.sub(
            r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]",
            "",
            s,
        )
        body = re.sub(r"\s+", " ", body).strip()
        return bool(re.search(
            r"(?i)(contact (the )?(technical )?support|contattare (il )?supporto|consult (the )?(official )?(site|website)|consultare (il )?sito)",
            body,
        ))
    
    def _usable_answer(s: str) -> bool:
        s = _clean_answer_text(s)

        if not s:
            return False
        
        if _is_generic_bad(s):
            return False
        

        if contact_kind_q == "email":
            ans_emails = set(_email_candidates(s))
            ctx_emails = set(_email_candidates(context))
            person_specific = _query_asks_person_specific_contact(query)
            citations_ok = _citations_within_range(s, len(re.findall(r"(?m)^\[\d+\]\s", context or "")))

            if person_specific:
                # For named-person queries, do NOT accept an answer
                # just because some email exists somewhere in context.
                if citations_ok and _looks_supported_by_context(s):
                    return True
                return False

            if ans_emails and (ans_emails & ctx_emails) and citations_ok:
                return True

            if _looks_grounded(s) and _looks_supported_by_context(s) and citations_ok:
                return True

            return False

        if contact_kind_q in ("phone", "internal_number"):
            ans_phones = _phone_candidates(s)
            ctx_digits_text = re.sub(r"\D", "", context or "")

            for p in ans_phones:
                digits = p.get("digits") or ""
                if digits and digits in ctx_digits_text:
                    return True

            if _looks_grounded(s) and _contact_answer_supported(s):
                logger.warning("[chat-llm] accepting grounded phone/internal-number answer")
                return True

            if _looks_grounded(s) and _looks_supported_by_context(s):
                logger.warning("[chat-llm] accepting grounded/supported phone answer without exact regex phone match")
                return True

            return False

        grounded_ok = _looks_grounded(s)
        supported_ok = _looks_supported_by_context(s)
        contact_supported_ok = _contact_answer_supported(s)

        if grounded_ok:
            return True
        if supported_ok:
            return True
        if contact_supported_ok:
            return True

        logger.warning(
            "[chat-llm] usable_answer_rejected contact_kind=%r grounded=%s supported=%s contact_supported=%s answer=%r",
            contact_kind_q,
            grounded_ok,
            supported_ok,
            contact_supported_ok,
            s[:800],
        )

        return False
    

    def _is_timeout_payload(d: Dict[str, Any]) -> bool:
        raw = d.get("raw") or {}
        err = str(raw.get("error") or "").lower()
        detail = str(raw.get("detail") or "").lower()
        return err == "timeout" or "timed out" in detail


    def _salvage_main_answer(s: str) -> bool:
        s = _clean_answer_text(s)

        if not s:
            return False
        if is_nonanswer(s, dont_know):
            return False
        if _is_generic_bad(s):
            return False

        # For explicit contact questions, allow a supported answer even if the
        # exact regex/citation checks were too strict.
        if contact_kind_q in ("email", "phone"):
            if _looks_supported_by_context(s):
                return True
            if _contact_answer_supported(s):
                return True
            return False

        # Generic fallback: supported by context and not empty
        return _looks_supported_by_context(s)

    messages = [{"role": "system", "content": system_prompt + "\n\n" + lang_line + "\n"}]
    messages.extend(history_msgs)
    messages.append({
        "role": "user",
        "content": (
            f"QUESTION: {query}\n\n"
            f"CONTEXT (numbered excerpts):\n{context}\n\n"
           "Instructions:\n"
            "- Answer ONLY the current QUESTION.\n"
            "- Do NOT answer previous questions from the conversation.\n"
            "- Do NOT mention other companies, people, or roles unless the current QUESTION asks for them.\n"
            "- Answer concisely in the specified language.\n"
            "- Combine evidence from multiple context excerpts only when needed.\n"
            "- Every factual answer MUST contain at least one inline bracket citation such as [1].\n"
            "- Never return a factual answer without a citation.\n"
            "- Place the citation immediately after the supported fact.\n"
            "- Use ONLY the provided CONTEXT.\n"
            "- If there is more than one supported answer for the CURRENT QUESTION, list them all.\n"
            "- Do NOT merge facts about different people from different snippets unless the connection is explicit.\n"
            "- Only state a person-role relationship if the same snippet explicitly supports that relationship.\n"
            f"- If insufficient, say exactly: {dont_know}"
        )
    })

    data = {"usage": usage_zero()}
    main_answer = ""

    try:
        logger.warning(
            "[chat-llm] trace_id=%r main_call query=%r context_chars=%d history_msgs=%d",
            trace_id, query[:120], len(context or ""), len(history_msgs or [])
        )
        data = ollama_chat(messages, timeout=300)
        if _is_timeout_payload(data):
            logger.warning("[chat-llm] main_call returned timeout payload, retrying once with longer timeout")
            data = ollama_chat(messages, timeout=400)

        logger.warning("[chat-llm] trace_id=%r data_before_clean=%r", trace_id, data)
        main_answer = _clean_answer_text((data.get("text") or "").strip())
        logger.warning("[chat-llm] trace_id=%r main_answer_raw=%r", trace_id, main_answer)
    except Exception as e: 
        logger.warning("[llm] ollama_chat failed: %s", e)
        return dont_know, data
    main_email = _contains_email(main_answer)
    main_phone = _contains_phone(main_answer)
    main_grounded = _looks_grounded(main_answer)
    main_supported = _looks_supported_by_context(main_answer)
    main_contact_supported = _contact_answer_supported(main_answer)

    logger.warning(
        "[chat-llm] trace_id=%r main_answer_check contact_kind=%r email=%r phone=%r grounded=%s supported=%s contact_supported=%s answer=%r",
        trace_id,
        contact_kind_q,
        main_email,
        main_phone,
        main_grounded,
        main_supported,
        main_contact_supported,
        main_answer[:1200],
    )

    main_usable = _usable_answer(main_answer)
    main_salvageable = _salvage_main_answer(main_answer)

    logger.warning(
        "[chat-llm] trace_id=%r main_decision usable=%s salvageable=%s",
        trace_id,
        main_usable,
        main_salvageable,
    )

    if main_usable:
        return main_answer, data

    if not context or context == "NO_CONTEXT":
        if main_salvageable:
            logger.warning("[chat-llm] returning salvageable main answer because no fallback context is available")
            return main_answer, data
        return dont_know, data

    fallback_prompt = (
        f"{lang_line}\n"
        "TASK: Answer the question using ONLY the CONTEXT.\n\n"
        "Rules:\n"
        "1) Return the FINAL answer directly.\n"
        "2) Every factual answer MUST include at least one inline citation such as [1].\n"
        "3) Never output a factual answer without a citation.\n"
        "4) If there are multiple supported answers, list them all.\n"
        "5) Do NOT invent names, roles, titles, or relationships.\n"
        "6) Stay very close to the wording of the supporting context.\n"
        f"6) If the CONTEXT is insufficient, output exactly: {dont_know}\n\n"
        f"QUESTION: {query}\n\n"
        f"CONTEXT:\n{context}\n"
    )

    try:
        logger.warning(
            "[chat-llm] trace_id=%r fallback_final_answer query=%r context_chars=%d",
            trace_id, query[:120], len(context or "")
        )
        rr = ollama_generate(fallback_prompt, timeout=120)
        forced = _clean_answer_text((rr.get("text") or "").strip())
        logger.warning("[chat-llm] trace_id=%r fallback_raw=%r", trace_id, forced[:1200])

        fallback_email = _contains_email(forced)
        fallback_phone = _contains_phone(forced)

        forced_usable = _usable_answer(forced)

        logger.warning(
            "[chat-llm] trace_id=%r fallback_check contact_kind_q=%r usable=%s email=%r phone=%r ",
            trace_id,
            contact_kind_q,
            forced_usable,
            fallback_email,
            fallback_phone,
        )

        if forced_usable:
            return forced, {"usage": rr.get("usage", usage_zero())}
    except Exception as e:
        logger.warning("[chat-llm] trace_id=%r fallback failed: %s", trace_id, e)

    # Final safety: if fallback failed but main answer is still non-empty
    # and not obviously garbage, keep the main answer instead of forcing dont_know.
    if main_salvageable:
        return main_answer, data

    return dont_know, data

# asks Starlette/FastAPI whether the client connection is already closed
async def _client_gone(request: Request, where: str = "") -> bool:
    try:
        gone = await request.is_disconnected()
        if gone:
            logger.warning("[client-disconnect] where=%s", where)
        return gone
    except Exception as e:
        logger.warning("[client-disconnect] check failed where=%s err=%s", where, e)
        return False


def _chat_success_payload(
    *,
    session_id: str | None,
    answer: str,
    sources: list,
    usage: Dict[str, Any],
    timing: Dict[str, Any],
) -> Dict[str, Any]:
    retriever_info = {}
    if isinstance(timing, dict):
        retriever_info = timing.get("retriever") or {}

    return {
        "session_id": session_id,
        "answer": answer,
        "sources": sources,
        "usage": usage,
        "timing": _enrich_timing(timing, retriever_info),
        "aborted": False,
    }

def _enrich_timing(
    timing: Dict[str, Any],
    retriever_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Add stable, evaluation-friendly timing aliases.

    Keeps old keys for UI/backward compatibility:
      ms_retr, ms_gen, ms_total

    Adds clearer keys for evaluation:
      retrieval_ms, generation_ms, total_ms,
      embedding_ms, qdrant_ms, rerank_ms
    """
    out = dict(timing or {})
    retriever_info = retriever_info or out.get("retriever") or {}

    def _num(*keys: str):
        for k in keys:
            v = out.get(k)
            if v is None and isinstance(retriever_info, dict):
                v = retriever_info.get(k)
            if v is None:
                continue
            try:
                return round(float(v), 2)
            except Exception:
                continue
        return None

    retrieval_ms = _num("retrieval_ms", "retr_ms", "ms_retr")
    generation_ms = _num("generation_ms", "gen_ms", "ms_gen")
    total_ms = _num("total_ms", "ms_total")
    prep_ms = _num("prep_ms", "ms_prep")

    embedding_ms = _num("embedding_ms", "embed_ms", "t_embed_ms", "ms_embed")
    qdrant_ms = _num("qdrant_ms", "t_qdrant_ms", "ms_qdrant")
    rerank_ms = _num("rerank_ms", "t_rerank_ms", "ms_rerank")

    out["retrieval_ms"] = retrieval_ms
    out["generation_ms"] = generation_ms
    out["total_ms"] = total_ms
    out["prep_ms"] = prep_ms
    out["embedding_ms"] = embedding_ms
    out["qdrant_ms"] = qdrant_ms
    out["rerank_ms"] = rerank_ms

    base = total_ms or out.get("ms_total")
    try:
        base_f = float(base) if base is not None else None
    except Exception:
        base_f = None

    if base_f and base_f > 0:
        out["percent_retrieval"] = round((retrieval_ms / base_f) * 100, 1) if retrieval_ms is not None else None
        out["percent_generation"] = round((generation_ms / base_f) * 100, 1) if generation_ms is not None else None
        out["percent_rerank"] = round((rerank_ms / base_f) * 100, 1) if rerank_ms is not None else None
    else:
        out["percent_retrieval"] = None
        out["percent_generation"] = None
        out["percent_rerank"] = None

    out["backend_timing_available"] = any(
        v is not None
        for v in [retrieval_ms, generation_ms, total_ms, embedding_ms, qdrant_ms, rerank_ms]
    )

    return out

def _chat_abort_payload(message: Optional[str] = None) -> Dict[str, Any]:
    return {
        "session_id": None,
        "answer": message or "Request cancelled by user.",
        "sources": [],
        "usage": usage_zero(),
        "timing": {},
        "aborted": True,
        "detail": "request cancelled",
    }


def _chat_continue_abort_payload(message: Optional[str] = None) -> Dict[str, Any]:
    return {
        "conversation_id": None,
        "answer": message or "Request cancelled by user.",
        "sources": [],
        "turns": 0,
        "selected_k": 0,
        "model": LLM_MODEL,
        "timing": {},
        "usage": usage_zero(),
        "aborted": True,
        "detail": "request cancelled",
    }

def _chat_error_payload(message: str) -> Dict[str, Any]:
    msg = (message or "unknown error").strip()
    return {
        "session_id": None,
        "answer": "Request failed.",
        "sources": [],
        "usage": usage_zero(),
        "timing": {},
        "aborted": False,
        "detail": msg,
    }

def _request_cancelled(request_id: str | None) -> bool:
    return bool(request_id and is_cancelled(request_id))

async def _should_abort(
    *,
    request: Request | None,
    request_id: str | None,
    where: str,
) -> bool:
    if request is not None and await _client_gone(request, where):
        return True
    if _request_cancelled(request_id):
        logger.warning("[job-cancelled] where=%s request_id=%s", where, request_id)
        return True
    return False



def _is_junk_chunk(hit: Dict[str, Any]) -> bool:
    text = (hit.get("text") or hit.get("snippet") or hit.get("content") or "").strip()
    title = (hit.get("title") or "").strip()

    if not text:
        return True

    stripped = re.sub(r"(?im)^\s*(title|section)\s*:\s*.*$", "", text)
    stripped = re.sub(r"\s+", " ", stripped).strip()

    if not stripped:
        return True
    if title and stripped.lower() == title.lower():
        return True

    # Real content = has at least one genuine key:value / key|=value pair.
    # This correctly keeps short-but-complete answers (e.g. "Versione: Windows
    # Server 2025") while still catching bare headers and empty table shells
    # like "Produttore |: Tipo - Descrizione |, Note | |: |" (colon present,
    # but nothing but more pipes/blanks after it).
    if _KV_PATTERN.search(stripped):
        return False

    # Fallback: no key-value pattern at all -- only then does length matter,
    # as a last-resort signal for free-text stubs.
    return len(stripped) < CONTENT_RICHNESS_MIN_CHARS



def _demote_junk_duplicate_hits(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Within each source document, push clearly junk (title-only / near-empty)
    chunks to the end. Relative order among all substantive chunks is left
    exactly as the retriever/reranker produced it -- this function only
    ever removes stubs from contention, it never re-ranks real content
    against real content. This is what prevents a longer-but-irrelevant
    chunk from displacing the actually-relevant one for the same page.
    """
    if not ENABLE_JUNK_CHUNK_DEMOTION:
        return hits

    def _doc_key(hit: Dict[str, Any]) -> str:
        meta = hit.get("meta") or {}
        return str(
            meta.get("page_id")
            or meta.get("doc_id")
            or meta.get("parent_id")
            or hit.get("title")
            or ""
        ).strip().lower()

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for hit in hits or []:
        key = _doc_key(hit)
        grouped.setdefault(key, [])
        if key not in order:
            order.append(key)
        grouped[key].append(hit)

    out: List[Dict[str, Any]] = []
    for key in order:
        group = grouped[key]
        substantive = [h for h in group if not _is_junk_chunk(h)]
        junk = [h for h in group if _is_junk_chunk(h)]

        if junk:
            logger.info(
                "[junk-demotion] doc=%r demoted=%d kept_order=%d titles_demoted=%s",
                key, len(junk), len(substantive),
                [h.get("title") for h in junk][:3],
            )

        out.extend(substantive + junk)  # each sublist keeps retriever order
    return out


def _rubrica_relevance_score(hit: Dict[str, Any]) -> int:
    """
    Score a chunk's relevance specifically for contact/rubrica lookups
    (internal numbers, email, phone). Only ever invoked when the query
    itself is already detected as a contact-style query -- see
    _prioritize_contact_chunks() -- so it cannot affect unrelated queries
    like server specs or ticket lookups.
    """
    text = (hit.get("text") or hit.get("snippet") or hit.get("content") or "")
    compact_text = re.sub(r"\s+", " ", text).strip()
    tl = compact_text.lower()

    score = 0
    if "rubrica" in tl:
        score += 10
    if "interno" in tl or "interna" in tl:
        score += 15
    if "nominativo" in tl or "nome" in tl:
        score += 10
    if "e-mail" in tl or "email" in tl or "mail:" in tl:
        score += 10
    if "telefono" in tl or "cellulare" in tl or "phone" in tl or "mobile" in tl:
        score += 10

    # Small, capped length tiebreak only -- not a dominant factor like before.
    score += min(len(compact_text), 1000) // 100

    return score


def _prioritize_contact_chunks(
    hits: List[Dict[str, Any]],
    query: str,
) -> List[Dict[str, Any]]:
    """
    For contact/rubrica-style queries only, reorder chunks WITHIN each
    source document by rubrica relevance. Chunks from different documents
    are never reordered relative to each other -- only siblings from the
    same page/ticket are re-sorted, and only when the query is already
    confirmed to be a contact lookup by wants_contact()/contact_kind().
    """
    if not (wants_contact(query) or contact_kind(query) is not None):
        return hits

    def _doc_key(hit: Dict[str, Any]) -> str:
        meta = hit.get("meta") or {}
        return str(
            meta.get("page_id")
            or meta.get("doc_id")
            or meta.get("parent_id")
            or hit.get("title")
            or ""
        ).strip().lower()

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for hit in hits or []:
        key = _doc_key(hit)
        grouped.setdefault(key, [])
        if key not in order:
            order.append(key)
        grouped[key].append(hit)

    out: List[Dict[str, Any]] = []
    for key in order:
        group = grouped[key]
        group.sort(key=_rubrica_relevance_score, reverse=True)
        out.extend(group)
    return out

# --------- /chat  (DB-backed) -------------------------------
async def run_chat_request(
    req: ChatRequest,
    request: Request | None = None,
    request_id: str | None = None,
) -> Dict[str, Any]:
    query = (req.q or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty query")

    if await _should_abort(request=request, request_id=request_id, where="after_empty_query"):
        return _chat_abort_payload()

    t0 = time.perf_counter()
    t_gen0 = None

    # ---- language selection ----
    hdr_lang = (request.headers.get("x-lang") or "").lower().strip() if request else ""
    accept = (request.headers.get("accept-language") or "").lower() if request else ""
    accept0 = accept.split(",")[0].strip() if accept else ""

    hdr_hint = (
        "it" if (hdr_lang.startswith("it") or accept0.startswith("it")) else
        "en" if (hdr_lang.startswith("en") or accept0.startswith("en")) else
        None
    )


    final_lang = decide_lang(query, req.lang, hdr_hint)
    if final_lang == "it":
        lang_line = "Lingua: rispondi ESATTAMENTE in italiano. Non cambiare lingua."
        dont_know = "Non lo so in base ai documenti indicizzati."
    else:
        lang_line = "Language: answer EXACTLY in English. Do not switch language."
        dont_know = "I don’t know based on the indexed documents."

    if await _should_abort(request=request, request_id=request_id, where="after_language_selection"):
        return _chat_abort_payload(dont_know)

    # ---- session ----
    user_id = request.headers.get("x-user", "anon") if request else "anon"
    sid = resolve_db_session_id(
        user_id=user_id,
        requested_session_id=req.session_id,
    )
    logger.warning("[chat-entry] sid=%r raw_query=%r request_id=%r", sid, query[:200], request_id)

    # ---- greeting short-circuit ----
    if _is_greeting(query):
        answer = "Ciao! Come posso aiutarti?" if final_lang == "it" else "Hi! How can I help?"
        persist_db_exchange(
            sid,
            user_query=query,
            assistant_answer=answer,
        )

        t1 = time.perf_counter()
        return _chat_success_payload(
            session_id=sid,
            answer=answer,
            sources=[],
            usage=usage_zero(),
            timing={
                "ms_retr": 0.0,
                "ms_prep": 0.0,
                "ms_gen": 0.0,
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": "",
                "model": LLM_MODEL,
                "retriever": {},
            },
        )

    # ---- history ----
    if await _should_abort(request=request, request_id=request_id, where="before_history"):
        return _chat_abort_payload(dont_know)

    history_msgs = load_db_history_messages(
        sid,
        limit=MEMORY_DB_LIMIT,
        dont_know=dont_know,
    )

    rewrite_history_msgs = history_for_rewrite(
        history_msgs,
        max_messages=6,
        max_chars_per_message=500,
    )

    logger.warning(
        "[chat-history] sid=%r full_history=%d rewrite_history=%d",
        sid,
        len(history_msgs),
        len(rewrite_history_msgs),
    )

    # ---- rewrite ----
    if await _should_abort(request=request, request_id=request_id, where="before_rewrite"):
        return _chat_abort_payload(dont_know)

    retr_query = _rewrite_query_safe(
        query,
        rewrite_history_msgs,
        dont_know=dont_know,
    )
    logger.warning("[chat-entry] sid=%r rewritten_query=%r request_id=%r", sid, retr_query[:200], request_id)

    # ---- retrieve + rank + gate ----
    scope = normalize_scope(req.scope)
    t_retr0 = time.perf_counter()

    if await _should_abort(
        request=request,
        request_id=request_id,
        where="before_retrieval",
    ):
        return _chat_abort_payload(dont_know)

    active_company = _company_from_conversation(
        query,
        history_msgs,
    )

    logger.warning(
        "[chat-company-state] sid=%r active_company=%r",
        sid,
        active_company,
    )

    retr = run_retrieval_flow(
        retr_query,
        scope,
        original_query=query,
        company_hint=active_company,
        retr_metrics=True,
    )
    logger.warning(
        "[chat-flow] query=%r retr_query=%r hits=%d top=%.3f avgk=%.3f request_id=%r",
        query[:120],
        retr_query[:120],
        len(retr["hits"]),
        retr["top_score"],
        retr["avgk"],
        request_id,
    )
    # Temporal/aggregation queries ("last 7 days", "most recent ticket",
    # "all tickets") produce a deterministic pre-formatted answer in
    # run_retrieval_flow(). Skip the entire normal pipeline (junk-demotion,
    # context selection, shortcuts, LLM generation) for these — the answer
    # is already final and must not be re-synthesized by the LLM.
    if "temporal_answer" in retr:
        logger.warning(
            "[chat-flow] temporal_answer_shortcut sid=%r request_id=%r",
            sid, request_id,
        )

        temporal_source_hits = []
        for h in retr["hits"]:
            hh = dict(h)
            hh["text"] = prepare_context_text(h)
            if not hh["text"]:
                continue
            temporal_source_hits.append(hh)

        _, temporal_citations = build_context_and_citations(temporal_source_hits)

        answer = retr["temporal_answer"]
        persist_db_exchange(
            sid,
            user_query=query,
            assistant_answer=answer,
        )

        t1 = time.perf_counter()
        return _chat_success_payload(
            session_id=sid,
            answer=answer,
            sources=temporal_citations,
            usage=usage_zero(),
            timing={
                "ms_retr": round((time.perf_counter() - t_retr0) * 1000, 2),
                "ms_prep": 0.0,
                "ms_gen": 0.0,
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "model": LLM_MODEL,
                "retriever": retr.get("retriever") or {},
                "answer_route": "temporal_structured",
            },
        )

    t_retr = time.perf_counter()
    t_prep = t_retr

    if await _should_abort(request=request, request_id=request_id, where="after_retrieval"):
        return _chat_abort_payload(dont_know)

    
    raw_hits = retr["raw_hits"]
    hits = _demote_junk_duplicate_hits(retr["hits"])
    hits = _prioritize_contact_chunks(hits, retr_query)

    for idx, h in enumerate(hits[:12], start=1):
        meta = h.get("meta") or {}

        logger.warning(
            "[source-key-debug] i=%d key=%r source=%r meta_source=%r "
            "wiki=%r title=%r parent_id=%r page_id=%r doc_id=%r id=%r",
            idx,
            ctx_doc_key(h),
            h.get("source"),
            meta.get("source"),
            meta.get("wiki"),
            h.get("title"),
            meta.get("parent_id"),
            meta.get("page_id"),
            meta.get("doc_id"),
            meta.get("id"),
        )

    top_score = retr["top_score"]
    avgk = retr["avgk"]
    retriever_info = retr["retriever"]

    # Build a larger source list for the UI, separate from the smaller LLM context
    ui_source_hits = []
    seen_ui = set()

    for h in hits:
        key = ctx_doc_key(h)
        if key in seen_ui:
            continue
        seen_ui.add(key)

        hh = dict(h)
        hh["text"] = prepare_context_text(h)
        if not hh["text"]:
            continue

        ui_source_hits.append(hh)
        if len(ui_source_hits) >= 8:
            break

    _, ui_citations = build_context_and_citations(ui_source_hits)

    selected_scan_preview = [h for h in hits if (h.get("text") or "").strip()][:5]
    _, citations_preview = build_context_and_citations(selected_scan_preview)
    contact_kind_q = contact_kind(retr_query)
    explicit_contact_fact = contact_kind_q in ("email", "phone", "internal_number")
    low_confidence = (not hits) or (top_score < STRICT_MIN_TOP_SCORE) or (avgk < STRICT_MIN_AVG_TOPK)
    structured_only_bypass = explicit_contact_fact or wants_ip(query)

    if low_confidence and not structured_only_bypass:
        answer = dont_know
        persist_db_exchange(
            sid,
            user_query=query,
            assistant_answer=answer,
        )

        t1 = time.perf_counter()
        return _chat_success_payload(
            session_id=sid,
            answer=answer,
            sources=citations_preview,
            usage=usage_zero(),
            timing={
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "retr_main_k": len(raw_hits or []),
                "selected_k": 0,
                "top_score": round(top_score, 3),
                "avg_topk": round(avgk, 3),
                "model": LLM_MODEL,
                "retriever": retriever_info,
            },
        )

    # ---- select context ----
    if await _should_abort(request=request, request_id=request_id, where="before_select_context"):
        return _chat_abort_payload(dont_know)

    selected_ctx, context, citations = select_context_and_citations(hits, query)
    


    for i, h in enumerate(selected_ctx, start=1):
        logger.warning(
            "[selected-ctx-debug] i=%d title=%r keys=%s text_preview=%r",
            i,
            h.get("title"),
            list(h.keys()),
            (h.get("text") or h.get("snippet") or h.get("content") or "")[:1000],
        )

    logger.warning(
        "[chat-flow] selected_ctx=%d context_chars=%d selected_titles=%s request_id=%r",
        len(selected_ctx),
        len(context or ""),
        [f"{h.get('source')}::{h.get('title')}" for h in selected_ctx],
        request_id,
    )

    t_prep = time.perf_counter()

    if not selected_ctx and not structured_only_bypass:
        answer = dont_know
        persist_db_exchange(
            sid,
            user_query=query,
            assistant_answer=answer,
        )

        t1 = time.perf_counter()
        return _chat_success_payload(
            session_id=sid,
            answer=answer,
            sources=ui_citations,
            usage=usage_zero(),
            timing={
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "model": LLM_MODEL,
                "retriever": retriever_info,
            },
        )
    
    # ---- shortcuts ----
    if await _should_abort(request=request, request_id=request_id, where="before_shortcuts"):
        return _chat_abort_payload(dont_know)

    shortcut_scan_hits = []
    for h in hits[:8]:
        hh = dict(h)
        hh["text"] = prepare_context_text(h)
        if not (hh.get("text") or "").strip():
            continue
        shortcut_scan_hits.append(hh)

    # ---- structured evidence extraction ----
    # Person-specific contact questions must be handled by the strict
    # person-to-contact shortcut. The generic structured extractor can see a
    # contact belonging to another row/person and return it incorrectly.
    if contact_kind_q in ("email", "phone", "internal_number"):
        evidence = None
        logger.warning(
            "[chat-evidence] skipping generic structured evidence "
            "for strict contact lookup kind=%r",
            contact_kind_q,
        )
    else:
        evidence = extract_structured_evidence(
            f"{query}\n{retr_query}",
            shortcut_scan_hits,
        )
        
    if evidence:
        answer = format_structured_answer(
            evidence,
            lang=final_lang,
            dont_know=dont_know,
        )

        if answer == dont_know:
            logger.warning(
                "[chat-evidence] structured evidence rejected by formatter; continuing normal flow"
            )
        else:
            persist_db_exchange(
                sid,
                user_query=query,
                assistant_answer=answer,
            )

            t1 = time.perf_counter()
            return _chat_success_payload(
                session_id=sid,
                answer=answer,
                sources=citations,
                usage=usage_zero(),
                timing={
                    "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                    "ms_prep": round((t_prep - t_retr) * 1000, 2),
                    "ms_gen": round((t1 - t_prep) * 1000, 2),
                    "ms_total": round((t1 - t0) * 1000, 2),
                    "retr_query": retr_query,
                    "selected_k": len(selected_ctx),
                    "top_score": round(top_score, 3),
                    "avg_topk": round(avgk, 3),
                    "model": LLM_MODEL,
                    "retriever": retriever_info,
                    "answer_route": "structured_evidence",
                },
            )
    shortcut_answer = _try_shortcuts(
        retr_query,
        selected_ctx,  # ← Pass ALL selected context, not just top 8
        system_prompt=SYSTEM_PROMPT,
        lang_line=lang_line,
        dont_know=dont_know,
    )

    if shortcut_answer is not None:
        answer = shortcut_answer
        persist_db_exchange(
            sid,
            user_query=query,
            assistant_answer=answer,
        )

        t1 = time.perf_counter()
        return _chat_success_payload(
            session_id=sid,
            answer=answer,
            sources=citations,
            usage=usage_zero(),
            timing={
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "selected_k": len(selected_ctx),
                "top_score": round(top_score, 3),
                "avg_topk": round(avgk, 3),
                "model": LLM_MODEL,
                "retriever": retriever_info,
            },
        )
    if low_confidence and not structured_only_bypass:
        answer = dont_know
        persist_db_exchange(
            sid,
            user_query=query,
            assistant_answer=answer,
        )

        t1 = time.perf_counter()
        return _chat_success_payload(
            session_id=sid,
            answer=answer,
            sources=citations,
            usage=usage_zero(),
            timing={
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "selected_k": len(selected_ctx),
                "top_score": round(top_score, 3),
                "avg_topk": round(avgk, 3),
                "model": LLM_MODEL,
                "retriever": retriever_info,
            },
        )

    # ---- grounded LLM answer ----
    if await _should_abort(request=request, request_id=request_id, where="before_llm_history"):
        return _chat_abort_payload(dont_know)

    # Important:
    # History is used only for rewriting the retrieval query.
    # The final answer must be based only on the current QUESTION + current CONTEXT.
    llm_history_msgs = []

    t_gen0 = time.perf_counter()
    logger.warning("[chat-entry] sid=%r before_llm query=%r retr_query=%r request_id=%r", sid, query[:200], retr_query[:200], request_id)

    if await _should_abort(request=request, request_id=request_id, where="before_llm"):
        return _chat_abort_payload(dont_know)

    logger.warning("[chat-llm] starting llm sid=%r request_id=%r", sid, request_id)
    answer, data = _answer_with_llm(
        query=query,
        context=context,
        history_msgs=llm_history_msgs,
        system_prompt=SYSTEM_PROMPT,
        lang_line=lang_line,
        dont_know=dont_know,
        contact_kind_q=contact_kind_q,
        trace_id=sid,
    )
    logger.warning("[chat-flow] request_id=%r llm_finished sid=%r", request_id, sid)

    if await _should_abort(request=request, request_id=request_id, where="before_persist"):
        return _chat_abort_payload(dont_know)

    logger.warning("[chat-flow] request_id=%r before_persist sid=%r", request_id, sid)

    persist_db_exchange(
        sid,
        user_query=query,
        assistant_answer=answer,
    )

    logger.warning("[chat-flow] request_id=%r after_persist sid=%r", request_id, sid)

    t1 = time.perf_counter()
    payload = _chat_success_payload(
        session_id=sid,
        answer=answer,
        sources=citations,
        usage=data.get("usage", usage_zero()),
        timing={
            "ms_retr": round((t_retr - t_retr0) * 1000, 2),
            "ms_prep": round((t_prep - t_retr) * 1000, 2),
            "ms_gen": round((t1 - t_gen0) * 1000, 2) if t_gen0 else 0.0,
            "ms_total": round((t1 - t0) * 1000, 2),
            "retr_query": retr_query,
            "retr_main_k": len(raw_hits or []),
            "selected_k": len(selected_ctx),
            "top_score": round(top_score, 3),
            "avg_topk": round(avgk, 3),
            "model": LLM_MODEL,
            "retriever": retriever_info,
        },
    )

    logger.warning("[chat-flow] request_id=%r returning_success sid=%r", request_id, sid)
    return payload


@router.post("/chat")
async def chat(req: ChatRequest, request: Request):
    result = await run_chat_request(req, request=request, request_id=None)
    return JSONResponse(result, status_code=200)

# -----------------/chat/continue (RAM-backed) ----------------------------
@router.post("/chat/continue")
async def chat_continue(req: ChatContinueIn, request: Request):
    query = (req.q or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty query")

    if await _client_gone(request, "continue_after_empty_query"):
        return _chat_continue_abort_payload()

    t0 = time.perf_counter()
    t_gen0 = None

    # ---- language selection ----
    hdr_lang = (request.headers.get("x-lang") or "").lower().strip()
    accept = (request.headers.get("accept-language") or "").lower()
    accept0 = accept.split(",")[0].strip() if accept else ""

    hdr_hint = (
        "it" if (hdr_lang.startswith("it") or accept0.startswith("it")) else
        "en" if (hdr_lang.startswith("en") or accept0.startswith("en")) else
        None
    )

    final_lang = decide_lang(query, None, hdr_hint)
    if final_lang == "it":
        lang_line = "Lingua: rispondi ESATTAMENTE in italiano. Non cambiare lingua."
        dont_know = "Non lo so in base ai documenti indicizzati."
    else:
        lang_line = "Language: answer EXACTLY in English. Do not switch language."
        dont_know = "I don’t know based on the indexed documents."

    conv_id, history = get_or_create_ram_conversation(req.conversation_id)
    logger.warning("[chat-continue-entry] conv_id=%r raw_query=%r", conv_id, query[:200])
    logger.warning(
        "[chat-continue] req.conversation_id=%r resolved_conv_id=%r turns_before=%d",
        req.conversation_id,
        conv_id,
        len(history),
    )

    # ---- rewrite ----
    if await _client_gone(request, "continue_before_ram_history"):
        return _chat_continue_abort_payload(dont_know)
    
    ram_history_msgs = load_ram_history_messages(
        history,
        dont_know=dont_know,
        limit=MAX_TURNS - 1,
    )

    rewrite_history_msgs = history_for_rewrite(
        ram_history_msgs,
        max_messages=6,
        max_chars_per_message=500,
    )

    if await _client_gone(request, "continue_before_llm_history"):
        return _chat_continue_abort_payload(dont_know)

    # Important:
    # RAM history is used only for rewriting the retrieval query.
    # The final answer must be based only on the current QUESTION + current CONTEXT.
    llm_history_msgs = []


    retr_query = _rewrite_query_safe(
        query,
        rewrite_history_msgs,
        dont_know=dont_know,
    )
    logger.warning(
        "[chat-continue] ram_history_msgs=%d rewrite_history_msgs=%d llm_history_msgs=%d",
        len(ram_history_msgs),
        len(rewrite_history_msgs),
        len(llm_history_msgs),
    )
    logger.warning(
        "[chat-continue-entry] conv_id=%r rewritten_query=%r",
        conv_id,
        retr_query[:200],
    )
    # ---- retrieve + rank + gate ----
    scope = normalize_scope(req.scope)
    t_retr0 = time.perf_counter()

    if await _client_gone(request, "continue_before_retrieval"):
        return _chat_continue_abort_payload(dont_know)

    active_company = _company_from_conversation(
        query,
        ram_history_msgs,
    )

    logger.warning(
        "[chat-company-state] conv_id=%r active_company=%r",
        conv_id,
        active_company,
    )

    retr = run_retrieval_flow(
        retr_query,
        scope,
        original_query=query,
        company_hint=active_company,
        retr_metrics=False,
    )

    logger.warning(
        "[chat-flow] continue query=%r retr_query=%r hits=%d top=%.3f avgk=%.3f",
        query[:120],
        retr_query[:120],
        len(retr["hits"]),
        retr["top_score"],
        retr["avgk"],
    )

    # Same temporal short-circuit as /chat — see run_chat_request for details.
    if "temporal_answer" in retr:
        logger.warning(
            "[chat-flow] temporal_answer_shortcut conv_id=%r",
            conv_id,
        )

        temporal_source_hits = []
        for h in retr["hits"]:
            hh = dict(h)
            hh["text"] = prepare_context_text(h)
            if not hh["text"]:
                continue
            temporal_source_hits.append(hh)

        _, temporal_citations = build_context_and_citations(temporal_source_hits)

        answer = retr["temporal_answer"]
        history = persist_ram_exchange(
            conv_id,
            history,
            user_query=query,
            assistant_answer=answer,
            max_turns=MAX_TURNS,
            sessions_path=SESSIONS_PATH,
        )

        t1 = time.perf_counter()
        return {
            "conversation_id": conv_id,
            "answer": answer,
            "sources": temporal_citations,
            "turns": len(history),
            "selected_k": 0,
            "model": LLM_MODEL,
            "timing": {
                "ms_retr": round((time.perf_counter() - t_retr0) * 1000, 2),
                "ms_prep": 0.0,
                "ms_gen": 0.0,
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "answer_route": "temporal_structured",
            },
            "usage": usage_zero(),
        }

    t_retr = time.perf_counter()
    t_prep = t_retr
    if await _client_gone(request, "continue_after_retrieval"):
        return _chat_continue_abort_payload(dont_know)
    
    hits = _demote_junk_duplicate_hits(retr["hits"])
    hits = _prioritize_contact_chunks(hits, retr_query)
    top_score = retr["top_score"]
    avgk = retr["avgk"]

    # Build a larger source list for the UI, separate from the smaller LLM context
    ui_source_hits = []
    seen_ui = set()

    for h in hits:
        key = ctx_doc_key(h)
        if key in seen_ui:
            continue
        seen_ui.add(key)

        hh = dict(h)
        hh["text"] = prepare_context_text(h)
        if not hh["text"]:
            continue

        ui_source_hits.append(hh)
        if len(ui_source_hits) >= 8:
            break

    _, ui_citations = build_context_and_citations(ui_source_hits)

    selected_scan_preview = [h for h in hits if (h.get("text") or "").strip()][:5]
    _, citations_preview = build_context_and_citations(selected_scan_preview)

    contact_kind_q = contact_kind(retr_query)
    explicit_contact_fact = contact_kind_q in ("email", "phone", "internal_number")
    low_confidence = (not hits) or (top_score < STRICT_MIN_TOP_SCORE) or (avgk < STRICT_MIN_AVG_TOPK)
    structured_only_bypass = explicit_contact_fact or wants_ip(query)

    if low_confidence and not structured_only_bypass:
        answer = dont_know
        history = persist_ram_exchange(
            conv_id,
            history,
            user_query=query,
            assistant_answer=answer,
            max_turns=MAX_TURNS,
            sessions_path=SESSIONS_PATH,
        )

        logger.warning(
            "[chat-continue] persisted conv_id=%r turns_after=%d",
            conv_id,
            len(history),
        )        

        t1 = time.perf_counter()
        return {
            "conversation_id": conv_id,
            "answer": answer,
            "sources": ui_citations,
            "turns": len(history),
            "selected_k": 0,
            "model": LLM_MODEL,
            "timing": {
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "top_score": round(top_score, 3),
                "avg_topk": round(avgk, 3),
            },
            "usage": usage_zero(),
        }

    # ---- select context ----
    if await _client_gone(request, "continue_before_select_context"):
        return _chat_continue_abort_payload(dont_know)
    
    selected_ctx, context, citations = select_context_and_citations(hits, query)
    
    

    for i, h in enumerate(selected_ctx, start=1):
        logger.warning(
            "[selected-ctx-debug] i=%d title=%r keys=%s text_preview=%r",
            i,
            h.get("title"),
            list(h.keys()),
            (h.get("text") or h.get("snippet") or h.get("content") or "")[:1000],
        )

    logger.warning(
        "[chat-flow] selected_ctx=%d context_chars=%d selected_titles=%s",
        len(selected_ctx),
        len(context or ""),
        [f"{h.get('source')}::{h.get('title')}" for h in selected_ctx],
    )

    t_prep = time.perf_counter()

    if not selected_ctx and not structured_only_bypass:
        answer = dont_know
        history = persist_ram_exchange(
            conv_id,
            history,
            user_query=query,
            assistant_answer=answer,
            max_turns=MAX_TURNS,
            sessions_path=SESSIONS_PATH,
        )
        logger.warning(
            "[chat-continue] persisted conv_id=%r turns_after=%d",
            conv_id,
            len(history),
        )

        t1 = time.perf_counter()
        return {
            "conversation_id": conv_id,
            "answer": answer,
            "sources": ui_citations,
            "turns": len(history),
            "selected_k": 0,
            "model": LLM_MODEL,
            "timing": {
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
            },
            "usage": usage_zero(),
        }

    # ---- shortcuts ----
    if await _client_gone(request, "continue_before_shortcuts"):
        return _chat_continue_abort_payload(dont_know)
    
    shortcut_scan_hits = []
    for h in hits[:8]:
        hh = dict(h)
        hh["text"] = prepare_context_text(h)
        if not (hh.get("text") or "").strip():
            continue
        shortcut_scan_hits.append(hh)

    if contact_kind_q in ("email", "phone", "internal_number"):
        evidence = None
        logger.warning(
            "[chat-continue-evidence] skipping generic structured evidence "
            "for strict contact lookup kind=%r",
            contact_kind_q,
        )
    else:
        evidence = extract_structured_evidence(
            f"{query}\n{retr_query}",
            shortcut_scan_hits,
        )

    if evidence:
        answer = format_structured_answer(
            evidence,
            lang=final_lang,
            dont_know=dont_know,
        )

        if answer == dont_know:
            logger.warning(
                "[chat-continue-evidence] structured evidence rejected by formatter; continuing normal flow"
            )
        else:
            history = persist_ram_exchange(
                conv_id,
                history,
                user_query=query,
                assistant_answer=answer,
                max_turns=MAX_TURNS,
                sessions_path=SESSIONS_PATH,
            )

            logger.warning(
                "[chat-continue] structured_evidence persisted conv_id=%r turns_after=%d",
                conv_id,
                len(history),
            )

            t1 = time.perf_counter()
            return {
                "conversation_id": conv_id,
                "answer": answer,
                "sources": citations,
                "turns": len(history),
                "selected_k": len(selected_ctx),
                "model": LLM_MODEL,
                "timing": {
                    "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                    "ms_prep": round((t_prep - t_retr) * 1000, 2),
                    "ms_gen": round((t1 - t_prep) * 1000, 2),
                    "ms_total": round((t1 - t0) * 1000, 2),
                    "retr_query": retr_query,
                    "top_score": round(top_score, 3),
                    "avg_topk": round(avgk, 3),
                    "answer_route": "structured_evidence",
                },
                "usage": usage_zero(),
            }

    shortcut_answer = _try_shortcuts(
        retr_query,
        selected_ctx,  # ← Pass ALL selected context, not just top 8
        system_prompt=SYSTEM_PROMPT,
        lang_line=lang_line,
        dont_know=dont_know,
    )

    if shortcut_answer is not None:
        answer = shortcut_answer
        history = persist_ram_exchange(
            conv_id,
            history,
            user_query=query,
            assistant_answer=answer,
            max_turns=MAX_TURNS,
            sessions_path=SESSIONS_PATH,
        )

        logger.warning(
            "[chat-continue] persisted conv_id=%r turns_after=%d",
            conv_id,
            len(history),
        )

        t1 = time.perf_counter()
        return {
            "conversation_id": conv_id,
            "answer": answer,
            "sources": citations,
            "turns": len(history),
            "selected_k": len(selected_ctx),
            "model": LLM_MODEL,
            "timing": {
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "top_score": round(top_score, 3),
                "avg_topk": round(avgk, 3),
            },
            "usage": usage_zero(),
        }

    if low_confidence and not structured_only_bypass:
        answer = dont_know
        history = persist_ram_exchange(
            conv_id,
            history,
            user_query=query,
            assistant_answer=answer,
            max_turns=MAX_TURNS,
            sessions_path=SESSIONS_PATH,
        )

        logger.warning(
            "[chat-continue] persisted conv_id=%r turns_after=%d",
            conv_id,
            len(history),
        )

        t1 = time.perf_counter()
        return {
            "conversation_id": conv_id,
            "answer": answer,
            "sources": citations,
            "turns": len(history),
            "selected_k": len(selected_ctx),
            "model": LLM_MODEL,
            "timing": {
                "ms_retr": round((t_retr - t_retr0) * 1000, 2),
                "ms_prep": round((t_prep - t_retr) * 1000, 2),
                "ms_gen": round((t1 - t_prep) * 1000, 2),
                "ms_total": round((t1 - t0) * 1000, 2),
                "retr_query": retr_query,
                "top_score": round(top_score, 3),
                "avg_topk": round(avgk, 3),
            },
            "usage": usage_zero(),
        }


    # ---- grounded LLM answer ----
    t_gen0 = time.perf_counter()
    logger.warning("[chat-continue-entry] conv_id=%r before_llm query=%r retr_query=%r", conv_id, query[:200], retr_query[:200])
    if await _client_gone(request, "continue_before_llm"):
        return _chat_continue_abort_payload(dont_know)

    logger.warning("[chat-llm] starting llm conv_id=%r", conv_id)
    answer, data = _answer_with_llm(
        query=query,
        context=context,
        history_msgs=llm_history_msgs,
        system_prompt=SYSTEM_PROMPT,
        lang_line=lang_line,
        dont_know=dont_know,
        contact_kind_q=contact_kind_q,
        trace_id=conv_id,
    )

    # ---- persist ----
    if await _client_gone(request, "continue_before_persist"):
        return _chat_continue_abort_payload(dont_know)

    history = persist_ram_exchange(
        conv_id,
        history,
        user_query=query,
        assistant_answer=answer,
        max_turns=MAX_TURNS,
        sessions_path=SESSIONS_PATH,
    )
    logger.warning(
        "[chat-continue] persisted conv_id=%r turns_after=%d",
        conv_id,
        len(history),
    )

    t1 = time.perf_counter()
    return {
        "conversation_id": conv_id,
        "answer": answer,
        "sources": citations,
        "turns": len(history),
        "selected_k": len(selected_ctx),
        "model": LLM_MODEL,
        "timing": {
            "ms_retr": round((t_retr - t_retr0) * 1000, 2),
            "ms_prep": round((t_prep - t_retr) * 1000, 2),
            "ms_gen": round((t1 - t_gen0) * 1000, 2) if t_gen0 else 0.0,
            "ms_total": round((t1 - t0) * 1000, 2),
            "retr_query": retr_query,
            "top_score": round(top_score, 3),
            "avg_topk": round(avgk, 3),
        },
        "usage": data.get("usage", usage_zero()),
    }


@router.post("/chat/start")
def chat_start(req: ChatRequest):
    rid = create_request(req.q, req.scope, req.session_id)

    def _job():
        try:
            # queued job may have been cancelled before it actually starts
            if is_cancelled(rid):
                mark_done(rid, _chat_abort_payload("Request cancelled by user."))
                logger.warning("[chat-start] rid=%s cancelled_before_start", rid)
                return

            started = mark_running(rid)
            if not started:
                mark_done(rid, _chat_abort_payload("Request cancelled by user."))
                logger.warning("[chat-start] rid=%s cancelled_at_mark_running", rid)
                return

            if is_cancelled(rid):
                mark_done(rid, _chat_abort_payload("Request cancelled by user."))
                logger.warning("[chat-start] rid=%s cancelled_before_run_chat_request", rid)
                return

            result = asyncio.run(run_chat_request(req, request=None, request_id=rid))
            logger.warning("[chat-start] rid=%s run_chat_request finished", rid)

            mark_done(rid, result)
            logger.warning("[chat-start] rid=%s mark_done finished", rid)

        except Exception as e:
            logger.exception("[chat-start] background request failed rid=%s", rid)
            mark_error(rid, str(e))

    fut = EXECUTOR.submit(_job)
    set_future(rid, fut)

    return {"request_id": rid, "status": "queued"}


@router.get("/chat/result/{request_id}")
def chat_result(request_id: str):
    item = get_request(request_id)
    if not item:
        raise HTTPException(status_code=404, detail="request_id not found")

    status = item.get("status")
    result = item.get("result")
    error = item.get("error")

    if status == "error" and not result:
        result = _chat_error_payload(error or "unknown error")

    if status == "cancel_requested" and not result:
        result = _chat_abort_payload("Stop requested. Waiting for the job to reach a safe checkpoint.")

    if status == "cancelled" and not result:
        result = _chat_abort_payload("Request cancelled by user.")

    return {
        "request_id": request_id,
        "status": status,
        "result": result,
        "error": error,
    }


@router.post("/chat/cancel/{request_id}")
def chat_cancel(request_id: str):
    ok = cancel_request(request_id)
    if not ok:
        raise HTTPException(status_code=404, detail="request_id not found")

    item = get_request(request_id)
    status = item["status"] if item else "cancel_requested"

    return {
        "request_id": request_id,
        "status": status,
    }