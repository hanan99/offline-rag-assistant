# app/utils/text.py
# ✅
import os, re, math
from typing import Any


# ---------- Query normalization ------------------
QUERY_LOWERCASE = os.getenv("QUERY_LOWERCASE", "false").lower() in ("1","true","yes")           # If true, your _normalize_query() lowercases the user query.
QUERY_STRIP_PUNCT = os.getenv("QUERY_STRIP_PUNCT", "false").lower() in ("1","true","yes")       # If true, _normalize_query() removes most punctuation but preserves characters useful for URLs/emails/paths.

_RE_KEEPFUL = re.compile(r"[^\w\s@./:\-_]", flags=re.UNICODE)


def normalize_query(q: str) -> str:
    """
    Normalize user query for retrieval. Controlled by env toggles.
    """
    if not q:
        return ""
    out = q
    if QUERY_STRIP_PUNCT:
        # keep @ . / : - _ (emails, URLs, paths)
        out = _RE_KEEPFUL.sub(" ", out)
    if QUERY_LOWERCASE:
        out = out.lower()
    # collapse whitespace
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


# ------------ Clean wiki/table text for LLM -------------
def clean_context_text(t: str) -> str:
    """
    Cleanup wiki/table-ish text for LLM.
    Does NOT change facts, only reduces markup noise.
    """
    t = (t or "").replace("\r", "\n")

    # Remove wiki heading markers but keep text (==== Title ====, === PT.1 ===)
    t = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", t, flags=re.MULTILINE)
    t = re.sub(r"={2,}\s*([^=]+?)\s*={2,}", r"\1", t)

    # Table pipes spacing (keep readable)
    # t = t.replace("|", " | ")

    # Remove very noisy markup-only lines
    t = re.sub(r"^[\s\-\|\=\*#]{3,}$", "", t, flags=re.MULTILINE)

    # Collapse repeated separators (----, ====)
    t = re.sub(r"\s*[-=]{3,}\s*", "\n", t)

    # Normalize punctuation spacing: "key : value" -> "key: value"
    t = re.sub(r"\s*([:;,.])\s*", r"\1 ", t)
    t = re.sub(r" \n", "\n", t)

    # Final whitespace cleanup
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)

    return t.strip()

# ---------------- Normalization helpers (from server.py) ----------------
def norm_space(s: str) -> str:
    """Collapse whitespace and lowercase."""
    return re.sub(r"\s+", " ", (s or "")).strip().lower()

def norm_ws(x: str) -> str:
    """Collapse whitespace but keep case."""
    return re.sub(r"\s+", " ", (x or "")).strip()


# ---------------- JSON-safe conversion (from server.py) ----------------
def json_safe(x: Any) -> Any:
    """Convert NaN/Inf to None and recursively sanitize dict/list."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [json_safe(v) for v in x]
    return x




# ----------- Non-answer detection (from server.py) ----------------
_BAD_NONANSWER_PATTERNS = [
    r"\bplease let me know\b",
    r"\bi can help\b",
    r"\bi'?ll do my best\b",
    r"\bhowever, i need to clarify\b",
    r"\bthe text appears to be\b",
    r"\bwhich specific question\b",
    r"\bfeel free to ask\b",
    r"\bi need more information\b",
    r"\bfammi sapere\b",
    r"\bposso aiutarti\b",
    r"\bin base al contesto\b",
    r"\bdi quale domanda\b",
    r"\bnon è chiaro\b",
]


def is_nonanswer(answer: str, dont_know: str) -> bool:
    """
    Returns True if the model produced meta / assistant-y filler instead of answering.
    Also triggers if it contains the dont_know string (even with extra text).
    """
    a = (answer or "").strip()
    if not a:
        return True

    # If it includes dont_know anywhere, treat as refusal.
    if re.sub(r"\s+", " ", dont_know.strip()).lower() in re.sub(r"\s+", " ", a).lower():
        return True

    al = a.lower()
    return any(re.search(p, al) for p in _BAD_NONANSWER_PATTERNS)



# ---------------- Evidence extraction helpers (from server.py) ----------------
def extract_answer_line(forced: str) -> str:
    for ln in (forced or "").splitlines():
        if ln.strip().lower().startswith("answer:"):
            return ln.split(":", 1)[1].strip()
    return ""

def extract_evidence_line(forced: str) -> str:
    for ln in (forced or "").splitlines():
        if ln.strip().lower().startswith("evidence:"):
            return ln.split(":", 1)[1].strip()
    return ""


# ---------------- Content-word overlap helpers for grounding ----------------
# Used by evidence_in_context() below. Kept minimal and Italian/English-aware
# since the corpus and prompts are bilingual.
_STOPWORDS_IT_EN = {
    # Italian
    "il", "lo", "la", "i", "gli", "le", "di", "del", "della", "dei", "delle",
    "a", "e", "è", "per", "con", "su", "in", "un", "una", "che", "non", "si",
    "al", "allo", "alla", "ai", "agli", "alle",
    "da", "dal", "dallo", "dalla", "come", "sono",
    # English
    "the", "a", "an", "of", "to", "for", "with", "on", "in", "is", "are",
    "and", "or", "that", "this", "it", "as", "by", "be", "at", "was", "were",
}

_WORD_RE = re.compile(r"[a-zà-öø-ÿ0-9]+", re.IGNORECASE)


def _content_tokens(text: str) -> set:
    tokens = _WORD_RE.findall((text or "").lower())
    return {t for t in tokens if t not in _STOPWORDS_IT_EN and len(t) > 1}


def evidence_in_context(
    evidence: str,
    context: str,
    *,
    min_overlap_ratio: float = 0.6,
    min_tokens: int = 2,
) -> bool:
    """
    Verify the answer/evidence text is substantively grounded in CONTEXT.

    Two checks, in order:
    1. Exact substring match (fast path) -- still the strongest signal when
       it happens, e.g. a literal IP address or version string copied as-is
       from a table into the answer.
    2. Content-word overlap -- accepts paraphrased natural-language answers
       that restate a fact from CONTEXT in different wording, which is what
       the system prompt actually asks the model to produce (a direct
       sentence with an inline [n] citation, not a verbatim quote). Common
       stopwords are excluded so the overlap ratio reflects real content
       words rather than grammatical glue words shared by any two sentences.

    Replaces the previous implementation, which required the ENTIRE
    evidence string to appear verbatim in CONTEXT -- that almost never
    happens for a paraphrased natural-language answer, so it was close to
    dead code that silently rejected correct, well-grounded answers.
    """
    ev = (evidence or "").strip().strip('"').strip("\u201c\u201d")
    if len(ev) < 8:
        return False

    if norm_ws(ev) in norm_ws(context or ""):
        return True

    ev_tokens = _content_tokens(ev)
    if len(ev_tokens) < min_tokens:
        return False

    ctx_tokens = _content_tokens(context)
    if not ctx_tokens:
        return False

    overlap = ev_tokens & ctx_tokens
    ratio = len(overlap) / len(ev_tokens)
    return ratio >= min_overlap_ratio

# ---------------- Persona & greeting scrubber ----------------

_GREETING_ONLY_LINE = re.compile(
    r"^\s*(?:hi|hello|ciao|hey|salve|buongiorno|buonasera)"
    r"[\s,!.:-]*$",
    re.IGNORECASE | re.UNICODE,
)

_ASSISTANT_IDENTITY_LINE = re.compile(
    r"""^\s*(?:
        (?:i\s+am|i['’]?m)\s+
            (?:(?:the|an?)\s+)?
            (?:(?:your\s+company)\s+)?
            (?:(?:ai|virtual)\s+)?
            (?:assistant|chatbot|support\s+agent)
        |
        my\s+name\s+is\s+.+?
        |
        mi\s+chiamo\s+.+?
        |
        sono\s+
            (?:
                l['’]?\s*
            )?
            (?:
                assistente
                |chatbot
                |assistente\s+virtuale
                |assistente\s+ai
                |agente\s+di\s+supporto
            )
        |
        (?:we\s+at|our\s+team\s+at)\s+.+?
    )\s*[.!,:;-]*\s*$""",
    re.IGNORECASE | re.UNICODE | re.VERBOSE,
)

_ROLE_CLAIM_LINE = re.compile(
    r"^\s*(?:"
    r"i\s+am\s+(?:a\s+)?(?:support\s+agent|member\s+of\s+the\s+support\s+team)"
    r"|"
    r"sono\s+(?:un|una)\s+(?:agente|membro)\s+(?:del|della)\s+supporto"
    r")\s*[.!,:;-]*\s*$",
    re.IGNORECASE | re.UNICODE,
)

_USER_AFFIL_LINE = re.compile(
    r"^\s*(?:"
    r"you\s+(?:are|seem\s+to\s+be|appear\s+to\s+be)\s+"
    r"(?:a|an)?\s*(?:member|employee|staff)\s+of\b.*"
    r"|"
    r"sembra\s+che\s+tu\s+sia\s+"
    r"(?:un|una)?\s*(?:membro|dipendente)\s+di\b.*"
    r")$",
    re.IGNORECASE | re.UNICODE,
)


def strip_persona_and_greeting(
    text: str,
    lang_dont_know: str,
    *,
    empty_ok: bool = False,
) -> str:
    """
    Remove only explicit assistant greetings/persona claims.

    Important:
    - Never treats ordinary words such as Italian "sono" as persona markers.
    - Never removes arbitrary text inside a factual answer.
    - Sanitization is performed line-by-line.
    """
    if not text:
        return text

    lines = [
        line.rstrip()
        for line in text.splitlines()
        if line.strip()
    ]

    # Remove only leading standalone greetings / explicit identity claims.
    while lines:
        first = lines[0].strip()

        if (
            _GREETING_ONLY_LINE.fullmatch(first)
            or _ASSISTANT_IDENTITY_LINE.fullmatch(first)
            or _ROLE_CLAIM_LINE.fullmatch(first)
            or _USER_AFFIL_LINE.fullmatch(first)
        ):
            lines.pop(0)
            continue

        break

    if not lines:
        return "" if empty_ok else lang_dont_know

    cleaned = "\n".join(lines).strip()

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip() or ("" if empty_ok else lang_dont_know)