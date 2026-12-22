# app/utils/extractors.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import logging

logger = logging.getLogger("rag.usage")


# ---------------------------
# Core regexes
# ---------------------------

IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)

PHONE_RE = re.compile(
    r"""
    (?<!\d)
    (?:\+\d{1,3}[\s\-]?)?          # optional country code, must start with +
    \d{2,4}(?:[\s\-]\d{2,4}){2,5}  # digit groups, unambiguous splitting
    (?!\d)
    """,
    re.VERBOSE,
)



EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

NAME_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’\-]{1,}"
    r"(?:\s+[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’\-]{1,}){1,3})\b"
)

def _normalize_email_spacing(text: str) -> str:
    """
    Normalize email addresses broken by MediaWiki/table formatting.

    Examples:
      name @ company . com  -> name@company.com
      name@company. com     -> name@company.com
      name @company.com     -> name@company.com
    """
    value = text or ""

    value = re.sub(
        r"(?<=[A-Za-z0-9._%+-])\s*@\s*(?=[A-Za-z0-9.-])",
        "@",
        value,
    )

    value = re.sub(
        r"(?<=[A-Za-z0-9-])\s*\.\s*(?=[A-Za-z]{2,}\b)",
        ".",
        value,
    )

    return value
# ---------------------------
# Intent / stopword vocab
# ---------------------------

_CONTACT_STOPWORDS = {
    "give", "show", "tell", "me", "the", "a", "an", "of", "from", "for", "in",
    "numero", "telefono", "cellulare", "contatto", "email", "mail",
    "phone", "mobile", "cell", "telephone", "contact",
    "company", "azienda", "get", "find", "who", "what",
    "please", "can", "could", "my", "your", "chi", "come",
    "per", "favore", "puoi", "potresti", "dammi", "dimmi",
    "name", "nome", "manager", "security", "responsabile", "referente",
    "interno", "internal", "it", "address", "indirizzo",
}

# Keep these specific. Do not use overly broad hints here.
CONTACT_PERSON_HINTS = [
    "contact person",
    "it contact",
    "it responsible",
    "responsible for it",
    "referente it",
    "responsabile it",
    "referente informatico",
]

_ROLE_TITLE_HINTS = [
    "responsabile", "referente",
    "it manager", "security manager", "it security manager",
    "ciso", "cio", "cto",
    "administrator", "system administrator", "sysadmin",
    "amministratore", "tecnico", "supporto", "helpdesk",
    "manager",
]

# Used for window detection.
ROLE_HINTS = [
    "it security manager",
    "security manager",
    "system administrator",
    "it manager",
    "responsabile",
    "referente",
    "administrator",
    "sysadmin",
    "amministratore",
    "helpdesk",
    "supporto",
    "cybersecurity",
    "security",
    "manager",
    "tecnico",
    "tecnica",
    "support",
    "ciso",
    "cio",
    "cto",
]

# These are okay for query detection, but too generic to return as a role.
_ROLE_EXTRACT_SKIP = {"manager", "security", "support", "tecnico", "tecnica"}

_BAD_PERSON_WINDOW_WORDS = {
    "grazie", "cordiali saluti", "best regards", "kind regards",
    "buongiorno", "buonasera", "ciao", "hello", "hi",
    "ticket", "queue", "state", "customer user",
}

NAME_BLACKLIST = {
    "general data", "user data", "contact data", "company data",
    "dati generali", "dati utente", "dati contatto", "dati azienda",
    "main contact", "main", "contact", "contact person", "it contact",
    "primary contact", "customer", "client", "vendor", "supplier",
}

GREETING_NAME_WORDS = {
    "buongiorno", "buonasera", "ciao", "salve", "hello", "hi", "hey",
    "gentile", "egregio", "egregia", "spettabile",
}

GENERIC_NAME_WORDS = {
    "main", "contact", "primary", "referent", "referente", "responsible",
    "manager", "support", "helpdesk", "team", "office", "ufficio", "servizio"
}


# ---------------------------
# Company extraction config
# ---------------------------

_COMPANY_STOP_TAIL = {
    "who", "what", "which", "chi", "cosa", "quale",
    "contact", "person", "referente", "responsabile", "manager",
    "email", "mail", "phone", "telefono", "numero",
    "support", "supporto", "helpdesk", "network", "it",
}

_COMPANY_STOPWORDS = {
    "referente", "responsabile", "contact", "person", "contatto",
    "parte", "industriale", "ind", "server", "email", "mail",
    "phone", "telefono", "cellulare", "support", "supporto",
    "helpdesk", "manager", "owner", "role", "it",
}


# ---------------------------
# Basic intent helpers
# ---------------------------

def wants_ip(q: str) -> bool:
    s = (q or "").lower()
    if re.search(r"\bip\b", s):
        return True
    if "indirizzo ip" in s or "ip del server" in s:
        return True
    return False


def wants_contact_person(q: str) -> bool:
    """
    Detect whether the user is asking who holds a role,
    not only for email/phone details.
    """
    s = (q or "").lower().strip()

    details_only = any(k in s for k in [
        "email address", "indirizzo email",
        "phone number", "numero di telefono",
        "what is the email", "what is the phone",
        "qual è l'email", "qual e l'email",
        "qual è il numero", "qual e il numero",
    ])
    if details_only:
        return False

    if any(k in s for k in CONTACT_PERSON_HINTS):
        return True

    asks_identity = any(k in s for k in [
        "who is", "who's", "chi è", "chi e",
        "name of", "nome di", "dimmi il nome", "tell me the name",
    ])

    asks_role_holder = any(k in s for k in _ROLE_TITLE_HINTS)

    return asks_role_holder and (
        asks_identity or "dimmi" in s or "tell me" in s or "show me" in s
    )


def wants_contact(q: str) -> bool:
    s = (q or "").lower().strip()

    has_contact_word = any(k in s for k in [
        "email", "e-mail", "mail",
        "phone", "telephone", "mobile", "cell", "number",
        "telefono", "cellulare", "numero", "tel",
    ])

    has_intent = any(k in s for k in [
        "contact", "contatto", "contattare",
        "reach", "write", "scrivere",
        "call", "chiamare",
        "give me", "tell me", "show me",
        "dammi", "dimmi", "mostrami",
        "what is", "what's",
        "qual è", "qual e",
        "numero di", "indirizzo email",
    ])

    direct_pattern = re.search(
        r"(?i)\b(email|e-mail|mail|phone|telephone|telefono|numero|cellulare)\b.*\b(of|di)\b",
        s,
    ) is not None

    return has_contact_word and (has_intent or direct_pattern)


def contact_kind(q: str) -> str:
    s = (q or "").lower()

    # Must come BEFORE email/phone.
    # "Rubrica Interna" means internal directory/internal extension,
    # not the person's email.
    if any(k in s for k in [
        "rubrica interna",
        "interno",
        "interna",
        "internal number",
        "internal extension",
        "extension",
        "ext",
        "int.",
    ]):
        return "internal_number"

    if any(k in s for k in ["email", "mail", "e-mail", "indirizzo email"]):
        return "email"

    if any(k in s for k in [
        "phone", "mobile", "cell", "telephone", "tel",
        "telefono", "cellulare", "numero", "number"
    ]):
        return "phone"

    if any(k in s for k in ["contact", "contatto", "contatti"]):
        return "any"

    return "any"

# ---------------------------
# Company matching helpers
# ---------------------------

_COMPANY_LEGAL_SUFFIXES = {
    "srl",
    "spa",
    "s.p.a",
    "s.p.a.",
    "s.r.l",
    "s.r.l.",
    "inc",
    "ltd",
    "llc",
    "gmbh",
}

_COMPANY_OPTIONAL_SUFFIXES = {
    "group",
    "gruppo",
    "holding",
}


def norm_company_tokens(s: str) -> List[str]:
    """
    Return canonical tokens used to compare company names.

    Optional organizational suffixes such as "Group" are ignored so that:

        ExampleCompany
        ExampleCompany Group
        ExampleCompanyGroup
        ExampleCompanyGroup:DatiGenerali

    can be matched as the same company identity.
    """
    value = (s or "").lower()

    # Page titles commonly append a section after ":".
    value = value.split(":", 1)[0]

    # Separate common suffixes when they are concatenated to the company name.
    #
    # Example:
    #   examplecompanygroup -> examplecompany group
    value = re.sub(
        r"(?i)(?<=[a-z0-9])"
        r"(group|gruppo|holding)$",
        r" \1",
        value,
    )

    tokens = re.findall(
        r"[a-z0-9]+",
        value,
    )

    ignored = {
        "company",
        "customer",
        "client",
        "cliente",
        "azienda",
        *_COMPANY_LEGAL_SUFFIXES,
        *_COMPANY_OPTIONAL_SUFFIXES,
    }

    return [
        token
        for token in tokens
        if token not in ignored and (len(token) >= 2 or token.isdigit())
    ]


def canonical_company_key(s: str) -> str:
    """
    Compact canonical company key used for alias comparison.

    Spaces, punctuation, legal forms, and optional suffixes such as
    Group are ignored.
    """
    return "".join(norm_company_tokens(s))


def company_match_strength(hit: Dict[str, Any], company_name: Optional[str]) -> float:
    if not company_name:
        return 0.0

    raw_company = re.sub(r"\s+", " ", (company_name or "").strip())
    if not raw_company:
        return 0.0

    want = norm_company_tokens(raw_company)
    want_key = canonical_company_key(raw_company)

    if not want or not want_key:
        return 0.0

    meta = hit.get("meta") or {}
    title = (hit.get("title") or "").lower()
    text = (hit.get("text") or "")[:3000].lower()
    title_company = title.split(":", 1)[0]
    title_key = canonical_company_key(title_company)

    if title_key and title_key == want_key:
        return 1.0

    meta_company_fields = " ".join([
        str(meta.get("company") or ""),
        str(meta.get("client") or ""),
        str(meta.get("customer") or ""),
        str(meta.get("customer_user") or ""),
        str(meta.get("organization") or ""),
    ]).lower()

    company_phrase = raw_company.lower()

    if re.search(rf"(?<!\w){re.escape(company_phrase)}(?!\w)", title):
        return 1.0
    if re.search(rf"(?<!\w){re.escape(company_phrase)}(?!\w)", meta_company_fields):
        return 0.95
    if re.search(rf"(?<!\w){re.escape(company_phrase)}(?!\w)", text):
        return 0.75

    hay_tokens = set(norm_company_tokens(" ".join([title, text, meta_company_fields])))
    overlap = sum(1 for t in want if t in hay_tokens)
    if overlap == 0:
        return 0.0

    ratio = overlap / max(1, len(want))
    return 0.35 + 0.35 * ratio


def filter_hits_by_company(
    hits: List[Dict[str, Any]],
    company_name: Optional[str],
    *,
    strong_threshold: float = 0.55,
    weak_threshold: float = 0.35,
) -> List[Dict[str, Any]]:
    if not company_name:
        return hits

    scored = []
    for h in hits or []:
        score = company_match_strength(h, company_name)
        meta = h.get("meta") or {}
        meta["_company_match"] = round(score, 3)
        h["meta"] = meta
        scored.append((score, h))

    strong = [h for score, h in scored if score >= strong_threshold]
    if strong:
        return strong

    weak = [h for score, h in scored if score >= weak_threshold]
    if weak:
        return weak

    return []


def _clean_company_candidate(s: str) -> Optional[str]:
    s = (s or "").strip()
    if not s:
        return None

    s = s.strip(" '\"“”‘’()[]{}")
    s = re.sub(r"\s+", " ", s)

    toks = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+", s)
    if not toks:
        return None

    while toks and toks[-1].lower() in _COMPANY_STOP_TAIL:
        toks.pop()

    if not toks:
        return None

    out = " ".join(toks[:6]).strip(" ,;:-")
    return out or None


def _looks_like_company_candidate(s: str) -> bool:
    toks = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+", s or "")
    if not toks:
        return False

    bad = sum(1 for t in toks if t.lower() in _COMPANY_STOPWORDS)
    return bad < len(toks)


def target_company_from_query(q: str) -> Optional[str]:
    q = (q or "").strip()
    if not q:
        return None

    explicit_patterns = [
        r"(?i)\bfor\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
        r"(?i)\bper\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
        r"(?i)\bdi\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
        r"(?i)\bin\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
        r"(?i)\bcliente\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
        r"(?i)\bcustomer\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
        r"(?i)\bcompany\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
        r"(?i)\bazienda\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]+){0,5})",
    ]

    found: List[str] = []
    for pat in explicit_patterns:
        for m in re.finditer(pat, q):
            cand = _clean_company_candidate(m.group(1))
            if cand and _looks_like_company_candidate(cand):
                found.append(cand)

    if found:
        return found[-1]

    candidates = re.findall(
        r"\b([A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]*(?:\s+[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ0-9&._'/-]*){0,5})\b",
        q,
    )
    candidates = [c for c in candidates if _looks_like_company_candidate(c)]

    if candidates:
        cand = _clean_company_candidate(candidates[-1])
        if cand:
            return cand

    return None


# ---------------------------
# Person / role helpers
# ---------------------------

def _is_valid_person_name(name: str) -> bool:
    n = (name or "").strip()
    if not n:
        return False

    nl = n.lower()
    if nl in NAME_BLACKLIST:
        return False

    toks = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+", n)
    if len(toks) < 2:
        return False

    if any(t.lower() in GREETING_NAME_WORDS for t in toks):
        return False

    if any(t.lower() in GENERIC_NAME_WORDS for t in toks):
        if nl in {"main contact", "contact person", "primary contact"}:
            return False
        generic_count = sum(1 for t in toks if t.lower() in GENERIC_NAME_WORDS)
        if generic_count >= 1 and generic_count >= (len(toks) - 1):
            return False

    if sum(1 for t in toks if t.isupper()) >= 2:
        return False

    return True


def _best_role_from_window(s: str) -> str:
    """
    Return the best matching role from ROLE_HINTS.
    Prefer longer / more specific role titles.
    Do not return overly generic role words.
    """
    sl = (s or "").lower()

    matches = []
    for role in ROLE_HINTS:
        if role in _ROLE_EXTRACT_SKIP:
            continue
        if re.search(rf"(?i)\b{re.escape(role)}\b", sl):
            matches.append(role)

    if not matches:
        return ""

    matches.sort(key=len, reverse=True)
    return matches[0]


def _is_dirty_person_window(s: str) -> bool:
    sl = (s or "").lower()

    if any(w in sl for w in _BAD_PERSON_WINDOW_WORDS):
        return True

    label_hits = 0
    for lab in [
        "ruolo", "role", "nominativo", "name",
        "email", "e-mail", "telefono", "cellulare",
        "phone", "mobile",
    ]:
        if lab in sl:
            label_hits += 1

    if label_hits >= 2:
        return True

    return False


# ---------------------------
# Contact-person extraction
# ---------------------------

def extract_contact_person_candidates_from_selected(
    selected: List[Dict[str, Any]],
    query: str,
    *,
    max_candidates: int = 8,
) -> List[Dict[str, Any]]:
    """
    Returns ranked contact-person candidates:
      {"name": "...", "role": "...", "src_n": int, "evidence": "...", "strength": float}

    Safer policy:
    - prefer wiki chunks first
    - require local role evidence
    - reject dirty greeting/signature/metadata windows
    - do NOT use full-text fallback
    """
    sel = list(selected or [])

    def _source_bucket(h: Dict[str, Any]) -> str:
        src = str(h.get("source") or "").lower()
        meta = h.get("meta") or {}
        wiki = str(meta.get("wiki") or "").lower()

        joined = f"{src} {wiki}"
        if any(x in joined for x in ("mediawiki", "wiki39", "wiki2", "docscomm")):
            return "wiki"
        if any(x in joined for x in ("znuny", "otrs")):
            return "znuny"
        return "other"

    wiki = [h for h in sel if _source_bucket(h) == "wiki"]
    znuny = [h for h in sel if _source_bucket(h) == "znuny"]
    other = [h for h in sel if _source_bucket(h) == "other"]
    selected = wiki + other + znuny

    target = target_company_from_query(query)
    target_l = (target or "").lower()

    role_query_terms = {
        t.lower()
        for t in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']{3,}", query or "")
        if t.lower() in {
            "responsabile", "referente", "manager", "security",
            "administrator", "sysadmin", "helpdesk", "supporto",
            "tecnico", "it", "ciso", "cio", "cto",
        }
    }

    out: List[Dict[str, Any]] = []
    seen = set()

    for h in selected:
        text = h.get("text") or ""
        if not text:
            continue

        tl = text.lower()
        title_l = (h.get("title") or "").lower()
        if target_l and (target_l not in tl[:1500]) and (target_l not in title_l):
            continue

        try:
            src_n = int((h.get("meta") or {}).get("_ctx_n") or 0) or 1
        except Exception:
            src_n = 1

        try:
            rr = float(h.get("rerank_score") or 0.0)
        except Exception:
            rr = 0.0
        try:
            dense = float(h.get("score") or 0.0)
        except Exception:
            dense = 0.0
        try:
            lex = float((h.get("meta") or {}).get("_lex") or 0.0) * 0.02
        except Exception:
            lex = 0.0

        base_strength = max(rr, dense, lex)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        for idx, ln in enumerate(lines):
            m = NAME_RE.search(ln)
            if not m:
                continue

            cand = m.group(1).strip()
            cand = re.sub(
                r"^(buongiorno|buonasera|ciao|salve|hello|hi|hey)\s+",
                "",
                cand,
                flags=re.I,
            ).strip()

            if not _is_valid_person_name(cand):
                continue

            key = (cand.lower(), src_n)
            if key in seen:
                continue

            window_lines = lines[max(0, idx - 1): min(len(lines), idx + 2)]
            window_text = " ".join(window_lines)
            window_l = window_text.lower()

            if _is_dirty_person_window(window_text):
                continue

            role = _best_role_from_window(window_text)
            if not role:
                continue

            role_overlap = sum(1 for t in role_query_terms if t in window_l)

            strength = base_strength + 0.10
            if role_overlap:
                strength += min(0.12, 0.03 * role_overlap)

            seen.add(key)
            out.append({
                "name": cand,
                "role": role,
                "src_n": src_n,
                "evidence": window_text[:220],
                "strength": float(strength),
            })

    out.sort(key=lambda x: x["strength"], reverse=True)
    return out[:max_candidates]


def extract_contact_person_from_selected(
    selected: List[Dict[str, Any]],
    query: str,
) -> Optional[Dict[str, Any]]:
    cands = extract_contact_person_candidates_from_selected(selected, query, max_candidates=1)
    return cands[0] if cands else None


# ---------------------------
# Exact contact extraction
# ---------------------------


def extract_contacts_from_selected(selected: List[Dict[str, Any]], q: str) -> List[Dict[str, Any]]:
    """
    Returns contact detail candidates:
      {"type":"phone|email","value":"...","src_n":i,"person":"..."}

    Uses:
      - optional person matching from the query
      - phone/email regex extraction
      - nearby-name heuristics
      - stable src_n citation index
    """
    kind = contact_kind(q)

    # Extract the requested person explicitly from Rubrica queries.
    #
    # Example:
    #   "dimmi la Rubrica Interna di Mario Rossi di Company Srl"
    #                     person --------^
    rubrica_person_match = re.search(
        r"(?i)\brubrica\s+interna\s+di\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ'’\-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+){1,3}?)"
        r"(?:\s+di\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&._'’/\- ]+?)?"
        r"(?:[?.!,;]|$)",
        q or "",
    )

    if rubrica_person_match:
        raw_person = re.sub(
            r"\s+",
            " ",
            rubrica_person_match.group(1),
        ).strip(" ,.;:-")

        raw_name_tokens = re.findall(
            r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-]{2,}",
            raw_person,
        )

        name_toks = [
            token.lower()
            for token in raw_name_tokens
            if token.lower() not in {
                "il", "lo", "la", "i", "gli", "le",
                "the", "rubrica", "interna", "interno",
                "di", "del", "della", "dei",
            }
        ]

        person = raw_person if len(name_toks) >= 2 else ""

        if len(name_toks) < 2:
            name_toks = []

    else:
        contact_query = q or ""

        # Remove Italian and English honorifics before extracting the name.
        contact_query = re.sub(
            r"(?ix)\b(?:"
            r"sig\.?\s*ra\.?|"
            r"sig\.?\s*r\.?|"
            r"signora|signor|"
            r"mr\.?|mrs\.?|ms\.?"
            r")\s*",
            "",
            contact_query,
        )

        person = ""
        name_toks = []

        # Handle questions requesting more than one contact field.
        #
        # Examples:
        #   "email and phone number of Mario Rossi"
        #   "phone number and email of Mario Rossi"
        #   "email e numero di telefono di Mario Rossi"
        #   "numero di cellulare e email di Mario Rossi"
        combined_person_match = re.search(
            r"(?ix)"
            r"\b(?:"
            r"email(?:\s+address)?\s+(?:and|e)\s+"
            r"(?:phone|telephone|mobile|cell)(?:\s+number)?"
            r"|"
            r"(?:phone|telephone|mobile|cell)(?:\s+number)?\s+(?:and|e)\s+"
            r"email(?:\s+address)?"
            r"|"
            r"email\s+e\s+(?:numero\s+di\s+)?(?:telefono|cellulare)"
            r"|"
            r"(?:numero\s+di\s+)?(?:telefono|cellulare)\s+e\s+email"
            r")"
            r"\s+(?:of|di|for|per)?\s*"
            r"([A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+"
            r"(?:\s+[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+){1,3})",
            contact_query,
        )

        if combined_person_match:
            person = combined_person_match.group(1).strip(" ,.;:-")

        else:
            # Handle questions requesting one contact field.
            person_match = re.search(
                r"(?ix)"
                r"\b(?:"
                r"numero\s+interno|"
                r"rubrica\s+interna|"
                r"internal\s+(?:number|extension)|"
                r"email\s+address|"
                r"e-mail\s+address|"
                r"phone\s+number|"
                r"telephone\s+number|"
                r"mobile\s+number|"
                r"cell\s+number|"
                r"numero\s+di\s+telefono|"
                r"numero\s+telefonico|"
                r"numero\s+di\s+cellulare|"
                r"email|e-mail|mail|"
                r"phone|telephone|mobile|cell|"
                r"telefono|cellulare|numero|"
                r"interno|rubrica|extension|ext\.?"
                r")\b"
                r"\s+(?:of|di|for|per)?\s*"
                r"([A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+"
                r"(?:\s+[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+){1,3})",
                contact_query,
            )

            if person_match:
                person = person_match.group(1).strip(" ,.;:-")

        if person:
            # Remove a trailing company or role clause.
            #
            # Examples:
            #   "Mario Rossi di Company Srl" -> "Mario Rossi"
            #   "ISD Support of Company"     -> "ISD Support"
            person = re.split(
                r"(?i)\s+(?:of|from|at|for|di|del|della|per|presso)\s+",
                person,
                maxsplit=1,
            )[0].strip(" ,.;:-")

            name_toks = [
                token.lower()
                for token in re.findall(
                    r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-]{2,}",
                    person,
                )
                if token.lower() not in _CONTACT_STOPWORDS
            ]

            if len(name_toks) < 2:
                person = ""
                name_toks = []
    logger.warning(
        "[contact-debug] kind=%r person=%r name_toks=%s query=%r",
        kind,
        person,
        name_toks,
        (q or "")[:200],
    )   


    def _matches_person(text: str) -> bool:
        if not name_toks:
            return True
        tl = (text or "").lower()
        if len(name_toks) >= 2:
            return all(t in tl for t in name_toks)
        return name_toks[0] in tl

    found: List[Dict[str, Any]] = []
    seen = set()

    for i, h in enumerate(selected or [], start=1):
        meta = h.get("meta") or {}
        src_n = int(meta.get("_ctx_n") or i)
        text = h.get("text") or ""
        if not text:
            continue

        doc_person = ""
        if not person:
            head = text[:250]
            head_l = head.lower()
            contactish_head = any(k in head_l for k in [
                "tel", "telefono", "phone", "mobile", "cell",
                "email", "e-mail", "mail", "contatt", "contatto",
                "interno", "ext", "extension",
            ])
            if contactish_head:
                mname = NAME_RE.search(head)
                if mname:
                    cand_name = mname.group(1).strip()
                    if _is_valid_person_name(cand_name):
                        doc_person = cand_name

        if not _matches_person(text):
            continue

        # For person-specific contact questions, restrict extraction to the
        # table row or local segment containing that person.
        #
        # MediaWiki tables are commonly rendered as:
        #   Person A: Nome=..., Interno=1234 | Person B: Nome=..., Interno=5678
        #
        # Scanning the complete chunk would incorrectly return every person's
        # number once the requested name appears anywhere in the table.
        scan_text = text

        if name_toks:
            person_pattern = r"\s+".join(
                re.escape(token)
                for token in name_toks
            )

            person_occurrences = list(
                re.finditer(
                    rf"(?i)\b{person_pattern}\b",
                    text,
                )
            )

            if not person_occurrences:
                continue

            best_scan_text = None
            best_contact_distance = None

            for occurrence in person_occurrences:
                candidate_text = text[
                    occurrence.start():
                    min(len(text), occurrence.end() + 350)
                ]

                if kind == "email":
                    normalized_candidate = _normalize_email_spacing(candidate_text)
                    contact_match = EMAIL_RE.search(normalized_candidate)

                elif kind == "internal_number":
                    # First accept explicitly labelled internal numbers:
                    #   Interno: 3700
                    #   Numero interno = 3700
                    contact_match = re.search(
                        r"(?ix)"
                        r"\b(?:"
                        r"rubrica(?:\s+interna)?|"
                        r"numero\s+interno|"
                        r"interno|"
                        r"internal\s+(?:number|extension)|"
                        r"extension|"
                        r"ext\.?"
                        r")\b"
                        r"\s*(?:[:=|\-]\s*)?"
                        r"(\d{3,6})\b",
                        candidate_text,
                    )

                    # MediaWiki key-value tables may be flattened without a field label:
                    #   Mario Rossi | = 3700 |
                    #
                    # Because candidate_text starts exactly at the requested person's
                    # occurrence, allow the first nearby 3–6 digit value after that name.
                    if contact_match is None:
                        contact_match = re.search(
                            r"(?ix)"
                            r"^[A-Za-zÀ-ÖØ-öø-ÿ'’\-\s]+?"
                            r"\s*(?:\||:|=|\-)*\s*"
                            r"(\d{3,6})\b",
                            candidate_text,
                        )

                elif kind == "phone":
                    contact_match = PHONE_RE.search(candidate_text)

                else:
                    normalized_candidate = _normalize_email_spacing(candidate_text)
                    contact_match = (
                        EMAIL_RE.search(normalized_candidate)
                        or PHONE_RE.search(candidate_text)
                    )

                if not contact_match:
                    continue

                distance = contact_match.start()

                if best_contact_distance is None or distance < best_contact_distance:
                    best_contact_distance = distance
                    best_scan_text = candidate_text

            if best_scan_text is None:
                continue

            scan_text = best_scan_text


            logger.warning(
                "[contact-debug] person_local_window person=%r "
                "src_n=%s contact_distance=%s scan_preview=%r",
                person,
                src_n,
                best_contact_distance,
                scan_text[:500],
            )

        if kind in ("phone", "internal_number", "any"):
            ql = (q or "").lower()
            wants_internal = any(k in ql for k in [
                "rubrica interna",
                "rubrica",
                "interno",
                "int.",
                "ext",
                "extension",
                "internal",
            ])

            if kind == "internal_number":
                # Require an explicit field label. This prevents unrelated
                # 3–6 digit values such as IDs, years, or other table values
                # from being interpreted as an internal extension.
                internal_matches = list(re.finditer(
                    r"(?ix)"
                    r"\b(?:"
                    r"rubrica(?:\s+interna)?|"
                    r"numero\s+interno|"
                    r"interno|"
                    r"internal\s+(?:number|extension)|"
                    r"extension|"
                    r"ext\.?"
                    r")\b"
                    r"\s*(?:[:=-]\s*)?"
                    r"(\d{3,6})\b",
                    scan_text,
                ))

                for m in internal_matches:
                    digits = m.group(1)

                    key = ("internal_number", digits)
                    if key in seen:
                        continue

                    seen.add(key)
                    found.append({
                        "type": "internal_number",
                        "value": digits,
                        "src_n": src_n,
                        "person": person or doc_person,
                    })
                
                # The normalized Rubrica table may be flattened like:
                #   Mario Rossi 2420 Luigi Bianchi 2430
                #
                # Match the requested person's full name and capture only
                # the first 3–6 digit number immediately following that name.
                if not any(
                    c.get("type") == "internal_number"
                    and c.get("src_n") == src_n
                    for c in found
                ) and name_toks:

                    person_pattern = r"\s+".join(
                        re.escape(token)
                        for token in name_toks
                    )

                    person_number_match = re.search(
                        rf"(?i)"
                        rf"\b{person_pattern}\b"
                        rf"\s*[:=|,;\-]?\s*"
                        rf"(\d{{3,6}})\b",
                        scan_text,
                    )

                    if person_number_match:
                        digits = person_number_match.group(1)
                        key = ("internal_number", digits)

                        if key not in seen:
                            seen.add(key)
                            found.append({
                                "type": "internal_number",
                                "value": digits,
                                "src_n": src_n,
                                "person": person or doc_person,
                            })

            else:
                for m in PHONE_RE.finditer(scan_text):
                    raw = (m.group(0) or "").strip()
                    phone = re.sub(r"\s+", " ", raw)
                    digits = re.sub(r"\D", "", phone)

                    if not 9 <= len(digits) <= 15:
                        continue

                    key = ("phone", digits)
                    if key in seen:
                        continue

                    seen.add(key)
                    found.append({
                        "type": "phone",
                        "value": phone,
                        "src_n": src_n,
                        "person": person or doc_person,
                    })

        if kind in ("email", "any"):
            # Use only the person-specific row/local segment selected above.
            # Searching the complete chunk could return another person's email.
            email_scan_text = _normalize_email_spacing(scan_text)

            for m in EMAIL_RE.finditer(email_scan_text):
                em = m.group(0).strip()
                key = ("email", em.lower())

                if key in seen:
                    continue

                span0, span1 = m.span()

                window = email_scan_text[
                    max(0, span0 - 120):
                    min(len(email_scan_text), span1 + 120)
                ]

                line_start = email_scan_text.rfind("\n", 0, span0) + 1
                line_end = email_scan_text.find("\n", span1)

                if line_end == -1:
                    line_end = len(email_scan_text)

                line = email_scan_text[line_start:line_end]

                near_name = ""
                mname = NAME_RE.search(line) or NAME_RE.search(window)

                if mname:
                    cand_name = mname.group(1).strip()

                    if _is_valid_person_name(cand_name):
                        near_name = cand_name

                resolved_person = person or near_name or doc_person

                logger.warning(
                    "[contact-debug] email_found=%r resolved_person=%r "
                    "src_n=%s scan_preview=%r",
                    em,
                    resolved_person,
                    src_n,
                    email_scan_text[:500],
                )

                seen.add(key)
                found.append({
                    "type": "email",
                    "value": em,
                    "src_n": src_n,
                    "person": resolved_person,

                    # scan_text begins at the requested person's name.
                    # A smaller value means the email is more directly associated
                    # with that person or role.
                    "contact_distance": span0,
                })
    if kind == "internal_number":
        return [
            c for c in found
            if c["type"] == "internal_number"
        ][:1]
    if kind == "phone":
        return [c for c in found if c["type"] == "phone"][:1]
    if kind == "email":
        email_contacts = [
            c for c in found
            if c["type"] == "email"
        ]

        email_contacts.sort(
            key=lambda c: int(
                c.get("contact_distance", 999999)
            )
        )

        return email_contacts[:1]
    return found[:3]