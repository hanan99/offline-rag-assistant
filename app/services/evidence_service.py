# app/services/evidence_service.py
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("rag.usage")


# ---------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------

@dataclass
class EvidenceResult:
    intent: str
    field: str
    value: str
    citation_n: int
    title: str
    source: str
    person: str = ""
    role: str = ""
    company: str = ""
    evidence_text: str = ""
    confidence: str = "high"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "field": self.field,
            "value": self.value,
            "citation_n": self.citation_n,
            "title": self.title,
            "source": self.source,
            "person": self.person,
            "role": self.role,
            "company": self.company,
            "evidence_text": self.evidence_text,
            "confidence": self.confidence,
        }

@dataclass
class EvidenceListResult:
    intent: str
    field: str
    items: List[Dict[str, Any]]
    company: str = ""
    confidence: str = "high"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "field": self.field,
            "items": self.items,
            "company": self.company,
            "confidence": self.confidence,
        }

# ---------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------

def _clean_space(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9à-öø-ÿ]+", "", (s or "").lower())


def _norm_words(s: str) -> List[str]:
    return re.findall(r"[a-z0-9à-öø-ÿ]+", (s or "").lower())


def _hit_text(hit: Dict[str, Any]) -> str:
    return str(
        hit.get("text")
        or hit.get("snippet")
        or hit.get("content")
        or ""
    )


def _hit_title(hit: Dict[str, Any]) -> str:
    return str(hit.get("title") or "")


def _hit_source(hit: Dict[str, Any]) -> str:
    return str(hit.get("source") or "")


def _hit_citation_n(hit: Dict[str, Any], fallback: int) -> int:
    meta = hit.get("meta") or {}
    try:
        return int(meta.get("_ctx_n") or fallback)
    except Exception:
        return fallback


def _looks_empty_value(v: str) -> bool:
    return _clean_space(v).lower() in {"", "-", "—", "n/a", "na", "none", "null"}


def _looks_like_human_name(value: str) -> bool:
    """
    Conservative validation for person fields extracted from structured tables.

    Accept examples:
        Mario Rossi
        Anna Maria Bianchi
        Jean-Pierre Dupont

    Reject examples:
        Applied To, Steering, Private Apps
        All Users (Netskope User)
        Steering_Config_All_Users
        Role=Administrator
    """
    value = _clean_space(value)

    if not value:
        return False

    # Structured/configuration delimiters are strong evidence that this is not
    # a person's name.
    if re.search(r"[|=,:;()[\]{}_/\\]", value):
        return False

    words = re.findall(
        r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+",
        value,
    )

    # Enterprise contact names should normally contain first name + surname.
    if not 2 <= len(words) <= 5:
        return False

    # Ensure the complete value contains only name-like words and whitespace.
    reconstructed = " ".join(words)
    normalized_value = re.sub(r"\s+", " ", value).strip()

    if reconstructed.lower() != normalized_value.lower():
        return False

    technical_words = {
        "applied", "steering", "private", "apps", "ports",
        "users", "traffic", "config", "configuration",
        "account", "local", "saml", "enabled", "disabled",
        "status", "role", "policy", "group",
    }

    if any(word.lower() in technical_words for word in words):
        return False

    return True


def _is_title_only_value(value: str) -> bool:
    v = _clean_space(value)
    vl = v.lower()

    if not v:
        return True

    if vl.startswith("title:"):
        return True

    # Reject weak answers like only:
    # "Rubrica Interna Company Srl"
    if "rubrica interna" in vl and len(v.split()) <= 8:
        return True

    return False


def _source_bucket(hit: Dict[str, Any]) -> str:
    source = str(hit.get("source") or "").lower()
    meta = hit.get("meta") or {}

    joined = " ".join([
        source,
        str(meta.get("source") or "").lower(),
        str(meta.get("wiki") or "").lower(),
        str(meta.get("meta_source") or "").lower(),
    ])

    if any(x in joined for x in ("mediawiki", "wiki39", "wiki2", "docscomm")):
        return "mediawiki"
    if any(x in joined for x in ("znuny", "otrs")):
        return "znuny"
    return "other"


# ---------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------

def detect_structured_intent(query: str) -> Dict[str, Any]:
    q = query or ""
    ql = q.lower()

    wants_rubrica = bool(re.search(
        r"(?i)\b("
        r"rubrica|rubriche|rubrica\s+interna|"
        r"numero\s+interno|interno\s+di|"
        r"internal\s+directory|internal\s+number|internal\s+extension|extension"
        r")\b",
        q,
    ))

    wants_email = bool(re.search(
        r"(?i)\b(email|e-mail|mail|indirizzo\s+email|posta)\b",
        q,
    ))

    wants_phone = bool(re.search(
        r"(?i)\b(phone|telephone|telefono|cellulare|mobile|numero)\b",
        q,
    ))
  
    wants_role_list = bool(re.search(
        r"(?i)\b("
        r"chi\s+sono\s+(?:i|gli|le)\s+"
            r"(?:tecnici|referenti|responsabili|contatti)|"
        r"quali\s+sono\s+(?:i|gli|le)\s+"
            r"(?:tecnici|referenti|responsabili|contatti)|"
        r"elenca(?:mi)?\s+(?:i|gli|le)\s+"
            r"(?:tecnici|referenti|responsabili|contatti)|"
        r"who\s+are\s+the\s+"
            r"(?:technicians|contacts|responsible\s+people)|"
        r"list\s+the\s+"
            r"(?:technicians|contacts|responsible\s+people)"
        r")\b",
        q,
    ))

    wants_person = bool(re.search(
        r"(?i)\b("
        r"who\s+is|"
        r"chi\s+è|chi\s+e|"
        r"responsabile|referente|contatto|"
        r"contact\s+person|responsible\s+person|"
        r"it\s+person|responsabile\s+it|manager\s+it"
        r")\b",
        q,
    ))

    wants_ip = bool(re.search(
        r"(?i)\b(ip|indirizzo\s+ip|ip\s+address)\b",
        q,
    ))

    # Important:
    # Rubrica must win before generic phone/email, because the same row can
    # contain email + telephone + mobile. The user asked for the internal
    # directory entry / internal number, not necessarily email.
    if wants_rubrica:
        intent = "RUBRICA_LOOKUP"
        field = "rubrica"
    elif wants_role_list:
        intent = "ROLE_LIST_LOOKUP"
        field = "people"
    elif wants_email:
        intent = "EMAIL_LOOKUP"
        field = "email"
    elif wants_phone:
        intent = "PHONE_LOOKUP"
        field = "phone"
    elif wants_person:
        intent = "ROLE_LOOKUP"
        field = "person"
    elif wants_ip:
        intent = "IP_LOOKUP"
        field = "ip"
    else:
        intent = "GENERAL_QA"
        field = ""

    return {
        "intent": intent,
        "field": field,
        "wants_email": wants_email,
        "wants_phone": wants_phone,
        "wants_person": wants_person,
        "wants_role_list": wants_role_list,
        "wants_rubrica": wants_rubrica,
        "wants_ip": wants_ip,
    }


def _requested_role_family(query: str) -> str:
    q = query or ""

    if re.search(
        r"(?i)\b(tecnici|tecnico|technicians?|technical\s+staff)\b",
        q,
    ):
        return "technician"

    if re.search(
        r"(?i)\b(referenti|referente|contacts?|contact\s+people)\b",
        q,
    ):
        return "contact"

    if re.search(
        r"(?i)\b(responsabili|responsabile|responsible\s+people|managers?)\b",
        q,
    ):
        return "responsible"

    return ""


def _role_matches_family(role: str, family: str) -> bool:
    role_text = " ".join(_norm_words(role))

    if not role_text or not family:
        return False

    if family == "technician":
        return bool(re.search(
            r"\b("
            r"tecnico|tecnica|tecnici|"
            r"technician|technical|"
            r"help\s+desk|support"
            r")\b",
            role_text,
        ))

    if family == "contact":
        return bool(re.search(
            r"\b("
            r"referente|contatto|contact"
            r")\b",
            role_text,
        ))

    if family == "responsible":
        return bool(re.search(
            r"\b("
            r"responsabile|responsible|manager|owner"
            r")\b",
            role_text,
        ))

    return False

# ---------------------------------------------------------------------
# Entity extraction from query
# ---------------------------------------------------------------------

def _is_companyish_or_roleish(s: str) -> bool:
    sl = (s or "").lower().strip()

    bad_exact = {
        "responsabile it",
        "manager it",
        "it person",
        "contact person",
        "responsible person",
        "contatto principale",
        "main contact",
        "email address",
        "indirizzo email",
        "rubrica interna",
    }

    if sl in bad_exact:
        return True

    if re.search(
        r"(?i)\b(email|telefono|phone|rubrica|contact information|indirizzo|numero|interno)\b",
        sl,
    ):
        return True

    return False


def extract_role_hint(query: str) -> str:
    q = query or ""

    role_patterns = [
        (r"(?i)\bresponsabile\s+it\b", "Responsabile IT"),
        (r"(?i)\bmanager\s+it\b", "Manager IT"),
        (r"(?i)\bit\s+manager\b", "IT Manager"),
        (r"(?i)\bit\s+person\b", "IT"),
        (r"(?i)\bcontatto\s+principale\b", "Contatto principale"),
        (r"(?i)\bmain\s+contact\b", "Main contact"),
        (r"(?i)\bcontact\s+person\b", "Contact person"),
        (r"(?i)\breferente\b", "Referente"),
        (r"(?i)\bresponsabile\b", "Responsabile"),
    ]

    for pattern, label in role_patterns:
        if re.search(pattern, q):
            return label

    return ""


def extract_person_hint(query: str) -> str:
    q = _clean_space(query)

    patterns = [
        # dimmi il Rubrica Interna di Mario Rossi di Company
        r"(?i)\brubrica\s+interna\s+di\s+(?:sig\.?\s*)?(.+?)\s+di\s+.+$",

        # dimmi il numero interno di Mario Rossi di Company
        r"(?i)\b(?:numero\s+interno|interno)\s+di\s+(?:sig\.?\s*)?(.+?)\s+di\s+.+$",

        # email address of Mario Rossi, Responsabile...
        r"(?i)\b(?:email|e-mail|mail|phone|telefono|numero|indirizzo\s+email).*?\b(?:of|di)\s+(?:sig\.?\s*)?(.+?)(?=,|\s+responsabile|\s+referente|\s+contatto|\s+di\s+|\s+at\s+|\?|$)",

        # of / di Sig. Mario Rossi
        r"(?i)\b(?:of|di)\s+(?:sig\.?\s*)?([A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+(?:\s+[A-ZÀ-ÖØ-Ý][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+){1,4})",
    ]

    for pattern in patterns:
        m = re.search(pattern, q)
        if not m:
            continue

        person = _clean_space(m.group(1)).strip(" ,.:;?")

        person = re.sub(
            r"(?i)\s+(responsabile|referente|contatto|contact|manager|it)\b.*$",
            "",
            person,
        ).strip(" ,.:;?")

        if person and not _is_companyish_or_roleish(person):
            return person

    return ""


def extract_company_hint_light(query: str) -> str:
    q = _clean_space(query)

    patterns = [
        # Prefer final "di Company" after person.
        r"(?i)\brubrica\s+interna\s+di\s+.+?\s+di\s+([A-Z0-9À-ÖØ-Ý][A-Za-z0-9À-ÖØ-öø-ÿ&.'’ -]{2,80})(?:\.|\?|$)",
        r"(?i)\b(?:numero\s+interno|interno)\s+di\s+.+?\s+di\s+([A-Z0-9À-ÖØ-Ý][A-Za-z0-9À-ÖØ-öø-ÿ&.'’ -]{2,80})(?:\.|\?|$)",

        r"(?i)\b(?:at|in|for|presso|per|di)\s+([A-Z0-9À-ÖØ-Ý][A-Za-z0-9À-ÖØ-öø-ÿ&.'’ -]{2,80})(?:\.|\?|$)",
        r"(?i)\bcompany\s+([A-Z0-9À-ÖØ-Ý][A-Za-z0-9À-ÖØ-öø-ÿ&.'’ -]{2,80})(?:\.|\?|$)",
        r"(?i)\bazienda\s+([A-Z0-9À-ÖØ-Ý][A-Za-z0-9À-ÖØ-öø-ÿ&.'’ -]{2,80})(?:\.|\?|$)",
    ]

    for pattern in patterns:
        m = re.search(pattern, q)
        if not m:
            continue

        company = _clean_space(m.group(1)).strip(" ,.:;?")
        if company and not _is_companyish_or_roleish(company):
            return company

    return ""


# ---------------------------------------------------------------------
# Table parsing
# ---------------------------------------------------------------------

_FIELD_ALIASES = {
    "person": [
        "Nominativo",
        "Nominative",
        "Nome",
        "Name",
        "Persona",
        "Person",
    ],
    "role": [
        "Ruolo",
        "Role",
        "Mansione",
        "Funzione",
        "Responsabilità",
        "Responsabilita",
    ],
    "email": [
        "E-Mail",
        "Email",
        "Mail",
        "E mail",
    ],
    "phone": [
        "Telefono",
        "Telephone",
        "Phone",
        "Tel",
    ],
    "mobile": [
        "Cellulare",
        "Mobile",
        "Cell",
    ],
    "internal": [
        "Interno",
        "Int",
        "Int.",
        "Extension",
        "Internal",
        "Numero interno",
        "Rubrica Interna",
    ],
    "info": [
        "Info",
        "Note",
        "Notes",
        "Descrizione",
        "Description",
    ],
}


def _all_field_aliases() -> List[str]:
    out: List[str] = []
    for vals in _FIELD_ALIASES.values():
        out.extend(vals)
    return sorted(set(out), key=len, reverse=True)


def _split_table_rows(text: str) -> List[str]:
    t = text or ""
    t = t.replace("\xa0", " ")

    rows: List[str] = []

    # Best case:
    # TABLE: {(Nominativo: Mario Rossi), (E-Mail: ...), (Telefono: ...)}
    brace_rows = re.findall(r"\{([^{}]+)\}", t, flags=re.S)
    for r in brace_rows:
        r = _clean_space(r)
        if r:
            rows.append(r)

    if rows:
        return rows

    # Fallback: line-by-line.
    #
    # Some normalized MediaWiki tables are stored on one physical line:
    #
    #   Record A: RUOLO=..., NOMINATIVO=...
    #   | Record B: RUOLO=..., NOMINATIVO=...
    #
    # Split only when "|" is followed by a new record label and then a known
    # structured field. This avoids splitting ordinary pipe-delimited values
    # such as addresses, cities, phone numbers, or table columns.
    record_boundary = re.compile(
        r"""
        \s+\|\s+
        (?=
            [^|:\n]{1,120}
            \s*:\s*
            (?:
                ruolo|role|mansione|funzione|
                nominativo|nominative|nome|name|persona|person
            )
            \s*[:=]
        )
        """,
        flags=re.IGNORECASE | re.VERBOSE,
    )

    for line in t.splitlines():
        line = _clean_space(line)
        if not line:
            continue

        logical_rows = record_boundary.split(line)

        for logical_row in logical_rows:
            logical_row = _clean_space(logical_row).strip(" |")
            if logical_row:
                rows.append(logical_row)

    return rows


def _extract_field(row: str, aliases: List[str]) -> str:
    if not row:
        return ""

    alias_alt = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    all_alias_alt = "|".join(re.escape(a) for a in _all_field_aliases())

    m = re.search(
        rf"(?is)"
        rf"\b(?:{alias_alt})\s*[:=]\s*"
        rf"(.+?)"
        rf"(?="
            rf"\s*(?:,|\||;)?\s*"
            rf"\(?\b(?:{all_alias_alt})\s*[:=]"
            rf"|$"
        rf")",
        row,
    )

    if not m:
        return ""

    value = _clean_space(m.group(1))
    value = value.strip(" ,;(){}[]")
    return value


def _loose_email_candidates(s: str) -> List[str]:
    t = s or ""
    t = re.sub(r"[<>]", "", t)
    t = re.sub(r"[\r\n\t]+", " ", t)

    # tolerate accidental spacing:
    # name @ domain . com
    t = re.sub(r"\s*@\s*", "@", t)
    t = re.sub(r"\s*\.\s*", ".", t)

    vals = []
    for m in re.finditer(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", t):
        vals.append(m.group(0).lower().strip(" .,:;()[]{}"))

    out = []
    seen = set()
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)

    return out


def _loose_phone_candidates(s: str) -> List[str]:
    vals = []

    for m in re.finditer(r"(?<!\d)(?:\+?\d[\d\s()./-]{6,}\d)", s or ""):
        raw = _clean_space(m.group(0))
        digits = re.sub(r"\D", "", raw)

        if len(digits) < 7:
            continue

        vals.append(raw)

    out = []
    seen = set()
    for v in vals:
        key = re.sub(r"\D", "", v)
        if key not in seen:
            seen.add(key)
            out.append(v)

    return out


def _loose_internal_candidates(s: str) -> List[str]:
    """
    Internal directory numbers are often short, so they need contextual labels.
    Accept 2-6 digit values only when near Interno/Int/Extension-like words.
    """
    text = s or ""
    vals: List[str] = []

    patterns = [
        r"(?i)\b(?:interno|int\.?|extension|internal|numero\s+interno)\s*[:\-]?\s*(\d{2,6})\b",
        r"(?i)\b(\d{2,6})\s*(?:interno|int\.?|extension)\b",
    ]

    for p in patterns:
        for m in re.finditer(p, text):
            vals.append(m.group(1))

    out = []
    seen = set()
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)

    return out


def _parse_people_rows_from_hit(hit: Dict[str, Any], fallback_n: int) -> List[Dict[str, Any]]:
    title = _hit_title(hit)
    source = _hit_source(hit)
    text = _hit_text(hit)
    citation_n = _hit_citation_n(hit, fallback_n)

    rows = _split_table_rows(text)
    parsed: List[Dict[str, Any]] = []

    for row in rows:
        person = _extract_field(row, _FIELD_ALIASES["person"])
        role = _extract_field(row, _FIELD_ALIASES["role"])
        email = _extract_field(row, _FIELD_ALIASES["email"])
        phone = _extract_field(row, _FIELD_ALIASES["phone"])
        mobile = _extract_field(row, _FIELD_ALIASES["mobile"])
        internal = _extract_field(row, _FIELD_ALIASES["internal"])
        info = _extract_field(row, _FIELD_ALIASES["info"])

        if not email:
            emails = _loose_email_candidates(row)
            email = emails[0] if emails else ""

        if not phone:
            phones = _loose_phone_candidates(row)
            phone = phones[0] if phones else ""

        if not internal:
            internals = _loose_internal_candidates(row)
            internal = internals[0] if internals else ""

        # Accept a row only if it has useful structured data.
        if not person and not email and not phone and not mobile and not internal:
            continue

        parsed.append({
            "title": title,
            "source": source,
            "citation_n": citation_n,
            "row": _clean_space(row),
            "person": _clean_space(person),
            "role": _clean_space(role),
            "email": _clean_space(email),
            "phone": _clean_space(phone),
            "mobile": _clean_space(mobile),
            "internal": _clean_space(internal),
            "info": _clean_space(info),
            "hit": hit,
        })

    return parsed


def _extract_people_rows(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # Prefer MediaWiki rows for structured company facts.
    sorted_hits = sorted(
        list(hits or []),
        key=lambda h: 0 if _source_bucket(h) == "mediawiki" else 1,
    )

    for idx, hit in enumerate(sorted_hits, start=1):
        rows.extend(_parse_people_rows_from_hit(hit, idx))

    return rows


# ---------------------------------------------------------------------
# Matching and scoring
# ---------------------------------------------------------------------

def _person_match_score(row_person: str, person_hint: str, row_text: str = "") -> float:
    if not person_hint:
        return 0.0

    pn = _norm_key(person_hint)
    rn = _norm_key(row_person)
    tx = _norm_key(row_text)

    if not pn:
        return 0.0

    if rn and pn == rn:
        return 1.0

    if rn and (pn in rn or rn in pn):
        return 0.85

    p_words = set(_norm_words(person_hint))
    r_words = set(_norm_words(row_person)) or set(_norm_words(row_text))

    if not p_words or not r_words:
        return 0.0

    overlap = len(p_words & r_words) / max(1, len(p_words))

    if overlap >= 0.8:
        return 0.75
    if overlap >= 0.5:
        return 0.45

    if pn in tx:
        return 0.7

    return 0.0


def _role_match_score(row_role: str, role_hint: str, row_text: str = "") -> float:
    if not role_hint:
        return 0.0

    role_q = " ".join(_norm_words(role_hint))
    hay = " ".join(_norm_words(f"{row_role} {row_text}"))

    if not role_q or not hay:
        return 0.0

    if role_q in hay:
        return 1.0

    if "it" in role_q:
        if re.search(r"\b(it|ict|informatic|informatica)\b", hay):
            return 0.9

    if "responsabile" in role_q or "responsible" in role_q:
        if re.search(r"\b(responsabile|responsible|owner|manager)\b", hay):
            return 0.7

    if "contatto" in role_q or "contact" in role_q:
        if re.search(r"\b(contatto|contact|referente|main)\b", hay):
            return 0.7

    return 0.0


def _title_company_score(title: str, company_hint: str) -> float:
    if not company_hint:
        return 0.0

    tn = _norm_key(title)
    cn = _norm_key(company_hint)

    if not cn:
        return 0.0

    if cn in tn:
        return 1.0

    c_words = set(_norm_words(company_hint))
    t_words = set(_norm_words(title))

    if not c_words:
        return 0.0

    overlap = len(c_words & t_words) / max(1, len(c_words))
    return min(1.0, overlap)


def _row_score(
    row: Dict[str, Any],
    *,
    person_hint: str,
    role_hint: str,
    company_hint: str,
    requested_field: str,
) -> float:
    row_text = row.get("row") or ""
    title = row.get("title") or ""

    score = 0.0

    score += 3.0 * _person_match_score(row.get("person") or "", person_hint, row_text)
    score += 2.0 * _role_match_score(row.get("role") or "", role_hint, row_text)
    score += 1.0 * _title_company_score(title, company_hint)

    if requested_field == "email" and not _looks_empty_value(row.get("email") or ""):
        score += 1.5

    if requested_field == "phone":
        if not _looks_empty_value(row.get("mobile") or ""):
            score += 1.2
        if not _looks_empty_value(row.get("phone") or ""):
            score += 1.0
        if not _looks_empty_value(row.get("internal") or ""):
            score += 0.4

    if requested_field == "rubrica":
        if not _looks_empty_value(row.get("internal") or ""):
            score += 2.0
        if not _looks_empty_value(row.get("phone") or ""):
            score += 0.8
        if not _looks_empty_value(row.get("mobile") or ""):
            score += 0.8
        if not _looks_empty_value(row.get("email") or ""):
            score += 0.2

    if requested_field == "person":
        person_value = row.get("person") or ""
        role_value = row.get("role") or ""

        if _looks_like_human_name(person_value):
            score += 1.0

            # A person associated with an explicit enterprise role is much more
            # reliable than an arbitrary field named "Person" in a technical table.
            if not _looks_empty_value(role_value):
                score += 1.5

    return score


# ---------------------------------------------------------------------
# Specialized extraction
# ---------------------------------------------------------------------

def _extract_from_people_rows(
    query: str,
    hits: List[Dict[str, Any]],
    *,
    requested_field: str,
) -> Optional[EvidenceResult]:
    rows = _extract_people_rows(hits)

    if not rows:
        return None

    person_hint = extract_person_hint(query)
    role_hint = extract_role_hint(query)
    company_hint = extract_company_hint_light(query)

    scored: List[Tuple[float, Dict[str, Any]]] = []

    for row in rows:
        score = _row_score(
            row,
            person_hint=person_hint,
            role_hint=role_hint,
            company_hint=company_hint,
            requested_field=requested_field,
        )

        if score > 0:
            scored.append((score, row))

    if not scored:
        logger.warning(
            "[evidence] no_scored_rows requested_field=%r person_hint=%r role_hint=%r company_hint=%r rows=%d",
            requested_field,
            person_hint,
            role_hint,
            company_hint,
            len(rows),
        )
        return None

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best = scored[0]

    if person_hint:
        person_score = _person_match_score(best.get("person") or "", person_hint, best.get("row") or "")
        if person_score < 0.5:
            logger.warning(
                "[evidence] rejected_weak_person_match requested_field=%r person_hint=%r best_person=%r score=%.3f person_score=%.3f",
                requested_field,
                person_hint,
                best.get("person"),
                best_score,
                person_score,
            )
            return None

    if role_hint and not person_hint:
        role_score = _role_match_score(best.get("role") or "", role_hint, best.get("row") or "")
        if role_score < 0.5:
            logger.warning(
                "[evidence] rejected_weak_role_match role_hint=%r best_role=%r score=%.3f role_score=%.3f",
                role_hint,
                best.get("role"),
                best_score,
                role_score,
            )
            return None

    value = ""

    if requested_field == "email":
        value = best.get("email") or ""
        if _looks_empty_value(value):
            return None

    elif requested_field == "phone":
        # For normal phone questions, prefer mobile, then phone, then internal.
        value = best.get("mobile") or best.get("phone") or best.get("internal") or ""
        if _looks_empty_value(value):
            return None

    elif requested_field == "person":
        value = best.get("person") or ""

        if not _looks_like_human_name(value):
            logger.warning(
                "[evidence] rejected_non_human_person value=%r role=%r "
                "title=%r score=%.3f",
                value,
                best.get("role"),
                best.get("title"),
                best_score,
            )
            return None

        # Generic contact-person questions require role evidence. This prevents
        # technical configuration fields named "Person" from becoming answers.
        if not person_hint and _looks_empty_value(best.get("role") or ""):
            logger.warning(
                "[evidence] rejected_roleless_person value=%r title=%r score=%.3f",
                value,
                best.get("title"),
                best_score,
            )
            return None

    else:
        return None

    logger.warning(
        "[evidence] extracted requested_field=%r value=%r person=%r role=%r title=%r n=%s score=%.3f",
        requested_field,
        value,
        best.get("person"),
        best.get("role"),
        best.get("title"),
        best.get("citation_n"),
        best_score,
    )

    return EvidenceResult(
        intent="STRUCTURED_LOOKUP",
        field=requested_field,
        value=value,
        citation_n=int(best.get("citation_n") or 1),
        title=best.get("title") or "",
        source=best.get("source") or "",
        person=best.get("person") or person_hint,
        role=best.get("role") or role_hint,
        company=company_hint,
        evidence_text=best.get("row") or "",
        confidence="high" if best_score >= 3.0 else "medium",
    )


def _extract_role_list(
    query: str,
    hits: List[Dict[str, Any]],
) -> Optional[EvidenceListResult]:
    """
    Extract all unique people having an explicit structured role matching
    the requested role family.

    Important:
    - Uses only rows with an explicit role.
    - Prefers MediaWiki structured company data.
    - Does not infer current staff from historical change records.
    - Deduplicates overlapping chunks.
    """
    role_family = _requested_role_family(query)
    company_hint = extract_company_hint_light(query)

    if not role_family:
        return None

    wiki_hits = [
        hit for hit in hits or []
        if _source_bucket(hit) == "mediawiki"
    ]
    effective_hits = wiki_hits if wiki_hits else list(hits or [])

    rows = _extract_people_rows(effective_hits)

    for hit_index, hit in enumerate(effective_hits, start=1):
        raw_text = _hit_text(hit)
        split_rows = _split_table_rows(raw_text)

        logger.warning(
            "[evidence-debug] hit=%d title=%r split_rows=%d raw=%r",
            hit_index,
            _hit_title(hit),
            len(split_rows),
            raw_text[:4000],
        )

        for row_index, split_row in enumerate(split_rows, start=1):
            logger.warning(
                "[evidence-debug] hit=%d row=%d role=%r person=%r text=%r",
                hit_index,
                row_index,
                _extract_field(split_row, _FIELD_ALIASES["role"]),
                _extract_field(split_row, _FIELD_ALIASES["person"]),
                split_row[:1000],
            )

    candidates: List[Dict[str, Any]] = []
    seen = set()

    for row in rows:
        person = _clean_space(row.get("person") or "")
        role = _clean_space(row.get("role") or "")

        # A list answer must be based on an explicit person-role relationship.
        if not person or not role:
            continue

        if not _role_matches_family(role, role_family):
            continue

        # Preserve valid operational labels such as "I tecnici ruotano",
        # but reject arbitrary configuration values.
        human_name = _looks_like_human_name(person)
        operational_group = bool(re.fullmatch(
            r"(?i)(?:i\s+)?tecnici\s+ruotano|"
            r"team\s+tecnico|technical\s+team",
            person,
        ))

        if not human_name and not operational_group:
            continue

        normalized_person = _norm_key(person)
        normalized_role = _norm_key(role)

        # The same row can appear in overlapping chunks.
        dedup_key = (normalized_person, normalized_role)

        if dedup_key in seen:
            continue

        seen.add(dedup_key)

        candidates.append({
            "person": person,
            "role": role,
            "citation_n": int(row.get("citation_n") or 1),
            "title": row.get("title") or "",
            "source": row.get("source") or "",
            "evidence_text": row.get("row") or "",
        })

    if not candidates:
        logger.warning(
            "[evidence] role_list_no_matches "
            "family=%r company_hint=%r rows=%d",
            role_family,
            company_hint,
            len(rows),
        )
        return None

    # Stable output for repeatable tests and predictable UI behavior.
    candidates.sort(
        key=lambda item: (
            _norm_key(item.get("role") or ""),
            _norm_key(item.get("person") or ""),
        )
    )

    logger.warning(
        "[evidence] role_list_extracted "
        "family=%r company_hint=%r count=%d",
        role_family,
        company_hint,
        len(candidates),
    )

    return EvidenceListResult(
        intent="ROLE_LIST_LOOKUP",
        field="people",
        items=candidates,
        company=company_hint,
        confidence="high",
    )

def _extract_ip(query: str, hits: List[Dict[str, Any]]) -> Optional[EvidenceResult]:
    ip_re = re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    )

    for idx, hit in enumerate(hits or [], start=1):
        text = _hit_text(hit)
        title = _hit_title(hit)

        m = ip_re.search(f"{title}\n{text}")
        if not m:
            continue

        ip = m.group(0)
        n = _hit_citation_n(hit, idx)

        return EvidenceResult(
            intent="IP_LOOKUP",
            field="ip",
            value=ip,
            citation_n=n,
            title=title,
            source=_hit_source(hit),
            evidence_text=text[:500],
            confidence="high",
        )

    return None


def _extract_rubrica(query: str, hits: List[Dict[str, Any]]) -> Optional[EvidenceResult]:
    """
    Rubrica/internal directory lookup.

    Product rules:
    - Do NOT return page title only.
    - If the query names a person, return only the matching person row.
    - Prefer internal number / extension when present.
    - Do not answer from unrelated Znuny email noise.
    """
    person_hint = extract_person_hint(query)
    company_hint = extract_company_hint_light(query)

    wiki_hits = [h for h in hits or [] if _source_bucket(h) == "mediawiki"]
    effective_hits = wiki_hits if wiki_hits else list(hits or [])

    rows = _extract_people_rows(effective_hits)

    logger.warning(
        "[evidence] rubrica_lookup person_hint=%r company_hint=%r rows=%d hits=%d wiki_hits=%d",
        person_hint,
        company_hint,
        len(rows),
        len(hits or []),
        len(wiki_hits),
    )

    if not person_hint:
        logger.warning(
            "[evidence] rubrica_lookup_no_person_hint query=%r",
            (query or "")[:160],
        )
        return None

    if not rows:
        logger.warning(
            "[evidence] rubrica_lookup_no_rows person_hint=%r query=%r",
            person_hint,
            (query or "")[:160],
        )
        return None

    scored: List[Tuple[float, Dict[str, Any]]] = []

    for row in rows:
        row_text = row.get("row") or ""
        row_person = row.get("person") or ""

        score = _row_score(
            row,
            person_hint=person_hint,
            role_hint="",
            company_hint=company_hint,
            requested_field="rubrica",
        )

        person_score = _person_match_score(row_person, person_hint, row_text)

        if person_score == 0.0 and _norm_key(person_hint) in _norm_key(row_text):
            person_score = 0.7
            score += 3.0 * person_score

        if person_score > 0:
            scored.append((score, row))

    if not scored:
        logger.warning(
            "[evidence] rubrica_lookup_no_matching_row person_hint=%r rows=%d",
            person_hint,
            len(rows),
        )
        return None

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best = scored[0]

    person_score = _person_match_score(
        best.get("person") or "",
        person_hint,
        best.get("row") or "",
    )

    if person_score < 0.5 and _norm_key(person_hint) not in _norm_key(best.get("row") or ""):
        logger.warning(
            "[evidence] rubrica_lookup_weak_match person_hint=%r best_person=%r score=%.3f person_score=%.3f",
            person_hint,
            best.get("person"),
            best_score,
            person_score,
        )
        return None

    # Prefer the actual internal number if available.
    # If not, return the full matching row.
    internal = best.get("internal") or ""
    if not _looks_empty_value(internal):
        value = internal
        field = "rubrica"
        evidence_text = best.get("row") or internal
    else:
        value = best.get("row") or ""
        field = "rubrica"
        evidence_text = value

    value = _clean_space(value)

    if _is_title_only_value(value):
        logger.warning(
            "[evidence] rubrica_lookup_rejected_title_only value=%r",
            value[:200],
        )
        return None

    logger.warning(
        "[evidence] rubrica_lookup_extracted person_hint=%r person=%r title=%r n=%s score=%.3f value=%r row=%r",
        person_hint,
        best.get("person"),
        best.get("title"),
        best.get("citation_n"),
        best_score,
        value[:240],
        (best.get("row") or "")[:240],
    )

    return EvidenceResult(
        intent="RUBRICA_LOOKUP",
        field=field,
        value=value,
        citation_n=int(best.get("citation_n") or 1),
        title=best.get("title") or "",
        source=best.get("source") or "",
        person=best.get("person") or person_hint,
        role=best.get("role") or "",
        company=company_hint,
        evidence_text=evidence_text,
        confidence="high",
    )


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def extract_structured_evidence(
    query: str,
    hits: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Main entry point used by chat.py.

    Given the rewritten query and selected/retrieved hits, try to answer
    structured enterprise questions without LLM.
    """
    intent = detect_structured_intent(query)
    intent_name = intent["intent"]

    if intent_name == "GENERAL_QA":
        return None

    logger.warning(
        "[evidence] intent=%r field=%r query=%r hits=%d",
        intent_name,
        intent.get("field"),
        (query or "")[:160],
        len(hits or []),
    )

    result: Optional[Any] = None
    

    if intent_name == "RUBRICA_LOOKUP":
        result = _extract_rubrica(query, hits)

    elif intent_name == "EMAIL_LOOKUP":
        result = _extract_from_people_rows(query, hits, requested_field="email")

    elif intent_name == "PHONE_LOOKUP":
        result = _extract_from_people_rows(
            query,
            hits,
            requested_field="phone",
        )

    elif intent_name == "ROLE_LIST_LOOKUP":
        result = _extract_role_list(query, hits)

    elif intent_name == "ROLE_LOOKUP":
        result = _extract_from_people_rows(
            query,
            hits,
            requested_field="person",
        )

    elif intent_name == "IP_LOOKUP":
        result = _extract_ip(query, hits)

    if not result:
        logger.warning(
            "[evidence] no_structured_evidence intent=%r query=%r",
            intent_name,
            (query or "")[:160],
        )
        return None

    return result.to_dict()


def format_structured_answer(
    evidence: Dict[str, Any],
    *,
    lang: str,
    dont_know: str,
) -> str:
    """
    Convert structured evidence to a short final answer.

    lang should be "it" or "en".
    """
    if not evidence:
        return dont_know

    field = evidence.get("field") or ""

    if field == "people":
        items = evidence.get("items") or []

        if not items:
            return dont_know

        lines: List[str] = []

        for item in items:
            person = _clean_space(item.get("person") or "")
            role = _clean_space(item.get("role") or "")
            citation_n = int(item.get("citation_n") or 1)

            if not person or not role:
                continue

            lines.append(
                f"- {person} — {role} [{citation_n}]"
            )

        return "\n".join(lines) if lines else dont_know

    value = _clean_space(evidence.get("value") or "")
    person = _clean_space(evidence.get("person") or "")
    role = _clean_space(evidence.get("role") or "")
    evidence_text = _clean_space(evidence.get("evidence_text") or "")
    n = int(evidence.get("citation_n") or 1)

    if not value:
        return dont_know

    # Product-level safety:
    # Never return page-title-only Rubrica evidence.
    if field == "rubrica":
        if _is_title_only_value(value):
            logger.warning(
                "[evidence] formatter_rejected_title_only_rubrica value=%r",
                value[:200],
            )
            return dont_know

        # If value is only a short internal number, keep it.
        # If value is a full row, also keep it.
        # But never convert it into email unless field is email.

    if lang == "it":
        if field == "email":
            if person:
                return f"L'indirizzo email di {person} è {value} [{n}]."
            return f"L'indirizzo email è {value} [{n}]."

        if field == "phone":
            if person:
                return f"Il numero di telefono di {person} è {value} [{n}]."
            return f"Il numero di telefono è {value} [{n}]."

        if field == "person":
            if role:
                return f"Il {role} è {value} [{n}]."
            return f"La persona indicata è {value} [{n}]."

        if field == "ip":
            return f"L'indirizzo IP è {value} [{n}]."

        if field == "rubrica":
            if person:
                # If value looks like only a number, phrase it as internal number.
                if re.fullmatch(r"\d{2,6}", value):
                    return f"Il numero interno di {person} nella rubrica interna è {value} [{n}]."

                return f"Nella rubrica interna, la voce per {person} è: {value} [{n}]."

            logger.warning(
                "[evidence] formatter_rejected_rubrica_without_person value=%r evidence_text=%r",
                value[:200],
                evidence_text[:200],
            )
            return dont_know

        return f"{value} [{n}]."

    # English
    if field == "email":
        if person:
            return f"The email address for {person} is {value} [{n}]."
        return f"The email address is {value} [{n}]."

    if field == "phone":
        if person:
            return f"The phone number for {person} is {value} [{n}]."
        return f"The phone number is {value} [{n}]."

    if field == "person":
        if role:
            return f"The {role} is {value} [{n}]."
        return f"The indicated person is {value} [{n}]."

    if field == "ip":
        return f"The IP address is {value} [{n}]."

    if field == "rubrica":
        if person:
            if re.fullmatch(r"\d{2,6}", value):
                return f"The internal directory number for {person} is {value} [{n}]."

            return f"In the internal directory, the entry for {person} is: {value} [{n}]."

        logger.warning(
            "[evidence] formatter_rejected_rubrica_without_person value=%r evidence_text=%r",
            value[:200],
            evidence_text[:200],
        )
        return dont_know

    return f"{value} [{n}]."