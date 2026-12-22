# app/retrieval/query_parser.py
from __future__ import annotations
import json
import requests
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from services.retrieval_models import QueryPlan

try:
    from app.retrieval.entity_parser import parse_entities_with_gliner, best_entity_text
except Exception:
    try:
        from retrieval.entity_parser import parse_entities_with_gliner, best_entity_text
    except Exception:
        parse_entities_with_gliner = None
        best_entity_text = None


logger = logging.getLogger("rag.usage")

IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)

HOSTNAME_RE = re.compile(
    r"\b(?=.{3,253}\b)(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[A-Za-z]{2,}\b"
)
SOFTWARE_TERMS = [
    "vmware",
    "vcenter",
    "vsphere",
    "esxi",
    "veeam",
    "windows",
    "linux",
    "ubuntu",
    "debian",
    "centos",
    "redhat",
    "rhel",
    "fortigate",
    "fortinet",
    "palo alto",
    "cisco",
    "zabbix",
    "postgresql",
    "postgres",
    "mysql",
    "mariadb",
    "oracle",
    "sql server",
    "nginx",
    "apache",
    "docker",
    "kubernetes",
]

# Adjust this if your ticket number format is stricter.
# Current version supports common Znuny/OTRS long numeric ticket numbers.
TICKET_NUMBER_RE = re.compile(
    r"""
    \b
    (?:
        ticket
        |
        ticket\s*number
        |
        ticket\s*no
        |
        tk
        |
        nr
        |
        numero\s+ticket
    )
    [\s:#-]*
    (?P<ticket>\d{5,20})
    \b
    |
    \b(?P<bare>\d{8,20})\b
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,

    "gennaio": 1,
    "febbraio": 2,
    "marzo": 3,
    "aprile": 4,
    "maggio": 5,
    "giugno": 6,
    "luglio": 7,
    "agosto": 8,
    "settembre": 9,
    "ottobre": 10,
    "novembre": 11,
    "dicembre": 12,
}


QUERY_PLAN_MODES = {
    "semantic",
    "structured",
    "aggregate",
}

QUERY_PLAN_OPERATIONS = {
    "answer",
    "get",
    "list",
    "distinct",
    "exists",
    "count",
}

QUERY_PLAN_SOURCE_SCOPES = {
    "wiki",
    "znuny",
    "mixed",
}

def _validated_plan_value(
    value: Any,
    allowed: set[str],
    default: str,
) -> str:
    """
    Validate an LLM/planner enum value.

    Unknown or malformed values are rejected and replaced with
    a deterministic safe default.
    """
    candidate = str(value or "").strip().lower()

    if candidate in allowed:
        return candidate

    return default


def propose_query_plan_with_llm(
    query: str,
    *,
    ollama_url: str,
    model: str,
    timeout_seconds: int = 180,
) -> Dict[str, Any]:
    """
    Ask the local LLM for a candidate QueryPlan.

    This function does NOT apply retrieval filters and does NOT return
    an authoritative plan. It only returns a validated proposal.
    """
    parsed = parse_query(query)

    deterministic = {
        "ticket_numbers": parsed.ticket_numbers,
        "ips": parsed.ips,
        "date_from": parsed.date_from,
        "date_to": parsed.date_to,
        "source_bias": parsed.source_bias,
        "is_aggregation_query": parsed.is_aggregation_query,
        "aggregation_operation": parsed.aggregation_operation,
        "aggregation_target": parsed.aggregation_target,
        "aggregation_subject": parsed.aggregation_subject,
    }

    prompt = f"""
    You are a query planner for an internal enterprise RAG system.

    You MUST NOT answer the user's question.
    You MUST only describe how the information should be retrieved.

    Return exactly one JSON object with these fields:

    {{
        "mode": "semantic | structured | aggregate",
        "operation": "answer | get | list | distinct | exists | count",
        "source_scope": "wiki | znuny | mixed",
        "company": null,
        "entity": null,
        "entity_type": null,
        "property": null
    }}

    FIELD MEANINGS

    company:
    The customer/company/organization whose infrastructure or information
    is being asked about.

    Examples:
    - "Per Acme..." -> company = "Acme"
    - "...di Acme" -> company = "Acme"
    - "...in Acme" -> company = "Acme"
    - "...su Acme" -> company = "Acme"

    Do NOT put the company in "entity".

    entity:
    The technology, product, system, server, application, person, contract,
    or other subject whose information is requested.

    Examples:
    - Exchange
    - Nutanix
    - NutanixALA
    - DataCore

    entity_type:
    A short generic type describing the entity when clear.

    Examples:
    - technology
    - system
    - server
    - person
    - contract

    Do not use query words such as "user", "version", "model", or "IP"
    as entity_type when they describe the requested property.


    property:
    The specific attribute/value requested.

    Examples:
    - version
    - username
    - model
    - ip
    - support_contract
    - network_diagram

    MODE RULES

    semantic:
    Use only for general or explanatory information where no specific
    structured property or collection-wide result is requested.

    structured:
    Use when one specific value/property is requested for a known
    entity or company.

    aggregate:
    Use when the answer requires multiple records/items, distinct values,
    counting records, listing records, or checking existence across records.

    OPERATION RULES

    answer:
    General information.

    get:
    Retrieve one specific value/property.

    list:
    Return multiple matching entities/items.

    distinct:
    Return unique values of a requested property.

    exists:
    Determine whether something exists.

    count:
    Count matching records/items.

    IMPORTANT RULES

    1. Never invent names.
    2. Preserve company and entity names exactly as written by the user.
    3. A company is NOT the entity when the query also refers to a
    technology, system, product, server, or other object.
    4. "Quali X usano Y?" means:
    mode = aggregate
    operation = list
    entity = Y
    5. "quali versioni di X" means:
    mode = aggregate
    operation = distinct
    entity = X
    property = version
    6. "ci sono", "c'è", "is there", "does ... have" normally means:
    operation = exists
    7. If the query explicitly mentions Wiki documentation or a Wiki page,
    source_scope = wiki.
    8. If the query asks about tickets, incidents, ticket history,
    ticket ownership, or ticket dates:
    source_scope = znuny.
    9. Otherwise:
    source_scope = mixed.

    EXAMPLES

    Question:
    Per Acme quali versioni di Exchange ci sono?

    JSON:
    {{
        "mode": "aggregate",
        "operation": "distinct",
        "source_scope": "mixed",
        "company": "Acme",
        "entity": "Exchange",
        "entity_type": "technology",
        "property": "version"
    }}

    Question:
    dammi l'utente per accedere al NutanixALA di ExampleCorp.

    JSON:
    {{
        "mode": "structured",
        "operation": "get",
        "source_scope": "mixed",
        "company": "ExampleCorp",
        "entity": "NutanixALA",
        "entity_type": "system",
        "property": "username"
    }}

    Question:
    Quali server usano Nutanix?

    JSON:
    {{
        "mode": "aggregate",
        "operation": "list",
        "source_scope": "mixed",
        "company": null,
        "entity": "Nutanix",
        "entity_type": "technology",
        "property": null
    }}

    Question:
    ExampleCorp ha un contratto di supporto?

    JSON:
    {{
        "mode": "structured",
        "operation": "exists",
        "source_scope": "mixed",
        "company": "ExampleCorp",
        "entity": null,
        "entity_type": "contract",

        "property": "support_contract"
    }}

    DETERMINISTIC SIGNALS FROM THE APPLICATION:

    {json.dumps(deterministic, ensure_ascii=False)}

    These signals were extracted deterministically.

    Rules:
    - Non-null ticket numbers, IPs and date ranges are authoritative.
    - If is_aggregation_query is true, strongly prefer the supplied
    aggregation_operation, aggregation_target and aggregation_subject.
    - Do not invent missing deterministic values.
    - If a deterministic field is null, infer the remaining query semantics
    from the user question normally.

    USER QUESTION:
    {query}

    JSON:
    """.strip()

    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 250,
            },
        },
        timeout=(5, timeout_seconds),
    )

    response.raise_for_status()

    raw = (response.json().get("response") or "").strip()

    try:
        proposed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}

    if not isinstance(proposed, dict):
        return {}

    return {
        "mode": _validated_plan_value(
            proposed.get("mode"),
            QUERY_PLAN_MODES,
            "semantic",
        ),
        "operation": _validated_plan_value(
            proposed.get("operation"),
            QUERY_PLAN_OPERATIONS,
            "answer",
        ),
        "source_scope": _validated_plan_value(
            proposed.get("source_scope"),
            QUERY_PLAN_SOURCE_SCOPES,
            "mixed",
        ),
        "company": proposed.get("company"),
        "entity": proposed.get("entity"),
        "entity_type": proposed.get("entity_type"),
        "property": proposed.get("property"),
    }


def _query_has_exists_intent(query: str) -> bool:
    """
    Detect genuine yes/no existence questions.

    Avoid treating descriptive/list questions such as
    "quali versioni ... ci sono?" or
    "quali informazioni ci sono ...?"
    as existence checks.
    """
    q = re.sub(r"\s+", " ", (query or "").strip().lower())

    # Wh/list questions are not simple existence checks.
    non_exists_prefixes = [
        r"\bquali\b",
        r"\bquale\b",
        r"\bquanti\b",
        r"\bquante\b",
        r"\bwhich\b",
        r"\bwhat\b",
        r"\bhow many\b",
    ]

    if any(re.search(pattern, q) for pattern in non_exists_prefixes):
        return False

    patterns = [
        # Italian
        r"^(?:dimmi\s+se|controlla\s+se|verifica\s+se|sai\s+se).*\bci\s+sono\b",
        r"^(?:dimmi\s+se|controlla\s+se|verifica\s+se|sai\s+se).*\bc['’]?\s*è\b",
        r"^(?:per\s+\S+.+)?\bci\s+sono\s+(?:dei|delle|degli|un|una)\b",
        r"\b(?:ha|hanno)\s+(?:un|una|dei|delle|del|della)\b",


        # English
        r"\bis\s+there\b",
        r"\bare\s+there\b",
        r"\bdoes\b.+\bhave\b",
        r"\bdo\b.+\bhave\b",
        r"\bhas\b.+\bgot\b",
    ]

    return any(re.search(pattern, q) for pattern in patterns)

def apply_deterministic_plan_constraints(
    query: str,
    proposed: Dict[str, Any],
    parsed: ParsedQuery,
) -> Dict[str, Any]:
    """
    Apply high-confidence deterministic constraints to an LLM proposal.

    The LLM remains useful for semantic interpretation, while exact
    parser signals take precedence where available.
    """

    plan = dict(proposed or {})

    # Existing deterministic aggregation detection is authoritative.
    if parsed.is_aggregation_query:
        plan["mode"] = "aggregate"

        if parsed.aggregation_operation:
            plan["operation"] = parsed.aggregation_operation

        if parsed.aggregation_subject:
            plan["entity"] = parsed.aggregation_subject

    # Generic existence questions.
    elif _query_has_exists_intent(query):
        plan["mode"] = "structured"
        plan["operation"] = "exists"

    # Deterministic source preference wins when known.
    if parsed.source_bias:
        plan["source_scope"] = parsed.source_bias

    return plan


def normalize_company_only_semantic_plan(
    query: str,
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Normalize general company-information questions.

    Example:
        "controlla quali informazioni ci sono su ACME"

    should remain a semantic company-context query rather than treating
    ACME as the requested entity.
    """

    out = dict(plan or {})

    if (
        out.get("mode") == "semantic"
        and out.get("operation") == "answer"
        and out.get("property") is None
        and out.get("entity_type") is None
    ):
        entity = str(out.get("entity") or "").strip()
        company = str(out.get("company") or "").strip()

        if company and entity and entity.casefold() == company.casefold():
            out["entity"] = None

        elif company and not entity:
            pass

    return out


def build_query_plan(
    query: str,
    *,
    use_llm: bool = False,
    ollama_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: int = 180,
) -> QueryPlan:
    """
    Build the normalized execution plan.

    Deterministic parsing always runs first.

    When LLM planning is enabled:
    1. obtain an LLM proposal,
    2. apply deterministic constraints,
    3. keep company resolution as a soft signal only.

    If LLM planning fails, fall back to deterministic planning.
    """

    parsed = parse_query(query)

    # ---------------------------------------------------------
    # Deterministic fallback
    # ---------------------------------------------------------

    deterministic_plan: Dict[str, Any] = {
        "mode": "semantic",
        "operation": "answer",
        "source_scope": parsed.source_bias or "mixed",
        "company": None,
        "entity": parsed.aggregation_subject,
        "entity_type": None,
        "property": None,
    }

    if parsed.is_aggregation_query:
        deterministic_plan["mode"] = "aggregate"
        deterministic_plan["operation"] = (
            parsed.aggregation_operation or "list"
        )

    final_plan = deterministic_plan
    planner_used = False

    # ---------------------------------------------------------
    # Optional LLM semantic planning
    # ---------------------------------------------------------

    if use_llm and ollama_url and model:
        try:
            proposed = propose_query_plan_with_llm(
                query,
                ollama_url=ollama_url,
                model=model,
                timeout_seconds=timeout_seconds,
            )

            if proposed:
                final_plan = apply_deterministic_plan_constraints(
                    query,
                    proposed,
                    parsed,
                )
                final_plan = normalize_company_only_semantic_plan(
                    query,
                    final_plan,
                )
                planner_used = True

            else:
                logger.warning(
                    "[query-plan] LLM planner returned no valid proposal; "
                    "falling back to deterministic plan query=%r",
                    query[:160],
                )

                final_plan = deterministic_plan
                planner_used = False

        except Exception:
            logger.exception(
                "[query-plan] LLM planner failed; "
                "falling back to deterministic plan query=%r",
                query[:160],
            )

            final_plan = deterministic_plan
            planner_used = False

    # ---------------------------------------------------------
    # Preserve non-authoritative signals
    # ---------------------------------------------------------

    soft_signals = dict(parsed.soft_signals or {})

    llm_company = final_plan.get("company")

    if planner_used and llm_company:
        soft_signals["llm_company_candidate"] = str(
            llm_company
        ).strip()

    return QueryPlan(
        original_query=query,
        mode=_validated_plan_value(
            final_plan.get("mode"),
            QUERY_PLAN_MODES,
            "semantic",
        ),
        operation=_validated_plan_value(
            final_plan.get("operation"),
            QUERY_PLAN_OPERATIONS,
            "answer",
        ),
        source_scope=_validated_plan_value(
            final_plan.get("source_scope"),
            QUERY_PLAN_SOURCE_SCOPES,
            "mixed",
        ),

        # Intentionally NOT authoritative here.
        # Company resolution happens against retrieved enterprise data.
        company=None,

        entity=final_plan.get("entity"),
        entity_type=final_plan.get("entity_type"),
        property=final_plan.get("property"),

        time_from=parsed.date_from,
        time_to=parsed.date_to,

        hard_filters=dict(parsed.hard_filters or {}),
        soft_signals=soft_signals,

        confidence=0.0,
        reason=(
            "llm_hybrid_plan"
            if planner_used
            else parsed.reason
        ),
    )

@dataclass
class ParsedQuery:
    original_query: str
    cleaned_query: str

    ticket_numbers: List[str] = field(default_factory=list)
    ips: List[str] = field(default_factory=list)
    hostnames: List[str] = field(default_factory=list)

    date_from: Optional[str] = None
    date_to: Optional[str] = None
    date_field: Optional[str] = None

    content_type_bias: Optional[str] = None
    source_bias: Optional[str] = None

    company_candidate: Optional[str] = None
    company_confidence: float = 0.0

    is_aggregation_query: bool = False
    aggregation_operation: Optional[str] = None
    aggregation_target: Optional[str] = None
    aggregation_subject: Optional[str] = None

    hard_filters: Dict[str, Any] = field(default_factory=dict)
    soft_signals: Dict[str, Any] = field(default_factory=dict)

    should_direct_lookup: bool = False
    reason: str = ""

def _dedupe(values: List[str]) -> List[str]:
    seen = set()
    out = []

    for value in values:
        value = str(value).strip()
        if not value:
            continue

        key = value.lower()
        if key in seen:
            continue

        seen.add(key)
        out.append(value)

    return out


def detect_ticket_numbers(query: str) -> List[str]:
    matches = []

    for m in TICKET_NUMBER_RE.finditer(query or ""):
        value = m.group("ticket") or m.group("bare")
        if value:
            matches.append(value)

    return _dedupe(matches)


def detect_ips(query: str) -> List[str]:
    return _dedupe(IP_RE.findall(query or ""))


def detect_hostnames(query: str) -> List[str]:
    hostnames = []

    bad_suffixes = {
        "upon", "contains", "therefore", "because", "however", "please",
        "thanks", "regards", "alert", "alerts", "ngt",
    }

    for h in HOSTNAME_RE.findall(query or ""):
        h = h.strip(".,;:()[]{}<>")
        parts = h.split(".")
        if len(parts) < 2:
            continue

        tld = parts[-1].lower()
        if tld in bad_suffixes:
            continue

        hostnames.append(h)

    return _dedupe(hostnames)


def detect_aggregation_target_and_subject(
    query: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract the requested entity type and search subject from
    collection-wide aggregation questions.

    Examples:
        "Quali server usano Nutanix?"
            -> ("server", "Nutanix")

        "Which companies use VMware?"
            -> ("company", "VMware")

        "List all servers with Commvault"
            -> ("server", "Commvault")

        "How many customers use Fortigate?"
            -> ("company", "Fortigate")
    """
    q = re.sub(r"\s+", " ", (query or "")).strip()

    patterns = [
        # Italian
        (
            r"(?i)\bquali\s+server\s+(?:usano|utilizzano|hanno)\s+(.+?)[?.!]*$",
            "server",
        ),
        (
            r"(?i)\bquali\s+(?:aziende|clienti)\s+(?:usano|utilizzano|hanno)\s+(.+?)[?.!]*$",
            "company",
        ),
        (
            r"(?i)\b(?:elenca|mostra)\s+(?:tutti\s+i\s+|tutte\s+le\s+)?server\s+(?:con|che\s+usano|che\s+utilizzano)\s+(.+?)[?.!]*$",
            "server",
        ),
        (
            r"(?i)\b(?:quanti|quante)\s+(?:clienti|aziende)\s+(?:usano|utilizzano|hanno)\s+(.+?)[?.!]*$",
            "company",
        ),

        # English
        (
            r"(?i)\bwhich\s+servers?\s+(?:use|uses|have|run)\s+(.+?)[?.!]*$",
            "server",
        ),
        (
            r"(?i)\bwhich\s+(?:companies|customers?|clients?)\s+(?:use|uses|have|run)\s+(.+?)[?.!]*$",
            "company",
        ),
        (
            r"(?i)\blist\s+(?:all\s+)?servers?\s+(?:with|using|running)\s+(.+?)[?.!]*$",
            "server",
        ),
        (
            r"(?i)\bhow\s+many\s+(?:companies|customers?|clients?)\s+(?:use|uses|have|run)\s+(.+?)[?.!]*$",
            "company",
        ),
    ]

    for pattern, target in patterns:
        match = re.search(pattern, q)

        if not match:
            continue

        subject = re.sub(
            r"\s+",
            " ",
            match.group(1),
        ).strip(" \t\r\n.,;:?!")

        if subject:
            return target, subject

    return None, None


def detect_aggregation_operation(query: str) -> Optional[str]:
    """
    Detect the requested aggregation operation.

    Returns:
        "count" for questions asking how many
        "list"  for collection/list queries
        None    when the query is not an aggregation query
    """
    q = (query or "").strip().lower()

    if re.search(r"\bhow\s+many\b", q):
        return "count"

    if re.search(r"\b(quanti|quante)\b", q):
        return "count"

    if detect_aggregation_intent(query):
        return "list"

    return None



def detect_aggregation_intent(query: str) -> bool:
    """
    Detect collection-wide/list/aggregation questions.

    Examples:
    - Which servers use Nutanix?
    - Quali server usano Nutanix?
    - Which companies use VMware?
    - List all servers with Commvault.
    - How many customers use Fortigate?

    This only detects the query shape.
    It does NOT perform retrieval.
    """
    q = (query or "").strip().lower()

    patterns = [
        r"\bwhich\s+(servers?|companies|customers?|clients?|hosts?|systems?)\b",
        r"\bquali\s+(server|aziende|clienti|host|sistemi)\b",
        r"\blist\s+(all\s+)?",
        r"\belenca\s+(tutti\s+|tutte\s+)?",
        r"\bshow\s+(all\s+)?",
        r"\bmostra\s+(tutti\s+|tutte\s+)?",
        r"\bhow\s+many\b",
        r"\bquanti\b",
        r"\bquante\b",
    ]

    return any(
        re.search(pattern, q)
        for pattern in patterns
    )



def detect_date_range(query: str, today: Optional[date] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Returns date_from, date_to, date_field.

    date_to is exclusive-style for filtering logic, but stored as ISO date here.
    """
    q = (query or "").lower()
    today = today or date.today()

    # Relative ranges.
    if "last week" in q or "settimana scorsa" in q:
        start = today - timedelta(days=today.weekday() + 7)
        end = start + timedelta(days=7)
        return start.isoformat(), end.isoformat(), "created_date"

    if "this week" in q or "questa settimana" in q:
        start = today - timedelta(days=today.weekday())
        end = start + timedelta(days=7)
        return start.isoformat(), end.isoformat(), "created_date"

    if "yesterday" in q or "ieri" in q:
        start = today - timedelta(days=1)
        end = today
        return start.isoformat(), end.isoformat(), "created_date"

    if "today" in q or "oggi" in q:
        start = today
        end = today + timedelta(days=1)
        return start.isoformat(), end.isoformat(), "created_date"

    # Specific date: YYYY-MM-DD
    m = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", q)
    if m:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return d.isoformat(), (d + timedelta(days=1)).isoformat(), "created_date"

    # Month reference: "in March", "in marzo", "March 2026"
    month_pattern = r"\b(?:in\s+)?(" + "|".join(re.escape(k) for k in MONTHS.keys()) + r")\s*(20\d{2})?\b"
    m = re.search(month_pattern, q)
    if m:
        month_name = m.group(1)
        year = int(m.group(2)) if m.group(2) else today.year
        month = MONTHS[month_name]

        start = date(year, month, 1)

        if month == 12:
            end = date(year + 1, 1, 1)
        else:
            end = date(year, month + 1, 1)

        return start.isoformat(), end.isoformat(), "created_date"

    return None, None, None


def detect_intent(query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns content_type_bias, source_bias.
    These are soft routing hints, not hard filters.
    """
    q = (query or "").lower()

    if any(x in q for x in [
        "ip address", "indirizzo ip", "ip del server", "ip server",
        "what is the ip", "qual è l'ip", "qual e l'ip",
    ]):
        return None, None
    
    if any(x in q for x in [
        "version", "versione", "release", "build",
        "what version", "which version", "che versione",
    ]):
        return None, None    

    # Ticket-specific intent.
    if any(x in q for x in [
        "ticket", "incident", "case", "what happened", "cosa è successo",
        "ultimo ticket", "last ticket", "closed ticket", "resolved ticket",
    ]):
        return "ticket_thread", "znuny"

    # Procedure/wiki intent.
    if any(x in q for x in [
        "how do i", "how to", "procedure", "runbook", "guide",
        "come faccio", "procedura", "guida", "manuale",
    ]):
        return "prose", None

    # Contact intent often lives in wiki tables/pages.
    if any(x in q for x in [
        "contact", "email", "phone", "referente", "contatto", "telefono",
        "who is the contact", "chi è il referente",
    ]):
        return None, None

    # Contract/table intent.
    if any(x in q for x in [
        "contract", "contratto", "contratti", "commerciale",
        "control room", "backup room", "security room",
    ]):
        return "grid_table", None

    return None, None


def detect_server_company_pattern(query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Detect queries like:
    - IP address of server SERVERNAME of COMPANY
    - IP address of server SERVERNAME for COMPANY
    - IP del server SERVERNAME di COMPANY

    Returns:
    - server candidate
    - company candidate
    """
    q = query or ""

    patterns = [
        r"(?i)\bserver\s+(.+?)\s+(?:of|for)\s+(.+?)(?:\?|$)",
        r"(?i)\bserver\s+(.+?)\s+(?:di|per)\s+(.+?)(?:\?|$)",
        r"(?i)\bhost\s+(.+?)\s+(?:of|for)\s+(.+?)(?:\?|$)",
        r"(?i)\bhost\s+(.+?)\s+(?:di|per)\s+(.+?)(?:\?|$)",
    ]

    for pattern in patterns:
        m = re.search(pattern, q)
        if not m:
            continue

        server = re.sub(r"\s+", " ", m.group(1)).strip(" .,:;?!")
        company = re.sub(r"\s+", " ", m.group(2)).strip(" .,:;?!")

        if server and company:
            return server, company

    return None, None


def detect_company_candidate(query: str) -> Tuple[Optional[str], float]:
    """
    Lightweight candidate extraction only.
    Real fuzzy matching should later compare this candidate against a vocabulary
    built from indexed customers/contracts.

    This is intentionally a soft signal.
    """
    q = query or ""
    server_candidate, company_candidate = detect_server_company_pattern(q)
    if company_candidate:
        return company_candidate, 0.75

    # Infrastructure queries should not create company candidates.
    if detect_ips(q) or detect_hostnames(q):
        return None, 0.0

    month_names = "|".join(re.escape(m) for m in MONTHS.keys())

    q_for_company = re.sub(
        rf"(?i)\b(today|yesterday|last week|this week|in\s+(?:{month_names})\s*(?:20\d{{2}})?)\b",
        " ",
        q,
    )

    patterns = [
        r"(?i)\b(?:company|customer|client|cliente|azienda)\s+([A-Za-z0-9][A-Za-z0-9 ._-]{2,80})",
        r"(?i)\b(?:for|per)\s+([A-Z][A-Za-z0-9 ._-]{2,80})",
        r"(?i)\b(?:of|di)\s+([A-Z][A-Za-z0-9 ._-]{2,80})",
        r"(?i)\b(?:in)\s+([A-Z][A-Za-z0-9 ._-]{2,80})",
    ]

    stop_words = [
        "ticket", "tickets", "incident", "incidents",
        "had", "has", "have", "with", "where", "what", "who", "when", "how",
        "created", "closed", "resolved",
    ]

    for pattern in patterns:
        m = re.search(pattern, q_for_company)
        if not m:
            continue

        candidate = m.group(1).strip(" .,:;?!")
        candidate = re.sub(r"\s+", " ", candidate)
        # Do not include software/product names inside company candidate.
        for sw in SOFTWARE_TERMS:
            candidate = re.sub(
                rf"(?i)\b{re.escape(sw)}\b",
                " ",
                candidate,
            )

        candidate = re.sub(r"\s+", " ", candidate).strip(" .,:;?!")

        for stop in stop_words:
            candidate = re.split(
                rf"(?i)\b{re.escape(stop)}\b",
                candidate,
            )[0].strip(" .,:;?!")

        if len(candidate) >= 3:
            return candidate, 0.6

    return None, 0.0


def build_cleaned_query(query: str, ticket_numbers: List[str], ips: List[str], hostnames: List[str]) -> str:
    """
    Remove high-confidence identifiers from semantic query text.
    The identifiers remain available as filters.
    """
    cleaned = query or ""

    for value in ticket_numbers + ips + hostnames:
        cleaned = cleaned.replace(value, " ")

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or query


def detect_software_candidate(query: str) -> Optional[str]:
    q = (query or "").lower()

    for term in SOFTWARE_TERMS:
        if re.search(rf"(?i)(?<!\w){re.escape(term)}(?!\w)", query or ""):
            return term

    return None

def parse_query(query: str, today: Optional[date] = None) -> ParsedQuery:
    query = query or ""

    ticket_numbers = detect_ticket_numbers(query)
    ips = detect_ips(query)
    hostnames = detect_hostnames(query)
    date_from, date_to, date_field = detect_date_range(query, today=today)
    content_type_bias, source_bias = detect_intent(query)
    company_candidate, company_confidence = detect_company_candidate(query)
    software_candidate = detect_software_candidate(query)
    server_candidate, _server_company = detect_server_company_pattern(query)
    is_aggregation_query = detect_aggregation_intent(query)

    aggregation_operation: Optional[str] = None
    aggregation_target = None
    aggregation_subject = None

    if is_aggregation_query:
        aggregation_target, aggregation_subject = (
            detect_aggregation_target_and_subject(query)
        )
        aggregation_operation = detect_aggregation_operation(query)
            
    gliner_result: Dict[str, Any] = {
        "enabled": False,
        "available": False,
        "entities": [],
    }

    gliner_person = None

    if parse_entities_with_gliner is not None:
        gliner_result = parse_entities_with_gliner(query)

    if gliner_result.get("available") and best_entity_text is not None:
        gliner_company = best_entity_text(
            gliner_result.get("company_candidates", [])
            + gliner_result.get("customer_candidates", [])
        )

        if gliner_company:
            # Case 1: regex found nothing, so GLiNER fills the gap.
            if not company_candidate:
                company_candidate = gliner_company
                company_confidence = 0.65

            # Case 2: regex captured too much, but GLiNER found a cleaner company inside it.
            # Example: "ISD Support of ACME" -> "ACME"
            elif (
                gliner_company.lower() in company_candidate.lower()
                and gliner_company.lower() != company_candidate.lower()
            ):
                company_candidate = gliner_company
                company_confidence = 0.85

        gliner_server = best_entity_text(
            gliner_result.get("server_candidates", [])
            + gliner_result.get("system_candidates", [])
            + gliner_result.get("network_device_candidates", [])
        )

        if gliner_server and not server_candidate:
            server_candidate = gliner_server

        gliner_person = best_entity_text(gliner_result.get("person_candidates", []))

    cleaned_query = build_cleaned_query(query, ticket_numbers, ips, hostnames)

    hard_filters: Dict[str, Any] = {}
    soft_signals: Dict[str, Any] = {}

    # Over-filter protection:
    # hard filters only for ticket number and exact IPs.
    if ticket_numbers:
        hard_filters["ticket_number"] = ticket_numbers
    elif ips:
        hard_filters["mentioned_ips"] = ips

    # Everything else starts as soft signal.
    if hostnames:
        soft_signals["mentioned_hostnames"] = hostnames

    if date_from and date_to and date_field:
        soft_signals["date_range"] = {
            "field": date_field,
            "from": date_from,
            "to": date_to,
        }

    if content_type_bias:
        soft_signals["content_type_bias"] = content_type_bias

    if source_bias:
        soft_signals["source_bias"] = source_bias

    if company_candidate:
        soft_signals["company_candidate"] = {
            "value": company_candidate,
            "confidence": company_confidence,
        }
    if software_candidate:
        soft_signals["software_candidate"] = software_candidate

    if gliner_result.get("available"):
        soft_signals["gliner_entities"] = gliner_result.get("entities", [])

    if "gliner_person" in locals() and gliner_person:
        soft_signals["person_candidate"] = gliner_person

    if server_candidate:
        soft_signals["server_candidate"] = server_candidate

    should_direct_lookup = bool(ticket_numbers)

    reason = "ticket_number_direct_lookup" if ticket_numbers else ""
    if ips and not reason:
        reason = "exact_ip_filter"
    if not reason and soft_signals:
        reason = "soft_query_signals"
    if not reason:
        reason = "plain_semantic_search"

    return ParsedQuery(
        original_query=query,
        cleaned_query=cleaned_query,
        ticket_numbers=ticket_numbers,
        ips=ips,
        hostnames=hostnames,
        date_from=date_from,
        date_to=date_to,
        date_field=date_field,
        is_aggregation_query=is_aggregation_query,
        aggregation_target=aggregation_target,
        aggregation_subject=aggregation_subject,
        aggregation_operation=aggregation_operation,
        content_type_bias=content_type_bias,
        source_bias=source_bias,
        company_candidate=company_candidate,
        company_confidence=company_confidence,
        hard_filters=hard_filters,
        soft_signals=soft_signals,
        should_direct_lookup=should_direct_lookup,
        reason=reason,
    )


def parsed_query_to_dict(parsed: ParsedQuery) -> Dict[str, Any]:
    return {
        "original_query": parsed.original_query,
        "cleaned_query": parsed.cleaned_query,
        "ticket_numbers": parsed.ticket_numbers,
        "ips": parsed.ips,
        "hostnames": parsed.hostnames,
        "date_from": parsed.date_from,
        "date_to": parsed.date_to,
        "date_field": parsed.date_field,
        "is_aggregation_query": parsed.is_aggregation_query,
        "aggregation_target": parsed.aggregation_target,
        "aggregation_subject": parsed.aggregation_subject,
        "aggregation_operation": parsed.aggregation_operation,
        "content_type_bias": parsed.content_type_bias,
        "source_bias": parsed.source_bias,
        "company_candidate": parsed.company_candidate,
        "company_confidence": parsed.company_confidence,
        "hard_filters": parsed.hard_filters,
        "soft_signals": parsed.soft_signals,
        "should_direct_lookup": parsed.should_direct_lookup,
        "reason": parsed.reason,
    }