# app/utils/links.py
# ✅
from __future__ import annotations
import re
from typing import Optional, Any
from urllib.parse import quote

def _extract_digits(*candidates: Any) -> Optional[str]:
    """
    Return first digit substring found in any candidate (as string), else None.
    """
    for c in candidates:
        if c is None:
            continue
        s = str(c).strip()
        if s.lower() in ("none", "null", ""):
            continue
        m = re.search(r"\d+", s)
        if m:
            return m.group(0)
    return None

def znuny_url(base: str, parent_id: Any, ticket_number: Any) -> Optional[str]:
    """
    Build a correct Znuny AgentTicketZoom link.
    Cases:
      - base ends with 'TicketID='  -> append number
      - base has 'TicketID=<value>' -> replace value
      - base has no TicketID        -> add '?TicketID=<id>' (or '&TicketID=' if already has params)
    Ensures no duplicate slashes and uses digits only for the id.
    """
    if not base:
        return None
    tid = _extract_digits(ticket_number, parent_id)
    if not tid:
        return None

    b = base.rstrip("/")

    # base already ends with TicketID=
    if re.search(r"TicketID=$", b, flags=re.I):
        return f"{b}{tid}"
    
    # base already has TicketID=... somewhere
    if re.search(r"TicketID=", b, flags=re.I):
        return re.sub(r"(TicketID=)[^&]*", rf"\1{tid}", b, flags=re.I)

    # base has no TicketID parameter -> add it
    sep = "&" if ("?" in b and not b.endswith("?")) else "?"
    return f"{b}{sep}TicketID={tid}"

def mediawiki_url(base: str, title: Optional[str]) -> Optional[str]:
    """
    Build MediaWiki page URL by encoding the title (spaces->underscores).
    """
    if not base or not title:
        return None
    enc = quote(title.replace(" ", "_"), safe=":_-().")
    sep = "" if base.endswith("/") else "/"
    return f"{base}{sep}{enc}"
