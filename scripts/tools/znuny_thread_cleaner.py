# scripts/tools/znuny_thread_cleaner.py
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Tuple


_REPLY_HEADER_PATTERNS = [
    # English
    r"^On .+ wrote:\s*$",
    r"^On .+, .+ wrote:\s*$",
    r"^From:\s+.+$",
    r"^Sent:\s+.+$",
    r"^To:\s+.+$",
    r"^Cc:\s+.+$",
    r"^Subject:\s+.+$",

    # Italian / German common mail headers
    r"^Il .+ ha scritto:\s*$",
    r"^Am .+ schrieb .+:\s*$",
    r"^Von:\s+.+$",
    r"^Gesendet:\s+.+$",
    r"^An:\s+.+$",
    r"^Betreff:\s+.+$",
    r"^Da:\s+.+$",
    r"^Inviato:\s+.+$",
    r"^A:\s+.+$",
    r"^Oggetto:\s+.+$",
]

_SIGNATURE_START_PATTERNS = [
    r"^--\s*$",
    r"^--\s+.*$",
    r"^Best regards[,!]*\s*$",
    r"^Kind regards[,!]*\s*$",
    r"^Regards[,!]*\s*$",
    r"^Thanks[,!]*\s*$",
    r"^Thank you[,!]*\s*$",
    r"^Many thanks[,!]*\s*$",
    r"^Mit freundlichen Grüßen[,!]*\s*$",
    r"^Freundliche Grüße[,!]*\s*$",
    r"^Viele Grüße[,!]*\s*$",
    r"^Cordiali saluti[,!]*\s*$",
    r"^Distinti saluti[,!]*\s*$",
    r"^Saluti[,!]*\s*$",
]

_FOOTER_PATTERNS = [
    r"confidentiality notice",
    r"this e-mail and any attachments",
    r"this email and any attachments",
    r"intended only for the recipient",
    r"if you are not the intended recipient",
    r"please consider the environment",
    r"before printing this email",
    r"informativa privacy",
    r"ai sensi del regolamento",
    r"regolamento ue 2016/679",
    r"gdpr",
    r"riservatezza",
    r"questo messaggio.*destinatario",
    r"le informazioni contenute.*riservate",
    r"disclaimer",
]

_SYSTEM_MESSAGE_PATTERNS = [
    r"^Ticket\s+#?\d+.*has been assigned to.*$",
    r"^Ticket\s+#?\d+.*has been moved to.*$",
    r"^Ticket\s+#?\d+.*has been closed.*$",
    r"^Ticket\s+#?\d+.*has been reopened.*$",
    r"^Ticket\s+#?\d+.*changed state.*$",
    r"^State changed from .+ to .+$",
    r"^Owner changed from .+ to .+$",
    r"^Queue changed from .+ to .+$",
    r"^Priority changed from .+ to .+$",
    r"^Customer changed from .+ to .+$",
    r"^Automatic follow-up.*$",
    r"^Auto-?generated.*$",
    r"^This is an automatically generated.*$",
]

_ORIGINAL_MESSAGE_SEPARATORS = [
    r"^-{2,}\s*Original Message\s*-{2,}$",
    r"^-{2,}\s*Messaggio originale\s*-{2,}$",
    r"^-{2,}\s*Ursprüngliche Nachricht\s*-{2,}$",
    r"^_{5,}$",
    r"^-{5,}$",
]


def _strip_html_to_text(text: str) -> str:
    """
    Convert HTML-ish ticket body to readable plain text.
    Keeps line breaks around block-like tags.
    """
    if not text:
        return ""

    text = html.unescape(str(text))

    # Preserve line boundaries before removing tags.
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</p\s*>", "\n", text)
    text = re.sub(r"(?i)</div\s*>", "\n", text)
    text = re.sub(r"(?i)</li\s*>", "\n", text)

    # Remove script/style blocks.
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)

    # Remove remaining HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    return text


def _normalize_lines(text: str) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(line)

    return lines


def _matches_any(line: str, patterns: List[str]) -> bool:
    return any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in patterns)


def _remove_quoted_reply_blocks(lines: List[str]) -> Tuple[List[str], int]:
    """
    Remove:
    - lines beginning with >
    - content after reply headers like "On ... wrote:"
    - content after original-message separators
    """
    cleaned: List[str] = []
    removed = 0
    in_quoted_block = False

    for line in lines:
        stripped = line.strip()

        if not stripped:
            if not in_quoted_block:
                cleaned.append("")
            continue

        # Quoted lines: > previous message
        if stripped.startswith(">"):
            removed += 1
            in_quoted_block = True
            continue

        # Reply header usually means everything after is old thread.
        if _matches_any(stripped, _REPLY_HEADER_PATTERNS):
            removed += 1
            break

        if _matches_any(stripped, _ORIGINAL_MESSAGE_SEPARATORS):
            removed += 1
            break

        # If we were inside a quoted block and now line is normal again,
        # allow normal content only if it looks like a real new sentence.
        in_quoted_block = False
        cleaned.append(line)

    return cleaned, removed


def _remove_signature_and_footer(lines: List[str]) -> Tuple[List[str], int]:
    """
    Remove signature/footer from the first strong signature/footer marker.
    This is intentionally conservative: it only cuts when the marker appears
    after some real content.
    """
    if not lines:
        return [], 0

    cut_at = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        has_previous_content = any(x.strip() for x in lines[:i])

        if has_previous_content and _matches_any(stripped, _SIGNATURE_START_PATTERNS):
            cut_at = i
            break

        if has_previous_content and _matches_any(stripped.lower(), _FOOTER_PATTERNS):
            cut_at = i
            break

    if cut_at is None:
        return lines, 0

    return lines[:cut_at], len(lines) - cut_at


def _remove_system_messages(lines: List[str]) -> Tuple[List[str], int]:
    cleaned: List[str] = []
    removed = 0

    for line in lines:
        stripped = line.strip()

        if stripped and _matches_any(stripped, _SYSTEM_MESSAGE_PATTERNS):
            removed += 1
            continue

        cleaned.append(line)

    return cleaned, removed


def _collapse_blank_lines(lines: List[str]) -> str:
    text = "\n".join(lines)

    # Remove repeated empty lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove repeated spaces.
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def clean_znuny_message_text(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Clean one human/message body before ticket-level chunking.

    Removes:
    - quoted old replies
    - reply headers
    - signatures
    - legal/confidentiality footers
    - auto-generated system messages

    Preserves:
    - the current human-authored request/reply
    - technical values, IPs, hostnames, errors, commands
    """
    stats = {
        "removed_quoted_lines_or_blocks": 0,
        "removed_signature_footer_lines": 0,
        "removed_system_lines": 0,
    }

    text = _strip_html_to_text(text)
    lines = _normalize_lines(text)

    lines, n = _remove_system_messages(lines)
    stats["removed_system_lines"] += n

    lines, n = _remove_quoted_reply_blocks(lines)
    stats["removed_quoted_lines_or_blocks"] += n

    lines, n = _remove_signature_and_footer(lines)
    stats["removed_signature_footer_lines"] += n

    cleaned = _collapse_blank_lines(lines)

    return cleaned, stats


def clean_znuny_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean a JSON record that has a text/body field.
    Preserves original metadata.
    """
    out = dict(record)

    original_text = (
        out.get("text")
        or out.get("body")
        or out.get("article_body")
        or out.get("message")
        or ""
    )

    cleaned, stats = clean_znuny_message_text(str(original_text))

    out["text"] = cleaned

    meta = dict(out.get("meta") or {})
    meta["znuny_cleaning"] = stats
    out["meta"] = meta

    return out