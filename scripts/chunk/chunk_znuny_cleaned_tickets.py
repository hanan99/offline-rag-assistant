#!/usr/bin/env python3
# scripts/chunk/chunk_znuny_cleaned_tickets.py
"""
python scripts/chunk/chunk_znuny_cleaned_tickets.py \
  --in data/export/clean/znuny_cleaned_2026-08-24.jsonl \
  --out data/export/Chunked/znuny_chunked_2026-08-24.jsonl \
  --max-tokens 600

"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def estimate_tokens(text: str) -> int:
    """
    Lightweight token estimate for ticket chunking decisions.
    Good enough for deciding whether a ticket thread is small or large.
    """
    if not text:
        return 0
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)

HOSTNAME_RE = re.compile(
    r"\b(?=.{3,253}\b)(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[A-Za-z]{2,}\b"
)

INTERNAL_HOST_RE = re.compile(
    r"\b[a-zA-Z][a-zA-Z0-9-]{2,}(?:-[a-zA-Z0-9]+)*(?:\d{1,3})?\b"
)

SOFTWARE_VERSION_RE = re.compile(
    r"\b(?:v(?:ersion)?\s*)?\d+(?:\.\d+){1,4}(?:[-_][A-Za-z0-9]+)?\b",
    flags=re.IGNORECASE,
)


RESOLUTION_MARKERS = [
    "resolution",
    "workaround",
    "closed successful",
    "chiuso con successo",
    "risolto",
    "risolta",
    "soluzione",
    "work-around",
    "corretto",
    "corretta",
    "abbiamo risolto",
    "si è risolto",
    "ticket chiuso",
]


PROBLEM_MARKERS = [
    "problem",
    "issue",
    "request",
    "error",
    "failure",
    "fails",
    "not working",
    "problema",
    "richiesta",
    "errore",
    "non funziona",
    "segnala",
    "segnalazione",
]



def is_alert_digest_ticket(records: List[Dict[str, Any]], thread: str) -> bool:
    """
    Detect automated alert digest tickets.

    These are usually long operational reports, not normal human
    problem/resolution threads. They should not create a fake
    resolution_workaround chunk just because they contain words like
    'resolved alerts'.
    """
    title = " ".join(str(r.get("title") or "") for r in records).lower()
    text_l = (thread or "").lower()

    return (
        "email digest" in title
        or (
            "total unresolved alerts" in text_l
            and "detailed list of unresolved alerts" in text_l
        )
        or (
            "new alerts(last 24 hrs)" in text_l
            and "auto resolved alerts" in text_l
        )
    )


def load_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                log(f"[warn] invalid JSON at line {line_no}: {e}")
                continue

            if isinstance(obj, dict):
                yield obj


def normalize_space(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def dedupe_preserve_order(parts: List[str]) -> List[str]:
    """
    Remove duplicated article/chunk text inside one ticket.
    This helps when email threading duplicated old messages.
    """
    seen = set()
    out = []

    for part in parts:
        cleaned = normalize_space(part)
        if not cleaned:
            continue

        key = re.sub(r"\s+", " ", cleaned).lower()
        if key in seen:
            continue

        seen.add(key)
        out.append(cleaned)

    return out


def get_ticket_key(obj: Dict[str, Any]) -> str:
    return str(
        obj.get("ticket_id")
        or obj.get("parent_id")
        or obj.get("ticket_number")
        or obj.get("id")
        or ""
    )


def sort_key(obj: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    Best-effort order for records inside the same ticket.
    """
    return (
        str(obj.get("created") or obj.get("created_date") or ""),
        str(obj.get("page_id") or ""),
        str((obj.get("meta") or {}).get("chunk_index") or obj.get("chunk_index") or ""),
    )


def extract_mentions(text: str) -> Dict[str, List[str]]:
    ips = sorted(set(IP_RE.findall(text or "")))

    raw_dotted = HOSTNAME_RE.findall(text or "")
    hostnames = []

    bad_dotted_suffixes = {
        "upon", "contains", "therefore", "because", "however", "please",
        "thanks", "regards", "alert", "alerts", "ngt"
    }

    for h in raw_dotted:
        h_clean = h.strip(".,;:()[]{}<>")
        parts = h_clean.split(".")

        if len(parts) < 2:
            continue

        tld = parts[-1].lower()

        # Reject sentence fragments like regenerated.Upon or cluster.NGT.
        if tld in bad_dotted_suffixes:
            continue

        # Keep likely real domains/FQDNs.
        if (
            tld in {"it", "com", "net", "org", "local", "lan", "internal", "corp"}
            or len(parts) >= 3
        ):
            hostnames.append(h_clean)

    stop = {
        "hello", "thanks", "regards", "ticket", "state", "queue", "subject",
        "error", "problem", "request", "created", "closed", "open",
        "ciao", "grazie", "saluti", "problema", "richiesta",
    }

    internal_hosts = []
    for m in INTERNAL_HOST_RE.findall(text or ""):
        m = m.strip(".,;:()[]{}<>")
        ml = m.lower()

        if ml in stop:
            continue

        # Reject serial/asset/alert IDs.
        if re.fullmatch(r"[A-Z]{1,3}\d{3,}[A-Z0-9]*", m):
            continue

        # Reject generic hyphenated English/product phrases.
        if ml in {
            "application-consistent",
            "cvm-guest",
            "auto-resolved",
            "manually-resolved",
            "release-fraser-2024",
        }:
            continue

        # Keep only stronger infrastructure-like names.
        looks_like_host = (
            ml.startswith((
                "srv-", "server-", "host-", "fw-", "vpn-", "dc-", "db-",
                "web-", "app-", "nas-", "sw-", "switch-", "prd-", "prod-",
                "test-", "dev-", "vm-", "esx-", "esxi-"
            ))
            or re.search(r"(?:^|-)srv\d*$", ml)
            or re.search(r"(?:^|-)vm\d*$", ml)
            or re.search(r"(?:^|-)db\d*$", ml)
        )

        if looks_like_host:
            internal_hosts.append(m)

    versions = sorted(set(SOFTWARE_VERSION_RE.findall(text or "")))

    return {
        "mentioned_ips": ips,
        "mentioned_hostnames": sorted(set(hostnames + internal_hosts)),
        "mentioned_software_versions": versions,
    }

def first_non_empty(records: List[Dict[str, Any]], keys: List[str]) -> Optional[Any]:
    for record in records:
        for key in keys:
            value = record.get(key)
            if value not in (None, ""):
                return value
    return None


def meta_first_non_empty(records: List[Dict[str, Any]], keys: List[str]) -> Optional[Any]:
    for record in records:
        meta = record.get("meta") or {}
        if not isinstance(meta, dict):
            continue

        for key in keys:
            value = meta.get(key)
            if value not in (None, ""):
                return value
    return None


def build_ticket_thread(records: List[Dict[str, Any]]) -> str:
    parts = []

    for record in sorted(records, key=sort_key):
        text = normalize_space(str(record.get("text") or ""))
        if text:
            parts.append(text)

    parts = dedupe_preserve_order(parts)
    return "\n\n---\n\n".join(parts).strip()


def find_resolution_start(text: str) -> Optional[int]:
    """
    Best-effort split point for long tickets.
    Finds the first resolution marker after the first third of the thread.
    """
    if not text:
        return None

    lower = text.lower()
    min_pos = max(0, len(text) // 3)

    candidates = []
    for marker in RESOLUTION_MARKERS:
        idx = lower.find(marker.lower(), min_pos)
        if idx >= 0:
            candidates.append(idx)

    if not candidates:
        return None

    pos = min(candidates)

    # Move to the beginning of the paragraph containing the marker.
    paragraph_start = text.rfind("\n\n", 0, pos)
    if paragraph_start >= 0:
        return paragraph_start + 2

    line_start = text.rfind("\n", 0, pos)
    if line_start >= 0:
        return line_start + 1

    return pos


def split_problem_resolution(text: str) -> Tuple[str, str, bool]:
    """
    Split a long ticket into problem/request and resolution/workaround.

    Returns:
    - problem text
    - second text
    - has_real_resolution

    Important:
    If no resolution marker is found, we still split the long ticket for size,
    but we do NOT call the second part resolution_workaround.
    """
    text = normalize_space(text)
    if not text:
        return "", "", False

    split_at = find_resolution_start(text)
    has_real_resolution = split_at is not None

    if split_at is None:
        # Fallback: split at nearest paragraph after the middle.
        # This is only a size split, not a semantic resolution split.
        mid = len(text) // 2
        after = text.find("\n\n", mid)
        before = text.rfind("\n\n", 0, mid)

        if after != -1:
            split_at = after + 2
        elif before != -1:
            split_at = before + 2
        else:
            split_at = mid

    problem = text[:split_at].strip()
    second = text[split_at:].strip()

    return problem, second, has_real_resolution


def split_text_by_token_budget(
    text: str,
    max_tokens: int,
    overlap_tokens: int = 80,
) -> List[str]:
    """
    Product-safe token-window splitter.

    Guarantees:
    - no silent truncation
    - every output chunk is approximately <= max_tokens
    - every split path uses overlap
    - paragraph structure is preferred when possible
    - huge paragraphs/lines are still split with overlap
    """
    text = normalize_space(text)
    if not text:
        return []

    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")

    overlap_tokens = max(0, min(int(overlap_tokens), max_tokens // 2))

    token_re = re.compile(r"\S+", flags=re.UNICODE)


    def tokenize(s: str) -> List[str]:
        return token_re.findall(s or "")


    def take_token_slice(
        source_text: str,
        start_token: int,
        end_token: int,
    ) -> str:
        """
        Return a token-range by slicing the ORIGINAL text.

        This preserves technical values exactly, including:
        - ISO timestamps
        - IP addresses
        - software versions
        - hostnames
        - URLs
        - paths
        """
        matches = list(token_re.finditer(source_text or ""))

        if not matches:
            return ""

        start_token = max(0, start_token)
        end_token = min(end_token, len(matches))

        if start_token >= end_token:
            return ""

        char_start = matches[start_token].start()
        char_end = matches[end_token - 1].end()

        return source_text[char_start:char_end].strip()

    def window_text(source_text: str) -> List[str]:
        matches = list(token_re.finditer(source_text or ""))

        if not matches:
            return []

        step = max_tokens - overlap_tokens
        if step <= 0:
            step = max_tokens

        windows = []

        start = 0

        while start < len(matches):
            end = min(start + max_tokens, len(matches))

            part = take_token_slice(
                source_text,
                start,
                end,
            )

            if part:
                windows.append(part)

            if end >= len(matches):
                break

            start += step

        return windows

    # First try paragraph-aware packing.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: List[str] = []
    current_paragraphs: List[str] = []
    current_tokens: List[str] = []

    def flush_current() -> None:
        nonlocal current_paragraphs, current_tokens

        if not current_paragraphs:
            return

        chunk = "\n\n".join(current_paragraphs).strip()
        if chunk:
            chunks.append(chunk)

        if overlap_tokens > 0:
            chunk_token_count = len(tokenize(chunk))

            overlap_text = take_token_slice(
                chunk,
                max(0, chunk_token_count - overlap_tokens),
                chunk_token_count,
            )

            if overlap_text:
                current_paragraphs = [overlap_text]
                current_tokens = tokenize(overlap_text)
            else:
                current_paragraphs = []
                current_tokens = []

    for paragraph in paragraphs:
        paragraph_tokens = tokenize(paragraph)

        if not paragraph_tokens:
            continue

        # Huge paragraph: flush existing normal content, then use sliding token windows.
        if len(paragraph_tokens) > max_tokens:
            flush_current()

            for part in window_text(paragraph):
                chunks.append(part)

            current_paragraphs = []
            current_tokens = []
            continue

        if current_tokens and len(current_tokens) + len(paragraph_tokens) > max_tokens:
            flush_current()

        current_paragraphs.append(paragraph)
        current_tokens.extend(paragraph_tokens)

    flush_current()

    # Safety validation: if anything is still too large, force token windows.
    final_chunks: List[str] = []
    for chunk in chunks:
        toks = tokenize(chunk)
        if len(toks) <= max_tokens:
            final_chunks.append(chunk)
        else:
            final_chunks.extend(window_text(chunk))

    return [c for c in final_chunks if c.strip()]



def prefix_for_ticket(
    title: str,
    ticket_number: Any,
    ticket_id: Any,
    customer_id: Any,
    queue: Any,
    status: Any,
    owner: Any,
    owner_name: Any,
    created: Any,
    changed: Any,
    chunk_type: str,
) -> str:
    parts = []

    if title:
        parts.append(f"Ticket title: {title}")
    if ticket_number:
        parts.append(f"Ticket number: {ticket_number}")
    if ticket_id:
        parts.append(f"Ticket ID: {ticket_id}")
    if customer_id:
        parts.append(f"Customer ID: {customer_id}")
    if queue:
        parts.append(f"Queue: {queue}")
    if status:
        parts.append(f"Status: {status}")
    if owner:
        parts.append(f"Owner: {owner}")
    if owner_name:
        parts.append(f"Owner Name: {owner_name}")
    if created:
        parts.append(f"Created: {created}")
    if changed:
        parts.append(f"Changed: {changed}")

    parts.append(f"Chunk type: {chunk_type}")

    return "\n".join(parts)


def build_output_record(
    records: List[Dict[str, Any]],
    text: str,
    chunk_index: int,
    chunk_total: int,
    ticket_chunk_type: str,
    max_tokens: int,
    overlap_tokens: int,
) -> Dict[str, Any]:
    first = records[0]

    ticket_id = first_non_empty(records, ["ticket_id"])
    ticket_number = first_non_empty(records, ["ticket_number"])
    parent_id = first_non_empty(records, ["parent_id"]) or f"zn:{ticket_id}"
    title = first_non_empty(records, ["title"]) or f"Ticket {ticket_number or ticket_id}"

    created_date = first_non_empty(records, ["created", "created_date"])
    changed_date = (
        first_non_empty(records, ["changed"])
        or meta_first_non_empty(records, ["changed"])
    )

    customer_id = (
        first_non_empty(records, ["customer_id"])
        or meta_first_non_empty(records, ["customer_id"])
    )

    owner = (
        first_non_empty(records, ["owner"])
        or meta_first_non_empty(records, ["owner"])
    )

    owner_name = (
        first_non_empty(records, ["owner_name"])
        or meta_first_non_empty(records, ["owner_name"])
    )
    resolved_date = first_non_empty(records, ["resolved_date", "closed_date", "close_time"])

    queue = (
        first_non_empty(records, ["category", "queue"])
        or meta_first_non_empty(records, ["queue", "category"])
    )

    status = (
        first_non_empty(records, ["status", "state"])
        or meta_first_non_empty(records, ["status", "state"])
    )

    assigned_agent = (
        first_non_empty(records, ["assigned_agent", "owner"])
        or meta_first_non_empty(records, ["assigned_agent", "owner", "agent"])
    )


    url = first_non_empty(records, ["url", "link"])

    mentions = extract_mentions(text)

    final_text = (
        prefix_for_ticket(
            title=str(title or ""),
            ticket_number=ticket_number,
            ticket_id=ticket_id,
            customer_id=customer_id,
            queue=queue,
            status=status,
            owner=owner,
            owner_name=owner_name,
            created=created_date,
            changed=changed_date,
            chunk_type=ticket_chunk_type,
        )
        + "\n\n"
        + normalize_space(text)
    ).strip()

    out_id = f"zn:{ticket_id or parent_id}#ticket-chunk-{chunk_index:04d}"

    meta = dict(first.get("meta") or {})
    meta.update(
        {
            "content_type": "ticket_thread",
            "ticket_chunk_type": ticket_chunk_type,
            "chunk_index": chunk_index,
            "chunk_total": chunk_total,
            "max_tokens": max_tokens,
            "overlap_tokens": overlap_tokens,
            "category": queue,
            "queue": queue,
            "created_date": created_date,
            "resolved_date": resolved_date,
            "status": status,
            "assigned_agent": assigned_agent,
            **mentions,
        }
    )

    row = {
        "id": out_id,
        "source": "znuny",
        "parent_id": parent_id,
        "ticket_id": ticket_id,
        "ticket_number": ticket_number,
        "title": title,

        "customer_id": customer_id,
        "owner": owner,
        "owner_name": owner_name,
        "changed": changed_date,

        "text": final_text,
        "content_type": "ticket_thread",
        "ticket_chunk_type": ticket_chunk_type,
        "created": created_date,
        "created_date": created_date,
        "resolved_date": resolved_date,
        "status": status,
        "category": queue,
        "queue": queue,
        "assigned_agent": assigned_agent,
        "mentioned_ips": mentions["mentioned_ips"],
        "mentioned_hostnames": mentions["mentioned_hostnames"],
        "mentioned_software_versions": mentions["mentioned_software_versions"],
        "chunk_index": chunk_index,
        "chunk_total": chunk_total,
        "record_type": "znuny_ticket_chunk",
        "meta": meta,
        "url": url,
    }

    return row



def chunk_ticket_records(
    records: List[Dict[str, Any]],
    max_tokens: int,
    overlap_tokens: int,
) -> List[Dict[str, Any]]:
    thread = build_ticket_thread(records)

    if not thread:
        return []

    semantic_parts: List[Tuple[str, str]] = []

    if estimate_tokens(thread) <= max_tokens:
        semantic_parts.append(("full_thread", thread))
    else:
        problem, second, has_real_resolution = split_problem_resolution(thread)

        if is_alert_digest_ticket(records, thread):
            has_real_resolution = False

        if problem:
            semantic_parts.append(("problem_request", problem))

        if second:
            if has_real_resolution:
                semantic_parts.append(("resolution_workaround", second))
            else:
                semantic_parts.append(("additional_context", second))

        if not semantic_parts:
            semantic_parts.append(("full_thread", thread))

    final_parts: List[Tuple[str, str]] = []

    for semantic_type, semantic_text in semantic_parts:
        subchunks = split_text_by_token_budget(
            semantic_text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        if not subchunks:
            continue

        for sub_idx, sub_text in enumerate(subchunks, start=1):
            if len(subchunks) == 1:
                chunk_type = semantic_type
            else:
                chunk_type = f"{semantic_type}_part_{sub_idx:04d}"

            final_parts.append((chunk_type, sub_text))

    if not final_parts:
        return []

    total = len(final_parts)

    return [
        build_output_record(
            records=records,
            text=chunk_text,
            chunk_index=i,
            chunk_total=total,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            ticket_chunk_type=chunk_type,
        )
        for i, (chunk_type, chunk_text) in enumerate(final_parts, start=1)
    ]

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Group cleaned Znuny records by ticket and chunk into full/problem/resolution chunks."
    )
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=600)
    parser.add_argument("--overlap-tokens", type=int, default=80)
    args = parser.parse_args()

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    log(f"[load] input={args.input_path}")
    for obj in load_jsonl(args.input_path):
        key = get_ticket_key(obj)
        if not key:
            continue
        groups[key].append(obj)

    log(f"[load] ticket_groups={len(groups)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    tickets_done = 0
    chunks_written = 0
    full_thread_count = 0
    split_ticket_count = 0

    with open(args.out, "w", encoding="utf-8") as out_f:
        for key, records in groups.items():
            chunks = chunk_ticket_records(
                records,
                max_tokens=args.max_tokens,
                overlap_tokens=args.overlap_tokens,
            )

            if not chunks:
                continue

            if len(chunks) == 1:
                full_thread_count += 1
            else:
                split_ticket_count += 1

            for chunk in chunks:
                out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                chunks_written += 1

            tickets_done += 1

            if tickets_done % 1000 == 0:
                log(
                    f"[progress] tickets_done={tickets_done}/{len(groups)} "
                    f"chunks_written={chunks_written}"
                )

    log(f"[done] tickets_done={tickets_done}")
    log(f"[done] chunks_written={chunks_written}")
    log(f"[stats] full_thread_tickets={full_thread_count}")
    log(f"[stats] split_tickets={split_ticket_count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())