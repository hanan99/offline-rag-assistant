#!/usr/bin/env python3
# scripts/tools/normalize_final_chunks.py
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional


IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)

HOSTNAME_RE = re.compile(
    r"\b(?=.{3,253}\b)(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[A-Za-z]{2,}\b"
)

SOFTWARE_VERSION_RE = re.compile(
    r"\b(?:v(?:ersion)?\s*)?\d+(?:\.\d+){1,4}(?:[-_][A-Za-z0-9]+)?\b",
    flags=re.IGNORECASE,
)

STALE_MARKERS = [
    "obsolete",
    "deprecated",
    "outdated",
    "archived",
    "non aggiornato",
    "obsoleto",
    "deprecato",
    "vecchio",
    "archiviato",
    "da aggiornare",
]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def load_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                log(f"[warn] invalid JSON at {path}:{line_no}: {e}")
                continue

            if isinstance(obj, dict):
                yield obj


def normalize_source(source: Any) -> str:
    source_s = str(source or "").strip()

    if source_s in {"mediawiki", "wiki", "wiki1", "wiki2", "mediawiki39", "mediawiki2"}:
        return source_s

    if source_s.lower() == "znuny":
        return "znuny"

    return source_s or "unknown"


def extract_ips(text: str) -> List[str]:
    return sorted(set(IP_RE.findall(text or "")))


def extract_hostnames(text: str) -> List[str]:
    """
    Conservative hostname extraction for final payload.
    Keeps FQDNs/domains and avoids obvious sentence fragments.
    Ticket-specific host extraction already happened in the ticket chunker,
    so this is mainly a fallback.
    """
    bad_suffixes = {
        "upon", "contains", "therefore", "because", "however", "please",
        "thanks", "regards", "alert", "alerts", "ngt",
    }

    out = []

    for h in HOSTNAME_RE.findall(text or ""):
        h_clean = h.strip(".,;:()[]{}<>")
        parts = h_clean.split(".")
        if len(parts) < 2:
            continue

        tld = parts[-1].lower()
        if tld in bad_suffixes:
            continue

        if tld in {"it", "com", "net", "org", "local", "lan", "internal", "corp"} or len(parts) >= 3:
            out.append(h_clean)

    return sorted(set(out))


def extract_versions(text: str) -> List[str]:
    return sorted(set(SOFTWARE_VERSION_RE.findall(text or "")))


def as_list(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return sorted(set(str(x).strip() for x in value if str(x).strip()))

    if isinstance(value, str):
        if not value.strip():
            return []
        return [value.strip()]

    return [str(value).strip()] if str(value).strip() else []


def first_value(*values: Any) -> Any:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def detect_stale_flag(obj: Dict[str, Any], text: str) -> bool:
    """
    Best-effort stale detection.
    Later you can replace this with exact MediaWiki template detection if
    the exporter preserves template metadata.
    """
    meta = obj.get("meta") or {}

    for key in ("stale_flag", "is_stale", "deprecated", "archived"):
        if key in obj:
            return bool(obj.get(key))
        if isinstance(meta, dict) and key in meta:
            return bool(meta.get(key))

    haystack = " ".join(
        [
            str(obj.get("title") or ""),
            str(text or "")[:3000],
        ]
    ).lower()

    return any(marker in haystack for marker in STALE_MARKERS)


def infer_content_type(obj: Dict[str, Any]) -> str:
    existing = obj.get("content_type")
    if existing:
        return str(existing)

    source = str(obj.get("source") or "").lower()

    if source == "znuny" or obj.get("ticket_id") or obj.get("ticket_number"):
        return "ticket_thread"

    raw = obj.get("raw_structure")
    if isinstance(raw, dict):
        if raw.get("type") == "mediawiki_config":
            return "config"

        if raw.get("type") == "mediawiki_table":
            table_type = raw.get("table_type")
            if table_type == "key_value_grid":
                return "key_value_table"
            return "grid_table"

    return "prose"


def normalize_record(obj: Dict[str, Any]) -> Dict[str, Any]:
    meta = obj.get("meta") or {}
    if not isinstance(meta, dict):
        meta = {}

    text = str(obj.get("text") or "").strip()

    source = normalize_source(obj.get("source"))
    content_type = infer_content_type(obj)

    # Mention fields: keep existing values first; extract only as fallback.
    mentioned_ips = as_list(
        first_value(obj.get("mentioned_ips"), meta.get("mentioned_ips"))
    )
    if not mentioned_ips:
        mentioned_ips = extract_ips(text)

    mentioned_hostnames = as_list(
        first_value(obj.get("mentioned_hostnames"), meta.get("mentioned_hostnames"))
    )
    if not mentioned_hostnames:
        mentioned_hostnames = extract_hostnames(text)

    mentioned_versions = as_list(
        first_value(
            obj.get("mentioned_software_versions"),
            meta.get("mentioned_software_versions"),
            obj.get("mentioned_versions"),
            meta.get("mentioned_versions"),
        )
    )
    if not mentioned_versions:
        mentioned_versions = extract_versions(text)

    created_date = first_value(
        obj.get("created_date"),
        obj.get("created"),
        obj.get("rev_timestamp"),
        meta.get("created_date"),
        meta.get("created"),
        meta.get("touched"),
    )

    last_modified = first_value(
        obj.get("last_modified"),
        obj.get("rev_timestamp"),
        obj.get("created"),
        meta.get("last_modified"),
        meta.get("touched"),
        meta.get("revision_timestamp"),
    )

    category = first_value(
        obj.get("category"),
        obj.get("queue"),
        meta.get("category"),
        meta.get("queue"),
    )

    status = first_value(
        obj.get("status"),
        obj.get("state"),
        meta.get("status"),
        meta.get("state"),
    )

    assigned_agent = first_value(
        obj.get("assigned_agent"),
        obj.get("owner"),
        meta.get("assigned_agent"),
        meta.get("owner"),
        meta.get("agent"),
    )

    resolved_date = first_value(
        obj.get("resolved_date"),
        obj.get("closed_date"),
        obj.get("close_time"),
        meta.get("resolved_date"),
        meta.get("closed_date"),
        meta.get("close_time"),
    )

    stale_flag = detect_stale_flag(obj, text)

    # Update metadata too, so both top-level payload and meta are consistent.
    meta.update(
        {
            "content_type": content_type,
            "created_date": created_date,
            "last_modified": last_modified,
            "mentioned_ips": mentioned_ips,
            "mentioned_hostnames": mentioned_hostnames,
            "mentioned_software_versions": mentioned_versions,
            "stale_flag": stale_flag,
            "category": category,
            "queue": category,
            "status": status,
            "assigned_agent": assigned_agent,
            "resolved_date": resolved_date,
        }
    )

    out = dict(obj)

    out.update(
        {
            "source": source,
            "title": obj.get("title") or "",
            "text": text,
            "content_type": content_type,
            "url": obj.get("url") or obj.get("link") or "",
            "ticket_number": obj.get("ticket_number"),
            "ticket_id": obj.get("ticket_id"),
            "created_date": created_date,
            "last_modified": last_modified,
            "mentioned_ips": mentioned_ips,
            "mentioned_hostnames": mentioned_hostnames,
            "mentioned_software_versions": mentioned_versions,
            "stale_flag": stale_flag,
            "category": category,
            "queue": category,
            "status": status,
            "assigned_agent": assigned_agent,
            "resolved_date": resolved_date,
            "meta": meta,
        }
    )

    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize final MediaWiki/Znuny chunks into a consistent schema before embedding."
    )
    parser.add_argument(
        "--in",
        dest="input_paths",
        nargs="+",
        required=True,
        help="One or more input JSONL chunk files.",
    )
    parser.add_argument("--out", required=True, help="Output normalized JSONL file.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    total_in = 0
    total_out = 0
    empty_text = 0

    with open(args.out, "w", encoding="utf-8") as out_f:
        for path in args.input_paths:
            log(f"[load] {path}")

            for obj in load_jsonl(path):
                total_in += 1

                normalized = normalize_record(obj)

                if not normalized.get("text", "").strip():
                    empty_text += 1
                    continue

                out_f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                total_out += 1

                if total_out % 50000 == 0:
                    log(f"[progress] written={total_out}")

    log(f"[done] total_in={total_in}")
    log(f"[done] total_out={total_out}")
    log(f"[stats] empty_text_skipped={empty_text}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())