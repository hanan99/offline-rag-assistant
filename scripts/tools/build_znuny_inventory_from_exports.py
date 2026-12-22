#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    """
    Reads a JSONL file line by line and yields dict rows.
    Skips empty or invalid lines.
    """
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as e:
                log(f"WARNING invalid JSON in {path} line {line_no}: {e}")
                continue

            if not isinstance(row, dict):
                log(f"WARNING non-dict JSON in {path} line {line_no}")
                continue

            yield row


def normalize_ext(filename: str) -> str:
    """
    Returns normalized lowercase extension or <no_ext>.
    """
    ext = Path(filename or "").suffix.lower()
    return ext if ext else "<no_ext>"


def safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    """
    Writes a small CSV report.
    """
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets-jsonl", required=True, help="Merged Znuny tickets JSONL")
    ap.add_argument("--attachments-manifest", required=True, help="Znuny attachment manifest JSONL")
    ap.add_argument("--summary-out", required=True, help="Output summary JSON")
    ap.add_argument("--by-ext-csv", default=None, help="Optional CSV report by extension")
    ap.add_argument("--by-mime-csv", default=None, help="Optional CSV report by MIME type")
    ap.add_argument("--top-tickets-csv", default=None, help="Optional CSV report for tickets with most attachments")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.summary_out), exist_ok=True)
    if args.by_ext_csv:
        os.makedirs(os.path.dirname(args.by_ext_csv), exist_ok=True)
    if args.by_mime_csv:
        os.makedirs(os.path.dirname(args.by_mime_csv), exist_ok=True)
    if args.top_tickets_csv:
        os.makedirs(os.path.dirname(args.top_tickets_csv), exist_ok=True)

    log("Reading ticket export...")
    tickets_by_id: dict[int, dict[str, Any]] = {}
    queue_counter: Counter[str] = Counter()
    state_counter: Counter[str] = Counter()

    for row in iter_jsonl(args.tickets_jsonl):
        ticket_id = safe_int(row.get("ticket_id"))
        if ticket_id is None:
            continue

        if ticket_id in tickets_by_id:
            continue

        meta = row.get("meta") or {}
        queue = meta.get("queue", "") if isinstance(meta, dict) else ""
        state = meta.get("state", "") if isinstance(meta, dict) else ""

        tickets_by_id[ticket_id] = {
            "ticket_id": ticket_id,
            "ticket_number": row.get("ticket_number"),
            "title": row.get("title"),
            "created": row.get("created"),
            "queue": queue,
            "state": state,
            "url": row.get("url"),
        }

        queue_counter[queue or "<no_queue>"] += 1
        state_counter[state or "<no_state>"] += 1

    total_tickets = len(tickets_by_id)
    log(f"Loaded {total_tickets} unique tickets")

    log("Reading attachment manifest...")
    ext_counter: Counter[str] = Counter()
    mime_counter: Counter[str] = Counter()
    attachment_count_by_ticket: Counter[int] = Counter()
    attachment_count_by_queue: Counter[str] = Counter()
    attachment_count_by_state: Counter[str] = Counter()
    tickets_with_attachments: set[int] = set()
    articles_with_attachments: set[str] = set()
    filenames_counter: Counter[str] = Counter()

    total_attachments = 0
    total_known_size_bytes = 0
    attachments_with_known_size = 0

    for row in iter_jsonl(args.attachments_manifest):
        total_attachments += 1

        ticket_id = safe_int(row.get("ticket_id"))
        article_id = row.get("article_id")
        filename = row.get("filename") or ""
        ext = row.get("extension") or normalize_ext(filename)
        mime = row.get("content_type") or "<no_mime>"
        filesize = safe_int(row.get("filesize"))

        ext_counter[ext] += 1
        mime_counter[mime] += 1
        filenames_counter[filename or "<no_name>"] += 1

        if filesize is not None:
            total_known_size_bytes += filesize
            attachments_with_known_size += 1

        if ticket_id is not None:
            tickets_with_attachments.add(ticket_id)
            attachment_count_by_ticket[ticket_id] += 1

            ticket_info = tickets_by_id.get(ticket_id, {})
            q = ticket_info.get("queue", "") or row.get("queue") or "<no_queue>"
            s = ticket_info.get("state", "") or row.get("state") or "<no_state>"
            attachment_count_by_queue[q] += 1
            attachment_count_by_state[s] += 1

        if article_id is not None:
            articles_with_attachments.add(str(article_id))

    tickets_without_attachments = set(tickets_by_id.keys()) - tickets_with_attachments

    avg_attachments_per_ticket_with_attachments = (
        total_attachments / len(tickets_with_attachments)
        if tickets_with_attachments else 0.0
    )
    avg_attachments_per_ticket_overall = (
        total_attachments / total_tickets
        if total_tickets else 0.0
    )

    top_tickets = []
    for ticket_id, count in attachment_count_by_ticket.most_common(100):
        info = tickets_by_id.get(ticket_id, {})
        top_tickets.append({
            "ticket_id": ticket_id,
            "ticket_number": info.get("ticket_number"),
            "title": info.get("title"),
            "queue": info.get("queue"),
            "state": info.get("state"),
            "created": info.get("created"),
            "url": info.get("url"),
            "attachment_count": count,
        })

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {
            "tickets_jsonl": args.tickets_jsonl,
            "attachments_manifest": args.attachments_manifest,
        },
        "totals": {
            "tickets": total_tickets,
            "tickets_with_attachments": len(tickets_with_attachments),
            "tickets_without_attachments": len(tickets_without_attachments),
            "articles_with_attachments": len(articles_with_attachments),
            "attachments": total_attachments,
            "attachments_with_known_size": attachments_with_known_size,
            "total_known_size_bytes": total_known_size_bytes,
            "avg_attachments_per_ticket_with_attachments": round(avg_attachments_per_ticket_with_attachments, 4),
            "avg_attachments_per_ticket_overall": round(avg_attachments_per_ticket_overall, 4),
        },
        "by_ticket_queue": dict(queue_counter.most_common()),
        "by_ticket_state": dict(state_counter.most_common()),
        "attachments_by_extension": dict(ext_counter.most_common()),
        "attachments_by_content_type": dict(mime_counter.most_common()),
        "attachments_by_queue": dict(attachment_count_by_queue.most_common()),
        "attachments_by_state": dict(attachment_count_by_state.most_common()),
        "most_common_filenames": [
            {"filename": name, "count": count}
            for name, count in filenames_counter.most_common(100)
        ],
        "top_tickets_by_attachment_count": top_tickets,
        "sample_tickets_without_attachments": [
            tickets_by_id[tid] for tid in list(sorted(tickets_without_attachments))[:100]
        ],
    }

    tmp = f"{args.summary_out}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    os.replace(tmp, args.summary_out)

    log(f"Wrote summary JSON to {args.summary_out}")

    if args.by_ext_csv:
        rows = [{"extension": k, "count": v} for k, v in ext_counter.most_common()]
        write_csv(args.by_ext_csv, rows, ["extension", "count"])
        log(f"Wrote extension CSV to {args.by_ext_csv}")

    if args.by_mime_csv:
        rows = [{"content_type": k, "count": v} for k, v in mime_counter.most_common()]
        write_csv(args.by_mime_csv, rows, ["content_type", "count"])
        log(f"Wrote MIME CSV to {args.by_mime_csv}")

    if args.top_tickets_csv:
        write_csv(
            args.top_tickets_csv,
            top_tickets,
            ["ticket_id", "ticket_number", "title", "queue", "state", "created", "url", "attachment_count"],
        )
        log(f"Wrote top tickets CSV to {args.top_tickets_csv}")

    log("Done.")
    

if __name__ == "__main__":
    main()