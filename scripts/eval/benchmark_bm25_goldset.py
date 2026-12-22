from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from benchmark_retrieval_goldset import hit_matches_expected, reciprocal_rank


def load_gold(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return [data]
        if isinstance(data, list):
            return data
    except Exception:
        pass

    return [json.loads(line) for line in text.splitlines() if line.strip()]


def fts5_safe(q: str) -> str:
    q = (q or "").strip()
    q = re.sub(r"[^\w\s.\-@]", " ", q)
    q = " ".join(q.split())

    terms = []
    for tok in q.split():
        tok = tok.strip()
        if not tok:
            continue
        if any(ch in tok for ch in (".", "-", "_", "@")):
            terms.append(f'"{tok}"')
        else:
            terms.append(tok)

    if not terms:
        return ""

    if len(terms) <= 6:
        return " AND ".join(terms)

    return " OR ".join(terms)


def payload_from_row(row: sqlite3.Row) -> Dict[str, Any]:
    try:
        payload = json.loads(row["meta_json"] or "{}")
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}

    payload.setdefault("title", row["title"])
    payload.setdefault("text", row["text"])
    payload.setdefault("source", row["source"])
    payload.setdefault("id", row["doc_id"])
    payload.setdefault("url", row["url"])
    payload.setdefault("ticket_number", row["ticket_number"])

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25/exact-ticket benchmark against retrieval goldset.")
    parser.add_argument("--goldset", default="data/eval/retrieval_goldset.jsonl")
    parser.add_argument("--db", default="data/eval/lexical/bench_sample_50mb.lexical.sqlite")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", default="data/eval/retrieval_benchmark_results.sample_50mb.bm25_exact.json")
    parser.add_argument("--print-query", action="store_true", help="Print query text in terminal output")
    parser.add_argument("--save-query", action="store_true", help="Save query text in JSON output")
    args = parser.parse_args()

    goldset = load_gold(Path(args.goldset))

    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row

    per_query = []
    hits5 = 0
    hits10 = 0
    mrr10 = 0.0

    for item in goldset:
        qid = item["id"]
        query = item["query"]
        expected = item.get("expected") or {}

        rows = []
        retrieval_mode = "bm25"
        fts_q = ""

        ticket_match = re.search(r"\b\d{10,}\b", query)

        if ticket_match:
            ticket_number = ticket_match.group(0)
            retrieval_mode = "exact_ticket_number"
            fts_q = f"EXACT_TICKET_NUMBER:{ticket_number}"

            rows = con.execute(
                """
                SELECT title, text, ticket_number, source, doc_id, url, meta_json, 0.0 AS bm25_score
                FROM docs_fts
                WHERE ticket_number = ?
                LIMIT ?
                """,
                (ticket_number, args.limit),
            ).fetchall()
        else:
            fts_q = fts5_safe(query)
            if fts_q:
                try:
                    rows = con.execute(
                        """
                        SELECT title, text, ticket_number, source, doc_id, url, meta_json, bm25(docs_fts) AS bm25_score
                        FROM docs_fts
                        WHERE docs_fts MATCH ?
                        ORDER BY bm25_score
                        LIMIT ?
                        """,
                        (fts_q, args.limit),
                    ).fetchall()
                except Exception as e:
                    print(f"BM25_ERROR | {qid} | {e}")
                    rows = []

        matched_rank = None
        matched_reasons = []
        top_preview = []

        for rank, row in enumerate(rows, start=1):
            payload = payload_from_row(row)

            top_preview.append(
                {
                    "rank": rank,
                    "bm25_score": float(row["bm25_score"]),
                    "source": payload.get("source"),
                    "ticket_number": payload.get("ticket_number"),
                    "title": payload.get("title"),
                    "id": payload.get("id"),
                }
            )

            matched, reasons = hit_matches_expected(payload, expected)
            if matched:
                matched_rank = rank
                matched_reasons = reasons
                break

        hit5 = matched_rank is not None and matched_rank <= 5
        hit10 = matched_rank is not None and matched_rank <= 10
        rr10 = reciprocal_rank(matched_rank, cutoff=10)

        hits5 += int(hit5)
        hits10 += int(hit10)
        mrr10 += rr10

        status = "OK" if hit10 else "MISS"

        if args.print_query:
            print(f"{status} | {qid} | rank={matched_rank} | hit@5={hit5} | hit@10={hit10} | mode={retrieval_mode} | query={query}")
        else:
            print(f"{status} | {qid} | rank={matched_rank} | hit@5={hit5} | hit@10={hit10} | mode={retrieval_mode}")

        row_out = {
            "id": qid,
            "matched_rank": matched_rank,
            "hit@5": hit5,
            "hit@10": hit10,
            "rr@10": round(rr10, 4),
            "matched_reasons": matched_reasons,
            "top_preview": top_preview[:3],
            "retrieval_mode": retrieval_mode,
            "fts_query": fts_q,
        }

        if args.save_query:
            row_out["query"] = query

        per_query.append(row_out)

    n = len(goldset)

    summary = {
        "name": "bm25_exact_ticket",
        "db": args.db,
        "queries": n,
        "recall@5": round(hits5 / n, 4) if n else 0.0,
        "recall@10": round(hits10 / n, 4) if n else 0.0,
        "mrr@10": round(mrr10 / n, 4) if n else 0.0,
        "per_query": per_query,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nSummary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_query"}, indent=2, ensure_ascii=False))
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
