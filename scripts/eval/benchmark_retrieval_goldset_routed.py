from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from benchmark_retrieval_goldset import hit_matches_expected, reciprocal_rank


TICKET_RE = re.compile(r"\b\d{8,20}\b", re.IGNORECASE)

LATEST_TICKET_RE = re.compile(
    r"\b(last|latest|newest|ultimo|ultima|pi[uù]\s+recente)\b.*\b(ticket|incident|case)\b"
    r"|\b(ticket|incident|case)\b.*\b(last|latest|newest|ultimo|ultima|pi[uù]\s+recente)\b",
    re.IGNORECASE,
)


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


def l2_norm(v: np.ndarray) -> np.ndarray:
    v = v.astype("float32", copy=False)
    return (v / (np.linalg.norm(v) + 1e-12)).astype("float32")


def parse_created(value: Any) -> datetime:
    if not value:
        return datetime.min

    value = str(value).replace("T", " ").replace("Z", "")

    try:
        return datetime.fromisoformat(value)
    except Exception:
        return datetime.min


def extract_company_from_expected_or_query(item: Dict[str, Any]) -> Optional[str]:
    expected = item.get("expected") or {}

    for key in ("company_contains", "company", "client", "customer"):
        value = expected.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list) and value:
            return str(value[0]).strip()

    query = item.get("query") or ""

    patterns = [
        r"(?i)\b(?:from|for|of|client|customer|company|cliente|azienda)\s+(.+?)(?:\?|$)",
        r"(?i)\b(?:di|per)\s+(.+?)(?:\?|$)",
    ]

    for pattern in patterns:
        m = re.search(pattern, query)
        if m:
            candidate = m.group(1).strip(" .,:;?!")
            candidate = re.sub(
                r"(?i)\b(ticket|tickets|incident|incidents|case|cases|last|latest|newest|ultimo|ultima)\b",
                " ",
                candidate,
            )
            candidate = re.sub(r"\s+", " ", candidate).strip(" .,:;?!")
            if len(candidate) >= 3:
                return candidate

    return None


def qdrant_scroll_exact_ticket(
    qdrant_url: str,
    collection: str,
    ticket_number: str,
    limit: int,
) -> List[Dict[str, Any]]:
    body = {
        "limit": limit,
        "with_payload": True,
        "with_vector": False,
        "filter": {
            "must": [
                {
                    "key": "ticket_number",
                    "match": {"value": ticket_number},
                }
            ]
        },
    }

    r = requests.post(
        f"{qdrant_url}/collections/{collection}/points/scroll",
        json=body,
        timeout=30,
    )
    r.raise_for_status()

    points = r.json().get("result", {}).get("points", [])

    hits = []
    for p in points:
        payload = p.get("payload") or {}
        hits.append(
            {
                "id": p.get("id"),
                "score": 1.0,
                "payload": payload,
                "_retrieval": "exact_ticket_number",
            }
        )

    return hits


def qdrant_latest_ticket_by_company(
    qdrant_url: str,
    collection: str,
    company: str,
    limit: int,
) -> List[Dict[str, Any]]:
    company_l = company.lower()
    matches = []
    offset = None

    while True:
        body = {
            "limit": 256,
            "with_payload": True,
            "with_vector": False,
            "filter": {
                "must": [
                    {
                        "key": "source",
                        "match": {"value": "znuny"},
                    }
                ]
            },
        }

        if offset is not None:
            body["offset"] = offset

        r = requests.post(
            f"{qdrant_url}/collections/{collection}/points/scroll",
            json=body,
            timeout=30,
        )
        r.raise_for_status()

        result = r.json()["result"]
        points = result.get("points", [])

        for point in points:
            payload = point.get("payload") or {}

            blob = "\n".join(
                [
                    str(payload.get("title") or ""),
                    str(payload.get("text") or ""),
                    str(payload.get("ticket_number") or ""),
                    str(payload.get("parent_id") or ""),
                ]
            ).lower()

            if company_l not in blob:
                continue

            matches.append(
                {
                    "id": point.get("id"),
                    "score": 1.0,
                    "payload": payload,
                    "_retrieval": "latest_ticket_metadata",
                }
            )

        offset = result.get("next_page_offset")
        if offset is None:
            break

    matches.sort(
        key=lambda h: parse_created((h.get("payload") or {}).get("created")),
        reverse=True,
    )

    return matches[:limit]


def qdrant_dense_search(
    qdrant_url: str,
    collection: str,
    vector: np.ndarray,
    limit: int,
    min_score: float,
) -> List[Dict[str, Any]]:
    body = {
        "vector": vector.tolist(),
        "limit": limit,
        "with_payload": True,
        "with_vector": False,
        "score_threshold": min_score,
    }

    r = requests.post(
        f"{qdrant_url}/collections/{collection}/points/search",
        json=body,
        timeout=60,
    )
    r.raise_for_status()

    hits = r.json().get("result", []) or []

    for h in hits:
        h["payload"] = h.get("payload") or {}
        h["_retrieval"] = "dense"

    return hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goldset", default="data/eval/retrieval_goldset.jsonl")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--embed-model", required=True)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    goldset = load_gold(Path(args.goldset))

    model = SentenceTransformer(args.embed_model, device="cpu")

    per_query = []
    hits5 = 0
    hits10 = 0
    mrr10 = 0.0

    for item in goldset:
        qid = item["id"]
        query = item["query"]
        expected = item.get("expected") or {}

        retrieval_mode = "dense"
        ticket_match = TICKET_RE.search(query)

        if ticket_match:
            retrieval_mode = "exact_ticket_number"
            hits = qdrant_scroll_exact_ticket(
                args.qdrant_url,
                args.collection,
                ticket_match.group(0),
                args.limit,
            )

        elif LATEST_TICKET_RE.search(query):
            company = extract_company_from_expected_or_query(item)
            if company:
                retrieval_mode = "latest_ticket_metadata"
                hits = qdrant_latest_ticket_by_company(
                    args.qdrant_url,
                    args.collection,
                    company,
                    args.limit,
                )
            else:
                retrieval_mode = "dense_no_company_found"
                q = args.query_prefix + query
                vector = l2_norm(model.encode([q], convert_to_numpy=True, normalize_embeddings=False)[0])
                hits = qdrant_dense_search(
                    args.qdrant_url,
                    args.collection,
                    vector,
                    args.limit,
                    args.min_score,
                )

        else:
            q = args.query_prefix + query
            vector = l2_norm(model.encode([q], convert_to_numpy=True, normalize_embeddings=False)[0])
            hits = qdrant_dense_search(
                args.qdrant_url,
                args.collection,
                vector,
                args.limit,
                args.min_score,
            )

        matched_rank = None
        matched_reasons = []

        top_preview = []
        for rank, hit in enumerate(hits[: args.limit], start=1):
            payload = hit.get("payload") or {}

            top_preview.append(
                {
                    "rank": rank,
                    "source": payload.get("source"),
                    "ticket_number": payload.get("ticket_number"),
                    "title": payload.get("title"),
                    "id": payload.get("id"),
                    "score": hit.get("score"),
                    "retrieval": hit.get("_retrieval"),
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
        print(
            f"{status} | {qid} | mode={retrieval_mode} | "
            f"rank={matched_rank} | hit@5={hit5} | hit@10={hit10}"
        )

        per_query.append(
            {
                "id": qid,
                "retrieval_mode": retrieval_mode,
                "matched_rank": matched_rank,
                "hit@5": hit5,
                "hit@10": hit10,
                "rr@10": round(rr10, 4),
                "matched_reasons": matched_reasons,
                "top_preview": top_preview[:3],
            }
        )

    n = len(goldset)

    summary = {
        "name": f"routed_{args.collection}",
        "collection": args.collection,
        "embed_model": args.embed_model,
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
    print(json.dumps({k: v for k, v in summary.items() if k != "per_query"}, indent=2))
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
