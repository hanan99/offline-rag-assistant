from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


BENCHMARKS = {
    "e5_base": {
        "collection": "bench_sample_e5_base",
        "model": "/home/hanna/company-chatbot/models/hf/intfloat__multilingual-e5-base",
        "query_prefix": "query: ",
    },
    "e5_large": {
        "collection": "bench_sample_e5_large",
        "model": "/home/hanna/company-chatbot/models/hf/intfloat__multilingual-e5-large",
        "query_prefix": "query: ",
    },
    "bge_m3": {
        "collection": "bench_sample_bge_m3",
        "model": "/home/hanna/company-chatbot/models/bge-m3",
        "query_prefix": "",
    },
}


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                obj = json.loads(line)
            except Exception as exc:
                raise RuntimeError(f"Invalid JSON at line {line_no}: {exc}") from exc

            if not isinstance(obj, dict):
                raise RuntimeError(f"Line {line_no} is not a JSON object")

            if "id" not in obj or "query" not in obj or "expected" not in obj:
                raise RuntimeError(f"Line {line_no} must contain id, query, expected")

            rows.append(obj)

    return rows


def normalize_list(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]

    text = str(value).strip()
    return [text] if text else []


def payload_blob(payload: Dict[str, Any]) -> str:
    parts = [
        str(payload.get("id") or ""),
        str(payload.get("source") or ""),
        str(payload.get("parent_id") or ""),
        str(payload.get("ticket_id") or ""),
        str(payload.get("ticket_number") or ""),
        str(payload.get("title") or ""),
        str(payload.get("text") or ""),
        json.dumps(payload.get("meta") or {}, ensure_ascii=False),
    ]
    return "\n".join(parts).lower()


def hit_matches_expected(payload: Dict[str, Any], expected: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Returns:
        matched: True/False
        reasons: readable match/fail details
    """
    reasons: List[str] = []
    blob = payload_blob(payload)

    # Strong exact checks
    ticket_number = expected.get("ticket_number")
    if ticket_number:
        got = str(payload.get("ticket_number") or "")
        if str(ticket_number) != got:
            return False, [f"ticket_number mismatch expected={ticket_number} got={got}"]
        reasons.append(f"ticket_number={ticket_number}")

    source = expected.get("source")
    if source:
        got = str(payload.get("source") or "")
        if str(source).lower() != got.lower():
            return False, [f"source mismatch expected={source} got={got}"]
        reasons.append(f"source={source}")

    # Contains checks
    for key in ("title_contains", "text_contains", "company_contains"):
        terms = normalize_list(expected.get(key))
        for term in terms:
            if term.lower() not in blob:
                return False, [f"{key} missing term={term}"]
            reasons.append(f"{key}:{term}")

    # Metadata-only instruction, not directly measurable without exact expected value
    if expected.get("latest_by") and not ticket_number:
        reasons.append(
            f"latest_by={expected.get('latest_by')} present, but no exact ticket_number to score strictly"
        )

    if not reasons:
        return False, ["no measurable expected fields"]

    return True, reasons


def reciprocal_rank(rank: Optional[int], cutoff: int = 10) -> float:
    if rank is None:
        return 0.0
    if rank > cutoff:
        return 0.0
    return 1.0 / rank


def search_one_query(
    client: QdrantClient,
    model: SentenceTransformer,
    collection: str,
    query: str,
    query_prefix: str,
    limit: int,
) -> List[Any]:
    query_text = f"{query_prefix}{query}"

    vector = model.encode(
        [query_text],
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0].tolist()

    # qdrant-client compatibility: try search first, fallback to query_points
    try:
        return client.search(
            collection_name=collection,
            query_vector=vector,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
    except AttributeError:
        result = client.query_points(
            collection_name=collection,
            query=vector,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return result.points


def evaluate_collection(
    goldset: List[Dict[str, Any]],
    qdrant_url: str,
    name: str,
    collection: str,
    model_path: str,
    query_prefix: str,
    device: str,
    limit: int,
) -> Dict[str, Any]:
    print(f"\n=== Evaluating {name} ===")
    print(f"collection: {collection}")
    print(f"model:      {model_path}")
    print(f"prefix:     {query_prefix!r}")

    client = QdrantClient(url=qdrant_url)

    info = client.get_collection(collection)
    print(f"points:     {info.points_count}")
    print(f"vectors:    {info.config.params.vectors.size}")

    model = SentenceTransformer(model_path, device=device)

    per_query: List[Dict[str, Any]] = []

    hits_at_5 = 0
    hits_at_10 = 0
    mrr10_total = 0.0

    for item in goldset:
        qid = item["id"]
        query = item["query"]
        expected = item.get("expected") or {}

        results = search_one_query(
            client=client,
            model=model,
            collection=collection,
            query=query,
            query_prefix=query_prefix,
            limit=limit,
        )

        matched_rank: Optional[int] = None
        matched_reasons: List[str] = []
        top_preview: List[Dict[str, Any]] = []

        for rank, point in enumerate(results, start=1):
            payload = point.payload or {}
            score = float(getattr(point, "score", 0.0) or 0.0)

            top_preview.append(
                {
                    "rank": rank,
                    "score": round(score, 6),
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

        hits_at_5 += int(hit5)
        hits_at_10 += int(hit10)
        mrr10_total += rr10

        row = {
            "id": qid,
            "query": query,
            "matched_rank": matched_rank,
            "hit@5": hit5,
            "hit@10": hit10,
            "rr@10": round(rr10, 4),
            "matched_reasons": matched_reasons,
            "top_preview": top_preview[:3],
        }
        per_query.append(row)

        status = "OK" if hit10 else "MISS"
        print(
            f"{status} | {qid} | rank={matched_rank} | "
            f"hit@5={hit5} | hit@10={hit10} | query={query}"
        )

    n = len(goldset)
    summary = {
        "name": name,
        "collection": collection,
        "model": model_path,
        "queries": n,
        "recall@5": round(hits_at_5 / n, 4) if n else 0.0,
        "recall@10": round(hits_at_10 / n, 4) if n else 0.0,
        "mrr@10": round(mrr10_total / n, 4) if n else 0.0,
        "per_query": per_query,
    }

    print("\nSummary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_query"}, indent=2, ensure_ascii=False))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Qdrant retrieval collections against a JSONL goldset.")
    parser.add_argument("--goldset", default="data/eval/retrieval_goldset.jsonl")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", default="data/eval/retrieval_benchmark_results.json")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["e5_base", "e5_large", "bge_m3"],
        choices=sorted(BENCHMARKS.keys()),
        help="Which benchmark configs to run",
    )

    args = parser.parse_args()

    goldset = load_jsonl(args.goldset)
    print(f"Loaded goldset queries: {len(goldset)}")

    results: List[Dict[str, Any]] = []

    for model_name in args.models:
        cfg = BENCHMARKS[model_name]

        result = evaluate_collection(
            goldset=goldset,
            qdrant_url=args.qdrant_url,
            name=model_name,
            collection=cfg["collection"],
            model_path=cfg["model"],
            query_prefix=cfg["query_prefix"],
            device=args.device,
            limit=args.limit,
        )
        results.append(result)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results to: {args.out}")

    print("\n=== Final comparison ===")
    for r in results:
        print(
            f"{r['name']:10s} | "
            f"recall@5={r['recall@5']:.4f} | "
            f"recall@10={r['recall@10']:.4f} | "
            f"mrr@10={r['mrr@10']:.4f}"
        )


if __name__ == "__main__":
    main()
