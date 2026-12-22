#!/usr/bin/env python3
"""
Retrieval evaluation against the FastAPI /search endpoint.

Gold CSV columns:
    query,gold_source,gold_title,gold_link,gold_keywords

- MULTIPLE gold rows per query are allowed (repeat the same query).
- A retrieved hit is "correct" if it matches ANY gold row by:
  1) gold_link (if provided) -> exact match after normalization
  2) else source+title (if provided)
  3) else keywords (if provided) matched in hit.title + hit.text + hit.link

Keyword syntax:
- OR: separate options by ';' or ','
- AND within an option: use '+' or '+'
Examples:
  davide;cio;responsabile it
  davide+cio;it managerF°
"""

"""
How to run:

docker compose exec -T api sh -lc 'python /app/scripts/eval/ret_eval.py \
  --gold /app/data/eval/queries_gold.csv \
  --api-url http://localhost:8000/search \
  --scope mixed \
  --max-k 15 \
  --timeout 450 \
  --out-jsonl /data/eval/results_$(date +%F_%H%M%S).jsonl'

How to run on wiki only:

docker compose exec -T api sh -lc 'python /app/scripts/eval/ret_eval.py \
  --gold /app/data/eval/wiki_only_queries_gold.csv \
  --api-url http://localhost:8000/search \
  --scope wiki \
  --max-k 10 \
  --timeout 450 \
  --out-jsonl /data/eval/results_wiki_$(date +%F_%H%M%S).jsonl'


For keyword only:
docker compose exec -T api sh -lc 'python /app/scripts/eval/ret_eval.py \
  --gold /app/data/eval/kw_only_queries.csv \
  --api-url http://localhost:8000/search \
  --scope mixed \
  --max-k 15 \
  --timeout 450 \
  --out-jsonl /data/eval/results_kwonly_$(date +%F_%H%M%S).jsonl'
"""

import argparse
import csv
import json
import os
import re
import sys
from typing import Any, Dict, List, Tuple, Optional

from urllib.parse import urlsplit, urlunsplit, unquote, parse_qsl, urlencode

import requests

KS = [1, 3, 5, 10]
_space_re = re.compile(r"\s+")

def split_or(spec: str) -> List[str]:
    """Split OR options using ' ° '."""
    spec = (spec or "").strip()
    if not spec:
        return []
    parts = [p.strip() for p in spec.split(" ° ")]
    return [p for p in parts if p]

# -------------------- normalization --------------------
def norm_src(s: str) -> str:
    """
    Normalize stored source variants into evaluation source families.

    Output values:
        mediawiki
        znuny
    """
    s = (s or "").strip().lower()

    if not s:
        return ""

    if "znuny" in s or "otrs" in s:
        return "znuny"

    if (
        "mediawiki" in s
        or s.startswith("wiki")
        or s.startswith("mw")
        or "docscomm" in s
    ):
        return "mediawiki"

    return s

def hit_link_value(hit: Dict[str, Any]) -> str:
    """
    Return an existing hit URL, or build a Znuny URL from ticket metadata.

    Do not include credentials or tokens in the URL.
    """
    direct = hit.get("link") or hit.get("url")
    if direct:
        return str(direct)

    source = norm_src(hit.get("source") or "")
    if source != "znuny":
        return ""

    meta = hit.get("meta") or {}

    ticket_id = (
        hit.get("ticket_id")
        or hit.get("ticket_number")
        or meta.get("ticket_id")
        or meta.get("ticket_number")
    )

    ticket_id = str(ticket_id or "").strip()

    if not ticket_id or not ticket_id.isdigit():
        return ""

    base = os.getenv("ZNUNY_TICKET_URL", "").strip()
    if not base:
        return ""

    return f"{base}{ticket_id}"

def norm_title(t: str) -> str:
    t = (t or "").strip().lower().replace("_", " ")
    t = _space_re.sub(" ", t)
    return t



def norm_link(u: str) -> str:
    u = (u or "").strip()
    if not u:
        return ""

    # decode url-encoding to make comparisons robust
    u = unquote(u)

    # parse url
    try:
        sp = urlsplit(u)
    except Exception:
        # if it's not a full URL, just normalize slashes
        return u.rstrip("/")

    # normalize path (underscores/spaces differences)
    path = sp.path.rstrip("/")

    # normalize query: remove tracking params and sort
    q = [(k, v) for k, v in parse_qsl(sp.query, keep_blank_values=True)
         if k.lower() not in ("utm_source","utm_medium","utm_campaign","utm_term","utm_content")]
    q.sort()

    # Important: keep scheme+netloc because you may have multiple wikis/hosts.
    # If you WANT to ignore host differences, tell me and we’ll drop netloc.
    return urlunsplit((sp.scheme.lower(), sp.netloc.lower(), path, urlencode(q, doseq=True), ""))



# -------------------- keywords --------------------
def parse_keywords(spec: str) -> List[List[str]]:
    """
    Returns OR-of-AND structure using:
      OR  separator: ' ° '
      AND separator: ' + '

    Example:
      "vmware + firewall + nutanix ° ambiente vmware + ambiente firewall + ambiente nutanix"
    -> [["vmware","firewall","nutanix"], ["ambiente vmware","ambiente firewall","ambiente nutanix"]]
    """
    spec = (spec or "").strip()
    if not spec:
        return []

    # split OR options
    parts = spec.split(" ° ")
    groups: List[List[str]] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue

        # split AND terms
        terms = [norm_title(x) for x in p.split(" + ") if x.strip()]
        if terms:
            groups.append(terms)

    return groups



def keywords_match(hit: Dict[str, Any], gold_kw_spec: str) -> bool:
    groups = parse_keywords(gold_kw_spec)
    if not groups:
        return False

    title = norm_title(hit.get("title") or "")
    text = norm_title(hit.get("text") or hit.get("snippet") or "")
    link = norm_link(hit_link_value(hit)).lower()

    hay = f"{title}\n{text}\n{link}"

    # OR across groups; AND within group
    for terms in groups:
        if all(term in hay for term in terms):
            return True
    return False


# -------------------- search --------------------
def call_search(
    api_url: str,
    query: str,
    max_k: int,
    timeout: float,
    scope: str,
) -> List[Dict[str, Any]]:
    resp = requests.post(
        api_url,
        json={
            "q": query,
            "k": max_k,
            "full_text": True,
            "scope": scope,
            "for_chat": True,
        },
        timeout=timeout,
    )

    resp.raise_for_status()
    data = resp.json()

    if isinstance(data, list):
        return data

    return data.get("results", []) or []


# -------------------- matching --------------------
def gold_key(g: Dict[str, str]) -> Tuple[str, str, str, str]:
    titles = sorted(norm_title(x) for x in split_or(g.get("gold_title", "")))
    links  = sorted(norm_link(x)  for x in split_or(g.get("gold_link", "")))
    return (
        norm_src(g.get("gold_source", "")),
        "|".join(titles),
        "|".join(links),
        (g.get("gold_keywords") or "").strip().lower(),
    )



def hit_matches_gold(hit: Dict[str, Any], gold: Dict[str, str]) -> Tuple[bool, str]:
    """
    Returns (match, reason) where reason is one of:
      "link" | "title" | "kw" | ""
    """
    hit_src = norm_src(hit.get("source") or "")
    hit_title = norm_title(hit.get("title") or "")
    hit_link = norm_link(hit_link_value(hit))

    gold_src = norm_src(gold.get("gold_source") or "")
    gold_kw = (gold.get("gold_keywords") or "").strip()

    gold_titles = [norm_title(x) for x in split_or(gold.get("gold_title") or "")]
    gold_links  = [norm_link(x)  for x in split_or(gold.get("gold_link") or "")]

    # Always enforce the expected source family when it is provided.
    # Link, title, and keyword matching must not match a document from the
    # wrong source family.
    if gold_src and hit_src != gold_src:
        return False, ""

    # 1) link match if any provided (OR)
    if gold_links:
        if hit_link and any(hit_link == gl for gl in gold_links):
            return (True, "link")

    # 2) title match if any provided (OR)
    if gold_titles:
        if hit_title and any(hit_title == gt for gt in gold_titles):
            return (True, "title")

    # 3) keyword match (OR-of-AND using ° and +)
    if gold_kw and keywords_match(hit, gold_kw):
        return (True, "kw")

    return (False, "")


# -------------------- main --------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gold", required=True, help="Gold CSV path (query,gold_source,gold_title,gold_link,gold_keywords).")
    p.add_argument("--api-url", required=True, help="Search endpoint, e.g. http://localhost:8001/search")
    p.add_argument("--scope", default="mixed", help="Scope: mixed|wiki|znuny")
    p.add_argument("--max-k", type=int, default=10)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--out-jsonl", default=None)
    args = p.parse_args()

    max_k = max(args.max_k, 10)

    # Load gold and group by query
    try:
        with open(args.gold, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        print(f"Gold file not found: {args.gold}", file=sys.stderr)
        sys.exit(1)

    gold_map: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        q = (r.get("query") or "").strip()
        if not q:
            continue
        g = {
            "query": q,
            "gold_source": (r.get("gold_source") or "").strip(),
            "gold_title": (r.get("gold_title") or "").strip(),
            "gold_link": (r.get("gold_link") or "").strip(),
            "gold_keywords": (r.get("gold_keywords") or "").strip(),
        }
        gold_map.setdefault(q, []).append(g)

    queries = list(gold_map.keys())
    if not queries:
        print("No valid queries in gold file.", file=sys.stderr)
        sys.exit(1)

    # Output JSONL (create dirs)
    out_fp = None
    if args.out_jsonl:
        out_dir = os.path.dirname(args.out_jsonl)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out_fp = open(args.out_jsonl, "w", encoding="utf-8")

    n_queries = 0
    total_mrr = 0.0
    hits_any_at_k = {k: 0 for k in KS}
    precision_sum_at_k = {k: 0.0 for k in KS}
    recall_sum_at_k = {k: 0.0 for k in KS}

    miss_count = 0
    error_count = 0
    failed_queries: List[str] = []

    for q in queries:
        n_queries += 1
        golds = gold_map[q]
        gold_keys = {gold_key(g) for g in golds}

        hits: List[Dict[str, Any]] = []
        error = None
        try:
            hits = call_search(args.api_url, q, max_k=max_k, timeout=args.timeout, scope=args.scope)
        except Exception as e:
            error = str(e)

        first_rank: Optional[int] = None
        first_reason: str = ""
        found_any = False
        found_gold = {gk: False for gk in gold_keys}

        if not error:
            for idx, h in enumerate(hits[:max_k], start=1):
                for g in golds:
                    ok, reason = hit_matches_gold(h, g)
                    if ok:
                        found_any = True
                        found_gold[gold_key(g)] = True
                        if first_rank is None:
                            first_rank = idx
                            first_reason = reason

            # MRR@10
            if first_rank is not None and first_rank <= 10:
                total_mrr += 1.0 / float(first_rank)


        # Hits@k, Precision@k, and Recall@k
        for k in KS:
            if k > max_k:
                continue

            matched_gold_keys = set()

            if not error:
                for h in hits[:k]:
                    for g in golds:
                        matched, _ = hit_matches_gold(h, g)
                        if matched:
                            matched_gold_keys.add(gold_key(g))

            relevant_count = len(matched_gold_keys)
            total_gold_count = len(gold_keys)

            # At least one relevant document was retrieved.
            if relevant_count > 0:
                hits_any_at_k[k] += 1

            # Document-level Precision@k.
            precision_sum_at_k[k] += relevant_count / float(k)

            # Fraction of all gold documents retrieved.
            if total_gold_count > 0:
                recall_sum_at_k[k] += relevant_count / float(total_gold_count)

        status = "ERROR" if error else ("OK" if found_any else "MISS")

        if status == "MISS":
            miss_count += 1
            failed_queries.append(q)
        elif status == "ERROR":
            error_count += 1
            failed_queries.append(q)

        # terminal
        if status == "OK":
            print(f"[OK]   {q}  first_rank={first_rank}  via={first_reason}")
        elif status == "MISS":
            print(f"[MISS] {q}")
            for g in golds[:3]:
                print(f"       gold: src={g['gold_source']} title={g['gold_title']} link={g['gold_link']} kw={g['gold_keywords']}")
            for i, h in enumerate(hits[:3], start=1):
                print(f"       top{i}: src={h.get('source')} title={h.get('title')} link={h.get('link')} text={((h.get('text') or '')[:500])}")
        else:
            print(f"[ERROR] {q}  error={error}")

        # jsonl
        if out_fp:
            gold_out = []
            for g in golds:
                gk = gold_key(g)
                gold_out.append({
                    "gold_source": g["gold_source"],
                    "gold_title": g["gold_title"],
                    "gold_link": g["gold_link"],
                    "gold_keywords": g["gold_keywords"],
                    "found": bool(found_gold.get(gk)),
                })

            hit_out = []
            for i, h in enumerate(hits[:max_k], start=1):
                reasons = []
                for g in golds:
                    ok, reason = hit_matches_gold(h, g)
                    if ok and reason:
                        reasons.append(reason)
                hit_out.append({
                    "rank": i,
                    "score": h.get("score"),
                    "dense_score": h.get("dense_score"),
                    "lex_score": h.get("lex_score"),
                    "rrf_score": h.get("rrf_score"),
                    "rerank_score": h.get("rerank_score"),
                    "effective_score": h.get("effective_score"),
                    "company_boost": h.get("company_boost"),
                    "query_boost": h.get("query_boost"),
                    "source": h.get("source"),
                    "title": h.get("title"),
                    "link": hit_link_value(h),
                    "text": (h.get("text") or h.get("snippet") or "")[:500],
                    "matched_by": sorted(set(reasons)),
                })

            out_fp.write(json.dumps({
                "record_type": "query_result",
                "query": q,
                "status": status,
                "first_rank": first_rank,
                "first_reason": first_reason,
                "gold": gold_out,
                "hits": hit_out,
                "error": error,
            }, ensure_ascii=False) + "\n")

    # summary
    mrr10 = total_mrr / float(n_queries)
    print("\n=== Retrieval summary ===")
    print(f"queries={n_queries}")
    print(f"MRR@10 = {mrr10:.6f}")
    for k in KS:
        if k > max_k:
            continue
        hits_frac = hits_any_at_k[k] / float(n_queries)
        p_at_k = precision_sum_at_k[k] / float(n_queries)
        r_at_k = recall_sum_at_k[k] / float(n_queries)
        print(f"k={k:<2} hits@k={hits_frac:.6f} p@k={p_at_k:.6f} r@k={r_at_k:.6f}")

    # Write the summary as the final JSONL record.
    if failed_queries:
        print("\n=== WRONG / FAILED QUERIES (MISS/ERROR) ===")
        for q in failed_queries:
            print(f"- {q}")

    # Write one final summary record to the JSONL output.
    if out_fp:
        metrics_at_k: Dict[str, Dict[str, Any]] = {}

        for k in KS:
            if k > max_k:
                continue

            hit_count = hits_any_at_k[k]
            hits_frac = hit_count / float(n_queries)
            precision_at_k = precision_sum_at_k[k] / float(n_queries)
            recall_at_k = recall_sum_at_k[k] / float(n_queries)

            metrics_at_k[str(k)] = {
                "hit_count": hit_count,
                "hits_at_k": hits_frac,
                "precision_at_k": precision_at_k,
                "recall_at_k": recall_at_k,
            }

        summary_record = {
            "record_type": "summary",
            "scope": args.scope,
            "max_k": max_k,
            "queries": n_queries,
            "successful_queries": n_queries - miss_count - error_count,
            "missed_queries": miss_count,
            "error_queries": error_count,
            "failed_queries": miss_count + error_count,
            "mrr_at_10": mrr10,
            "metrics_at_k": metrics_at_k,
            "wrong_or_failed_queries": failed_queries,
        }

        out_fp.write(
            json.dumps(summary_record, ensure_ascii=False) + "\n"
        )
        out_fp.close()


if __name__ == "__main__":
    main()
