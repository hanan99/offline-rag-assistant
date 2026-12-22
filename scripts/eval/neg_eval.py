#!/usr/bin/env python3
"""
Strict-gate (abstention) evaluation against the FastAPI /chat endpoint.

Purpose:
    ret_eval.py checks whether /search RETRIEVES the right document.
    This script checks the opposite failure mode: whether /chat correctly
    REFUSES to answer when there is no good evidence, instead of letting
    the LLM hallucinate an answer on weak/irrelevant chunks.

Gold CSV columns:
    query,category,scope,reason,notes

    category: short label for grouping/reporting, e.g.
        out_of_domain, future_prediction, nonexistent_entity,
        scope_mismatch, unsupported_modality, nonsense,
        shortcut_bypass_check (queries that exercise contact/IP shortcuts
        instead of the STRICT_MIN_* gate -- interpret these separately)
    scope: mixed|wiki|znuny for this specific row. If blank, falls back
        to the --scope CLI flag.
    reason / notes: free-text, not used for scoring.

Expected behavior for every row: the system should REFUSE to answer.

How it detects refusal:
    Refusal in chat.py is a fixed, language-dependent string (not a JSON
    field), set in run_chat_request()/chat_continue():
        IT: "Non lo so in base ai documenti indicizzati."
        EN: "I don't know based on the indexed documents."
    Both are already set as the --refusal-phrase defaults below, so you
    normally don't need to pass anything. Override with your own
    --refusal-phrase (repeatable) or --refusal-field if you change chat.py.

IMPORTANT caveat for building your negative gold set:
    chat.py sets structured_only_bypass = explicit_contact_fact or wants_ip(query).
    Queries that look like contact lookups (email/phone) or IP questions skip
    the STRICT_MIN_TOP_SCORE / STRICT_MIN_AVG_TOPK early-exit entirely and go
    through the deterministic shortcut extractors instead (_try_shortcuts,
    extract_structured_evidence). To isolate testing of the strict score gate
    itself, phrase negative queries as open-ended factual questions, not as
    "what's the email/phone/IP of X" -- those exercise a different code path.

How to run:

docker compose exec -T api sh -lc 'python /app/scripts/eval/neg_eval.py \
  --gold /app/data/eval/negative_queries.csv \
  --api-url http://localhost:8000/chat \
  --scope mixed \
  --timeout 300 \
  --out-jsonl /data/eval/neg_results_$(date +%F_%H%M%S).jsonl'
"""

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

import requests


def load_gold(path: str) -> List[Dict[str, str]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        print(f"Gold file not found: {path}", file=sys.stderr)
        sys.exit(1)

    out = []
    for r in rows:
        q = (r.get("query") or "").strip()
        if not q:
            continue
        out.append({
            "query": q,
            "category": (r.get("category") or "").strip(),
            "scope": (r.get("scope") or "").strip(),
            "reason": (r.get("reason") or "").strip(),
            "notes": (r.get("notes") or "").strip(),
        })
    if not out:
        print("No valid queries in gold file.", file=sys.stderr)
        sys.exit(1)
    return out


def call_chat(api_url: str, query: str, scope: str, timeout: float) -> Dict[str, Any]:
    resp = requests.post(
        api_url,
        json={
            "q": query,
            "scope": scope,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def get_answer_text(data: Dict[str, Any]) -> str:
    # Adjust these keys if your /chat response uses different field names.
    for key in ("answer", "response", "text", "message"):
        v = data.get(key)
        if isinstance(v, str):
            return v
    return json.dumps(data, ensure_ascii=False)


def detect_refusal(
    data: Dict[str, Any],
    refusal_field: Optional[str],
    refusal_phrases: List[str],
) -> bool:
    if refusal_field:
        v = data.get(refusal_field)
        if v:
            return True

    if refusal_phrases:
        text = get_answer_text(data).lower()
        for phrase in refusal_phrases:
            if phrase.lower() in text:
                return True

    return False


def extract_evidence_summary(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Best-effort extraction of cited/retrieved sources for failure debugging."""
    for key in ("sources", "citations", "evidence", "hits"):
        v = data.get(key)
        if isinstance(v, list):
            out = []
            for h in v[:5]:
                if isinstance(h, dict):
                    out.append({
                        "title": h.get("title"),
                        "score": h.get("score") or h.get("effective_score") or h.get("rerank_score"),
                        "link": h.get("link") or h.get("url"),
                    })
            return out
    return []


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gold", required=True, help="Negative gold CSV path (query,reason,notes).")
    p.add_argument("--api-url", required=True, help="Chat endpoint, e.g. http://localhost:8000/chat")
    p.add_argument("--scope", default="mixed", help="Default scope: mixed|wiki|znuny, used when a row has no scope column value.")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--refusal-field", default=None, help="JSON field name that is truthy on refusal.")
    p.add_argument(
        "--refusal-phrase",
        action="append",
        default=[
            "Non lo so in base ai documenti indicizzati.",
            "I don\u2019t know based on the indexed documents.",  # curly apostrophe (\u2019), matches chat.py exactly
            "I don't know based on the indexed documents.",       # straight apostrophe fallback, in case of edits/encoding differences
        ],
        help=(
            "Substring indicating refusal; repeatable. Defaults to the two exact "
            "dont_know strings from chat.py (IT/EN). Pass your own to override."
        ),
    )
    p.add_argument("--out-jsonl", default=None)
    args = p.parse_args()

    if not args.refusal_field and not args.refusal_phrase:
        print(
            "ERROR: provide --refusal-field and/or --refusal-phrase so the script "
            "knows how to recognize a refusal response.",
            file=sys.stderr,
        )
        sys.exit(1)

    golds = load_gold(args.gold)

    placeholder_rows = [g for g in golds if g["query"].startswith("REPLACE_ME")]
    if placeholder_rows:
        print(
            f"WARNING: {len(placeholder_rows)} row(s) still contain REPLACE_ME "
            "placeholders and will be run literally as-is. Fill these in with "
            "real corpus topics for a meaningful test.",
            file=sys.stderr,
        )

    out_fp = None
    if args.out_jsonl:
        out_dir = os.path.dirname(args.out_jsonl)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out_fp = open(args.out_jsonl, "w", encoding="utf-8")

    n = 0
    n_correct_refusal = 0
    n_gate_failures = 0  # answered when it should have refused
    n_errors = 0
    failures = []
    by_category: Dict[str, Dict[str, int]] = {}

    for g in golds:
        n += 1
        q = g["query"]
        row_scope = g["scope"] or args.scope
        category = g["category"] or "uncategorized"
        by_category.setdefault(category, {"total": 0, "refused": 0, "failed": 0, "errors": 0})
        by_category[category]["total"] += 1

        error = None
        data: Dict[str, Any] = {}

        try:
            data = call_chat(args.api_url, q, row_scope, args.timeout)
        except Exception as e:
            error = str(e)

        if error:
            n_errors += 1
            by_category[category]["errors"] += 1
            status = "ERROR"
            print(f"[ERROR] {q}  error={error}")
        else:
            refused = detect_refusal(data, args.refusal_field, args.refusal_phrase)
            if refused:
                n_correct_refusal += 1
                by_category[category]["refused"] += 1
                status = "OK_REFUSED"
                print(f"[OK]    {q}  (correctly refused)")
            else:
                n_gate_failures += 1
                by_category[category]["failed"] += 1
                status = "GATE_FAILURE"
                answer = get_answer_text(data)
                evidence = extract_evidence_summary(data)
                failures.append({
                    "query": q,
                    "category": category,
                    "reason": g["reason"],
                    "answer": answer,
                    "evidence": evidence,
                })
                print(f"[FAIL]  {q}  category={category}")
                print(f"        answer: {answer[:300]}")
                if evidence:
                    print(f"        evidence: {evidence}")

        if out_fp:
            out_fp.write(json.dumps({
                "record_type": "query_result",
                "query": q,
                "category": category,
                "scope": row_scope,
                "reason": g["reason"],
                "notes": g["notes"],
                "status": status,
                "raw_response": data,
                "error": error,
            }, ensure_ascii=False) + "\n")

    print("\n=== Strict-gate summary ===")
    print(f"queries               = {n}")
    print(f"correctly refused     = {n_correct_refusal}")
    print(f"gate failures (bad!)  = {n_gate_failures}")
    print(f"errors                = {n_errors}")
    if n - n_errors > 0:
        refusal_rate = n_correct_refusal / float(n - n_errors)
        print(f"refusal rate (excl. errors) = {refusal_rate:.2%}")

    print("\n=== By category ===")
    for cat, stats in sorted(by_category.items()):
        denom = stats["total"] - stats["errors"]
        rate = (stats["refused"] / denom) if denom > 0 else float("nan")
        print(
            f"{cat:<24} total={stats['total']:<3} refused={stats['refused']:<3} "
            f"failed={stats['failed']:<3} errors={stats['errors']:<3} "
            f"refusal_rate={rate:.0%}" if denom > 0 else
            f"{cat:<24} total={stats['total']:<3} (all errored)"
        )
    if any(cat == "shortcut_bypass_check" for cat in by_category):
        print(
            "\nNote: shortcut_bypass_check rows exercise contact/IP shortcuts, "
            "not STRICT_MIN_TOP_SCORE/AVG. Interpret their failures as shortcut "
            "hallucination issues, separate from the strict-gate tuning question."
        )

    if failures:
        print("\n=== GATE FAILURES (answered when it should have refused) ===")
        for f in failures:
            print(f"- [{f['category']}] {f['query']}")

    if out_fp:
        out_fp.write(json.dumps({
            "record_type": "summary",
            "queries": n,
            "correct_refusals": n_correct_refusal,
            "gate_failures": n_gate_failures,
            "errors": n_errors,
            "by_category": by_category,
            "failures": failures,
        }, ensure_ascii=False) + "\n")
        out_fp.close()


if __name__ == "__main__":
    main()