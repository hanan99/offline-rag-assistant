#!/usr/bin/env python3
"""
Post-generation answer-quality evaluation against the FastAPI /chat endpoint.

This is the third layer of your eval stack:
    ret_eval.py    -> did retrieval find the right chunk?
    neg_eval.py    -> did the strict gate correctly refuse when it should?
    answer_eval.py -> is the FINAL GENERATED ANSWER correct and properly cited?

chat.py cannot verify either of these against ground truth itself:
  - whether the stated fact is actually correct
  - whether the [n] citation attached to it points to the right document
Both are checkable externally, which is what this script does.

Gold CSV columns:
    query,scope,category,gold_answer_keywords,gold_citation_source,gold_citation_title,gold_citation_link,notes

    gold_answer_keywords : OR-of-AND syntax, same as ret_eval.py
                           OR separator: ' ° '   AND separator: ' & '
                           e.g. "windows server 2025"
                           e.g. "mario rossi & 2420"
                           Leave blank to skip the correctness check for this row.
    gold_citation_*      : optional. Only the fields you fill in are checked.
                            Matches ANY citation number found in the answer
                            against the corresponding entry in response.sources.
                            If at least one cited source matches the gold fields,
                            the citation is treated as correct.
    category              free-text label for grouping in the summary.

How to run (correctness + citation checks only, no LLM judge):

docker compose exec -T api sh -lc 'python scripts/eval/Answer_eval.py \
  --gold /app/data/eval/generation_gold.csv \
  --api-url http://localhost:8000/chat \
  --timeout 450 \
  --out-jsonl /data/eval/answer_results_$(date +%F_%H%M%S).jsonl'

How to run WITH the LLM-judge faithfulness check (slower, one extra Ollama
call per query -- only add this once the cheap checks above look solid):

docker compose exec -T api sh -lc 'python scripts/eval/Answer_eval.py \
  --gold /app/data/eval/generation_gold.csv \
  --api-url http://localhost:8000/chat \
  --use-judge \
  --ollama-url http://localhost:11434 \
  --judge-model llama3.1:8b \
  --timeout 300 \
  --out-jsonl /data/eval/results_llama3.1_8b_$(date +%F_%H%M%S).jsonl'
"""

import argparse
import csv
import json
import os
import re
import sys
import time 
from typing import Any, Dict, List, Optional, Tuple

import requests

_space_re = re.compile(r"\s+")


# -------------------- normalization (same conventions as ret_eval.py) --------------------
def norm_text(t: str) -> str:
    t = (t or "").strip().lower().replace("_", " ")
    t = _space_re.sub(" ", t)
    return t


def parse_keywords(spec: str) -> List[List[str]]:
    """OR-of-AND: ' ° ' separates OR options, ' & ' separates AND terms within one."""
    spec = (spec or "").strip()
    if not spec:
        return []
    groups: List[List[str]] = []
    for part in spec.split(" ° "):
        part = part.strip()
        if not part:
            continue
        terms = [norm_text(x) for x in part.split(" & ") if x.strip()]
        if terms:
            groups.append(terms)
    return groups


def keywords_found(answer: str, gold_kw_spec: str) -> Tuple[bool, Optional[List[str]]]:
    """Returns (found, matched_group) -- OR across groups, AND within a group."""
    groups = parse_keywords(gold_kw_spec)
    if not groups:
        return True, None  # nothing to check -> don't count as a failure
    hay = norm_text(answer)
    for terms in groups:
        if all(term in hay for term in terms):
            return True, terms
    return False, None


# -------------------- citation extraction --------------------
_CITATION_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")


def extract_citation_numbers(answer: str) -> List[int]:
    nums: List[int] = []
    for m in _CITATION_RE.finditer(answer or ""):
        for part in m.group(1).split(","):
            part = part.strip()
            if part.isdigit():
                nums.append(int(part))
    return nums


def norm_link(u: str) -> str:
    return (u or "").strip().rstrip("/").lower()


def check_citation_grounding(
    answer: str,
    sources: List[Dict[str, Any]],
    gold_source: str,
    gold_title: str,
    gold_link: str,
) -> Dict[str, Any]:
    result = {
        "has_citation": False,
        "citation_numbers": [],
        "cited_sources": [],
        "cited_source": None,   # keep old key for backward compatibility
        "matches_gold": None,
        "matched_citation_number": None,
        "matched_cited_source": None,
    }

    nums = extract_citation_numbers(answer)
    result["citation_numbers"] = nums

    if not nums:
        return result

    result["has_citation"] = True

    def norm_src(s: str) -> str:
        s = (s or "").strip().lower()
        if s.startswith(("mediawiki39", "mediawiki2", "wiki39", "wiki2", "mw")):
            return "mediawiki"
        if "mediawiki" in s:
            return "mediawiki"
        if s.startswith("znuny_attachment_docling"):
            return "znuny_attachment_docling"
        if "znuny" in s:
            return "znuny"
        return s

    def cited_matches(cited: Dict[str, Any]) -> bool:
        ok = True
        if gold_source:
            ok = ok and norm_src(cited.get("source") or "") == norm_src(gold_source)
        if gold_title:
            ok = ok and norm_text(cited.get("title") or "") == norm_text(gold_title)
        if gold_link:
            ok = ok and norm_link(cited.get("link") or cited.get("url") or "") == norm_link(gold_link)
        return ok

    has_gold_check = bool(gold_source or gold_title or gold_link)

    for n in nums:
        idx = n - 1
        if idx < 0 or idx >= len(sources):
            continue

        cited = sources[idx]
        cited_summary = {
            "n": n,
            "title": cited.get("title"),
            "link": cited.get("link") or cited.get("url"),
            "source": cited.get("source"),
        }

        result["cited_sources"].append(cited_summary)

        if result["cited_source"] is None:
            result["cited_source"] = cited_summary

        if has_gold_check and cited_matches(cited):
            result["matches_gold"] = True
            result["matched_citation_number"] = n
            result["matched_cited_source"] = cited_summary
            return result

    if has_gold_check:
        result["matches_gold"] = False

    return result

# -------------------- optional LLM-as-judge (faithfulness only) --------------------
JUDGE_SYSTEM = (
    "You are a strict fact-checking judge. You will be given a QUESTION, an ANSWER, "
    "and the SOURCE TEXT the answer claims to be based on. Decide only one thing: "
    "does the SOURCE TEXT actually support the specific factual claim(s) made in the "
    "ANSWER? Do not judge style, completeness, or helpfulness. If the ANSWER states "
    "something not present in or contradicted by the SOURCE TEXT, that is NOT supported. "
    "Respond with ONLY a JSON object, nothing else, no markdown fences: "
    '{"supported": true|false, "explanation": "<one short sentence>"}'
)


def call_ollama_judge(
    ollama_url: str,
    model: str,
    question: str,
    answer: str,
    source_text: str,
    timeout: float,
) -> Dict[str, Any]:
    prompt = (
        f"QUESTION:\n{question}\n\n"
        f"ANSWER:\n{answer}\n\n"
        f"SOURCE TEXT:\n{(source_text or '')[:2000]}\n"
    )
    resp = requests.post(
        f"{ollama_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    text = ((data.get("message") or {}).get("content") or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text)
        supported_raw = parsed.get("supported")

        if isinstance(supported_raw, bool):
            supported = supported_raw
        elif isinstance(supported_raw, str):
            sr = supported_raw.strip().lower()
            if sr == "true":
                supported = True
            elif sr == "false":
                supported = False
            else:
                supported = None
        else:
            supported = None

        return {
            "supported": supported,
            "explanation": str(parsed.get("explanation") or ""),
            "raw": text,
        }
    except Exception:
        return {"supported": None, "explanation": "judge_parse_error", "raw": text}


# -------------------- chat call --------------------
def call_chat(api_url: str, query: str, scope: str, timeout: float) -> Dict[str, Any]:
    """
    Calls /chat and records client-side end-to-end latency.

    This measures the full time seen by the evaluator:
      request send -> API retrieval -> rerank -> LLM generation -> response received
    """
    t0 = time.perf_counter()
    resp = requests.post(api_url, json={"q": query, "scope": scope}, timeout=timeout)
    client_e2e_ms = (time.perf_counter() - t0) * 1000.0

    resp.raise_for_status()
    data = resp.json()
    data["_eval_client_timing"] = {
        "client_e2e_ms": round(client_e2e_ms, 2),
        "api_url": api_url,
    }
    return data

def extract_timing(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extracts timing fields from the /chat response if the backend exposes them,
    and always includes evaluator-side client_e2e_ms.

    Supports several possible backend shapes:
      data["timing"]
      data["timings"]
      data["metrics"]
      data["retrieval_metrics"]

    This keeps the evaluator stable even if the API field name changes.
    """
    client_timing = data.get("_eval_client_timing") or {}

    raw_candidates = [
        data.get("timing"),
        data.get("timings"),
        data.get("metrics"),
        data.get("retrieval_metrics"),
    ]

    raw: Dict[str, Any] = {}
    for cand in raw_candidates:
        if isinstance(cand, dict):
            raw.update(cand)

    def pick(*names: str) -> Optional[float]:
        for name in names:
            value = raw.get(name)
            if value is None:
                continue
            try:
                return round(float(value), 2)
            except Exception:
                continue
        return None

    timing = {
        # Measured by this evaluation script.
        "client_e2e_ms": client_timing.get("client_e2e_ms"),

        # Backend total, if /chat returns it.
        "api_total_ms": pick("total_ms", "api_total_ms", "server_ms"),

        # Main RAG components.
        "retrieval_ms": pick("retr_ms", "retrieval_ms", "ms_retr"),
        "generation_ms": pick("gen_ms", "generation_ms", "ms_gen"),
        "rerank_ms": pick("rerank_ms", "t_rerank_ms", "reranker_ms"),
        "embedding_ms": pick("embed_ms", "embedding_ms", "t_embed_ms"),
        "qdrant_ms": pick("qdrant_ms", "t_qdrant_ms", "vector_search_ms"),

        # Useful counts/diagnostics, if backend exposes them.
        "retrieved_k": raw.get("retrieved_k") or raw.get("k") or raw.get("top_k"),
        "reranked_k": raw.get("reranked_k") or raw.get("reranker_keep_top"),
        "used_reranker": raw.get("used_reranker") or raw.get("use_reranker"),
        "raw_backend_timing": raw,
    }

    known_component_values = [
        timing["api_total_ms"],
        timing["retrieval_ms"],
        timing["generation_ms"],
        timing["rerank_ms"],
        timing["embedding_ms"],
        timing["qdrant_ms"],
    ]

    timing["backend_timing_available"] = any(v is not None for v in known_component_values)

    # Percentages are only meaningful when backend component timings are available.
    gen = timing["generation_ms"]
    retr = timing["retrieval_ms"]
    rerank = timing["rerank_ms"]
    total = timing["api_total_ms"] or timing["client_e2e_ms"]

    if total:
        timing["percent_generation"] = round((gen / total) * 100.0, 1) if gen is not None else None
        timing["percent_retrieval"] = round((retr / total) * 100.0, 1) if retr is not None else None
        timing["percent_rerank"] = round((rerank / total) * 100.0, 1) if rerank is not None else None
    else:
        timing["percent_generation"] = None
        timing["percent_retrieval"] = None
        timing["percent_rerank"] = None

    return timing



def summarize_timings(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes average timing values from query_result rows.

    Ignores missing/null values so partial backend timing does not break the summary.
    """
    timing_keys = [
        "client_e2e_ms",
        "api_total_ms",
        "retrieval_ms",
        "generation_ms",
        "rerank_ms",
        "embedding_ms",
        "qdrant_ms",
        "percent_generation",
        "percent_retrieval",
        "percent_rerank",
    ]

    values: Dict[str, List[float]] = {k: [] for k in timing_keys}

    for row in rows:
        if row.get("record_type") != "query_result":
            continue
        if row.get("status") in {"ERROR", "ROW_PROCESSING_ERROR"}:
            continue

        timing = row.get("timing") or {}
        if not isinstance(timing, dict):
            continue

        for key in timing_keys:
            value = timing.get(key)
            if value is None:
                continue
            try:
                values[key].append(float(value))
            except Exception:
                continue

    avg = {}
    count = {}

    for key, vals in values.items():
        count[key] = len(vals)
        avg[key] = round(sum(vals) / len(vals), 2) if vals else None

    return {
        "average": avg,
        "count": count,
    }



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
            "scope": (r.get("scope") or "").strip(),
            "category": (r.get("category") or "").strip(),
            "gold_answer_keywords": (r.get("gold_answer_keywords") or "").strip(),
            "gold_citation_source": (r.get("gold_citation_source") or "").strip(),
            "gold_citation_title": (r.get("gold_citation_title") or "").strip(),
            "gold_citation_link": (r.get("gold_citation_link") or "").strip(),
            "notes": (r.get("notes") or "").strip(),
        })
    if not out:
        print("No valid queries in gold file.", file=sys.stderr)
        sys.exit(1)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gold", required=True)
    p.add_argument("--api-url", required=True, help="e.g. http://localhost:8000/chat")
    p.add_argument("--scope", default="mixed", help="Fallback scope if a row omits it.")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--out-jsonl", default=None)
    p.add_argument("--use-judge", action="store_true", help="Enable the optional LLM-as-judge faithfulness check.")
    p.add_argument("--ollama-url", default="http://ollama:11434")
    p.add_argument("--judge-model", default="llama3.1:8b")
    args = p.parse_args()

    golds = load_gold(args.gold)

    out_fp = None
    if args.out_jsonl:
        out_dir = os.path.dirname(args.out_jsonl)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        # buffering=1 -> line-buffered: each write() hits disk right away
        # instead of sitting in Python's internal buffer until the file is
        # closed. Without this, a killed/timed-out run leaves an empty or
        # truncated file even though writes "happened" in the code.
        out_fp = open(args.out_jsonl, "w", encoding="utf-8", buffering=1)

    n = 0
    n_errors = 0
    n_correct = 0
    n_has_citation = 0
    n_citation_matches_gold = 0
    n_citation_checked = 0
    n_judge_supported = 0
    n_judge_checked = 0
    by_category: Dict[str, Dict[str, int]] = {}
    rows_out = []

    for g in golds:
        n += 1
        q = g["query"]
        scope = g["scope"] or args.scope
        category = g["category"] or "uncategorized"
        by_category.setdefault(category, {"total": 0, "correct": 0, "cited": 0, "cite_ok": 0,"judge_checked": 0,"judge_supported": 0})
        by_category[category]["total"] += 1

        error = None
        data: Dict[str, Any] = {}
        try:
            data = call_chat(args.api_url, q, scope, args.timeout)
        except Exception as e:
            error = str(e)

        if error:
            n_errors += 1
            print(f"[ERROR] {q}  error={error}")
            if out_fp:
                out_fp.write(json.dumps({"record_type": "query_result", "query": q, "status": "ERROR", "error": error}, ensure_ascii=False) + "\n")
                out_fp.flush()
            continue

        try:
            answer = data.get("answer") or ""
            sources = data.get("sources") or []
            timing = extract_timing(data)

            correct, matched_group = keywords_found(answer, g["gold_answer_keywords"])
            if g["gold_answer_keywords"]:
                if correct:
                    n_correct += 1
                    by_category[category]["correct"] += 1
            else:
                correct = None  # not checked

            citation = check_citation_grounding(
                answer, sources,
                g["gold_citation_source"], g["gold_citation_title"], g["gold_citation_link"],
            )
            if citation["has_citation"]:
                n_has_citation += 1
                by_category[category]["cited"] += 1
            if citation["matches_gold"] is not None:
                n_citation_checked += 1
                if citation["matches_gold"]:
                    n_citation_matches_gold += 1
                    by_category[category]["cite_ok"] += 1

            judge_result = None
            if args.use_judge:
                source_text = ""
                judge_citation_number = None
                judge_source = None

                # Prefer the citation that matched the gold source/title/link.
                # This keeps judge behavior aligned with BAD_CITATION behavior.
                candidate_numbers: List[int] = []

                matched_n = citation.get("matched_citation_number")
                if isinstance(matched_n, int):
                    candidate_numbers.append(matched_n)

                # Fallback: if no gold match exists, try all cited numbers in answer order.
                # This makes judge still work when the CSV has no gold_citation_* fields.
                for n in citation.get("citation_numbers") or []:
                    if isinstance(n, int) and n not in candidate_numbers:
                        candidate_numbers.append(n)

                for n in candidate_numbers:
                    idx = n - 1
                    if idx < 0 or idx >= len(sources):
                        continue

                    src = sources[idx]
                    txt = (
                        src.get("full_text")
                        or src.get("text")
                        or src.get("snippet")
                        or ""
                    )

                    if txt:
                        source_text = txt
                        judge_citation_number = n
                        judge_source = {
                            "n": n,
                            "title": src.get("title"),
                            "source": src.get("source"),
                            "link": src.get("link") or src.get("url"),
                        }
                        break

                if source_text:
                    try:
                        judge_result = call_ollama_judge(
                            args.ollama_url,
                            args.judge_model,
                            q,
                            answer,
                            source_text,
                            args.timeout,
                        )
                        judge_result["citation_number"] = judge_citation_number
                        judge_result["cited_source"] = judge_source

                        n_judge_checked += 1
                        if judge_result.get("supported") is True:
                            n_judge_supported += 1
                    except Exception as e:
                        judge_result = {
                            "supported": None,
                            "explanation": f"judge_call_failed: {e}",
                            "citation_number": judge_citation_number,
                            "cited_source": judge_source,
                        }
                else:
                    judge_result = {
                        "supported": None,
                        "explanation": "no_cited_source_text_available",
                        "citation_number": None,
                        "cited_source": None,
                    }

            status_bits = []
            if correct is True:
                status_bits.append("CORRECT")
            elif correct is False:
                status_bits.append("WRONG_ANSWER")
            if citation["matches_gold"] is False:
                status_bits.append("BAD_CITATION")
            if not citation["has_citation"] and g["gold_citation_title"]:
                status_bits.append("MISSING_CITATION")
            if judge_result and judge_result.get("supported") is False:
                status_bits.append("JUDGE_UNSUPPORTED")
            status = ", ".join(status_bits) if status_bits else "OK"

            print(f"[{status}] {q}  category={category}")
            print(f"    answer: {answer[:250]}")
            if citation["cited_source"]:
                print(f"    cited: {citation['cited_source']}")
            if judge_result:
                print(f"    judge: supported={judge_result.get('supported')} -- {judge_result.get('explanation')}")

            row_result = {
                "record_type": "query_result",
                "query": q,
                "category": category,
                "scope": scope,
                "status": status,
                "answer": answer,
                "correct": correct,
                "matched_keywords": matched_group,
                "citation": citation,
                "judge": judge_result,
                "timing": timing,
                "notes": g["notes"],
            }
        except Exception as e:
            # A single malformed row must not take down the whole run and
            # lose every result written so far -- log it as its own record
            # and keep going.
            n_errors += 1
            print(f"[ROW_PROCESSING_ERROR] {q}  error={e}")
            row_result = {
                "record_type": "query_result",
                "query": q,
                "category": category,
                "scope": scope,
                "status": "ROW_PROCESSING_ERROR",
                "error": str(e),
                "raw_response": data,
            }

        rows_out.append(row_result)
        if out_fp:
            out_fp.write(json.dumps(row_result, ensure_ascii=False) + "\n")
            out_fp.flush()

    print("\n=== Answer-quality summary ===")
    print(f"queries                        = {n}")
    print(f"errors                         = {n_errors}")
    checked = sum(1 for g in golds if g["gold_answer_keywords"])
    if checked:
        print(f"answer correctness            = {n_correct}/{checked} ({n_correct/checked:.0%})")
    print(f"answers with a citation        = {n_has_citation}/{n - n_errors}")
    if n_citation_checked:
        print(f"citation matches gold source   = {n_citation_matches_gold}/{n_citation_checked} ({n_citation_matches_gold/n_citation_checked:.0%})")
    if args.use_judge and n_judge_checked:
        print(f"judge: faithful/supported      = {n_judge_supported}/{n_judge_checked} ({n_judge_supported/n_judge_checked:.0%})")

    print("\n=== By category ===")
    for cat, stats in sorted(by_category.items()):
        print(
            f"{cat:<24} total={stats['total']:<3} correct={stats['correct']:<3} "
            f"cited={stats['cited']:<3} cite_ok={stats['cite_ok']:<3}"
        )

    timing_summary = summarize_timings(rows_out)

    if out_fp:
        out_fp.write(json.dumps({
            "record_type": "summary",
            "queries": n,
            "errors": n_errors,
            "answer_correctness": {"correct": n_correct, "checked": checked},
            "citation_presence": {"has_citation": n_has_citation, "total": n - n_errors},
            "citation_grounding": {"matches_gold": n_citation_matches_gold, "checked": n_citation_checked},
            "judge": {"supported": n_judge_supported, "checked": n_judge_checked} if args.use_judge else None,
            "timing": timing_summary,
            "by_category": by_category,
        }, ensure_ascii=False) + "\n")
        out_fp.flush()
        out_fp.close()


if __name__ == "__main__":
    main()