"""
Baseline (just answer correctness + citation, same as before)
docker compose exec -T api sh -lc 'python scripts/eval/Answer_eval_enhanced.py \
  --gold /app/data/eval/kw_only_queries.csv \
  --api-url http://localhost:8000/chat \
  --out-jsonl /data/eval/results-GB10/enhanced_gemma2-9b_$(date +%F_%H%M%S).jsonl'


Full LLM sweep for one model (RECOMMENDED FOR YOUR PHASE 2)
docker compose exec -T api sh -lc 'python scripts/eval/Answer_eval_enhanced.py \
  --gold /app/data/eval/generation_gold.csv \
  --api-url http://localhost:8000/chat \
  --use-judge \
  --use-italian-judge \
  --check-confidence \
  --ollama-url http://localhost:11434 \
  --judge-model llama3.1:8b \
  --out-jsonl /data/eval/results-GB10/EVAL_Widk_LLAMA3.1-8B_$(date +%F_%H%M%S).jsonl
  '



docker compose exec -T api sh -lc 'python scripts/eval/Answer_eval_enhanced.py \
  --gold /app/data/eval/generation_gold.csv \
  --api-url http://localhost:8000/chat \
  --test-determinism \
  --determinism-runs 3 \
  --out-jsonl results/llm_determinism_test_$(date +%F_%H%M%S).jsonl'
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

def is_dont_know_answer(answer: str) -> bool:
    """
    Detect the chatbot's explicit grounded-abstention response.

    The detector is intentionally narrow: it recognizes only the official
    IT/EN abstention messages, with optional trailing citation markers such
    as "[1]" or "[1, 2]". Generic uncertainty/hedging is NOT classified as
    a formal abstention.
    """
    text = norm_text(answer)

    # Remove only trailing bracket citations so that a backend/UI-added
    # citation does not turn a formal abstention into WRONG_ANSWER.
    text = re.sub(r"(?:\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])+$", "", text).strip()

    refusal_texts = {
        norm_text("Non lo so in base ai documenti indicizzati."),
        norm_text("I don't know based on the indexed documents."),
        norm_text("I don’t know based on the indexed documents."),
    }

    return text in refusal_texts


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

ITALIAN_JUDGE_SYSTEM = (
    "Sei un esperto di qualità della lingua italiana. Ti verrà dato un'ANSWER in italiano. "
    "Valuta SOLO la correttezza grammaticale, la fluidità e la naturalezza idiomatica — non l'accuratezza fattuale. "
    "Considera: coerenza dei tempi, accordo dei pronomi, uso appropriato di registri formali/informali, "
    "ordine delle parole naturale, e se qualche frase sembra una traduzione automatica. "
    "Rispondi con SOLO un oggetto JSON, niente altro, niente markdown: "
    '{"quality_score": 1-5, "issues": ["issue1", "issue2"], "is_natural_italian": true|false, "explanation": "<short>"}'
)


def call_ollama_judge(
    ollama_url: str,
    model: str,
    question: str,
    answer: str,
    source_text: str,
    timeout: float,
    system_prompt: str = JUDGE_SYSTEM,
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
                {"role": "system", "content": system_prompt},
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


# -------------------- Italian quality judge --------------------
def call_italian_quality_judge(
    ollama_url: str,
    model: str,
    answer: str,
    timeout: float,
) -> Dict[str, Any]:
    """
    Evaluate Italian language quality: grammar, fluency, naturalness.
    """
    prompt = f"ANSWER (to evaluate for Italian quality):\n{answer}\n"
    
    try:
        resp = requests.post(
            f"{ollama_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": ITALIAN_JUDGE_SYSTEM},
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
        
        parsed = json.loads(text)
        quality_score = parsed.get("quality_score")
        is_natural = parsed.get("is_natural_italian")
        
        if isinstance(quality_score, str):
            try:
                quality_score = int(quality_score)
            except:
                quality_score = None
        
        if isinstance(is_natural, str):
            is_natural = is_natural.lower() in ("true", "yes", "1")
        
        return {
            "quality_score": quality_score,
            "is_natural_italian": is_natural,
            "issues": parsed.get("issues") or [],
            "explanation": str(parsed.get("explanation") or ""),
            "raw": text,
        }
    except Exception as e:
        return {
            "quality_score": None,
            "is_natural_italian": None,
            "issues": [],
            "explanation": f"italian_judge_error: {str(e)}",
            "raw": "",
        }


# -------------------- determinism / consistency check --------------------
def levenshtein_distance(s1: str, s2: str) -> int:
    """Simple Levenshtein distance."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def test_determinism(
    api_url: str,
    query: str,
    scope: str,
    runs: int = 3,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """
    Run the same question N times, measure answer consistency.
    Returns: consistency_score (0-1), answers list, and pairwise distances.
    """
    answers = []
    try:
        for run_idx in range(runs):
            data = call_chat(api_url, query, scope, timeout)
            answers.append(data.get("answer") or "")
    except Exception as e:
        return {
            "consistency_score": None,
            "error": str(e),
            "runs_completed": len(answers),
            "answers": answers,
        }
    
    if len(answers) < 2:
        return {
            "consistency_score": None,
            "error": f"only {len(answers)} runs completed",
            "runs_completed": len(answers),
            "answers": answers,
        }
    
    # Compute pairwise Levenshtein distances
    distances = []
    max_lens = []
    for i, a1 in enumerate(answers):
        for j, a2 in enumerate(answers):
            if i < j:
                dist = levenshtein_distance(a1, a2)
                max_len = max(len(a1), len(a2))
                max_lens.append(max_len)
                if max_len > 0:
                    distances.append(dist / max_len)
                else:
                    distances.append(0.0 if a1 == a2 else 1.0)
    
    avg_normalized_distance = sum(distances) / len(distances) if distances else 0.0
    consistency_score = 1.0 - avg_normalized_distance  # 1.0 = identical, 0.0 = completely different
    
    return {
        "consistency_score": round(consistency_score, 3),
        "pairwise_normalized_distances": [round(d, 3) for d in distances],
        "avg_normalized_distance": round(avg_normalized_distance, 3),
        "runs_completed": len(answers),
        "answers": answers,
    }


# -------------------- confidence calibration --------------------
def extract_confidence_signals(answer: str) -> Dict[str, Any]:
    """
    Heuristics for implicit model confidence in Italian/English contexts.
    """
    # Low confidence patterns (English + Italian)
    low_conf_patterns = [
        r"(don't know|do not know|non so|non conosco|non posso dire)",
        r"(i'm not.*sure|non sono.*sicur|non sono certo)",
        r"(cannot find|cannot determine|non trovo|nessun.*risultato|non riesco a trovare)",
        r"(unclear|not clear|poco chiaro|non chiaro)",
        r"(i'm unable|non sono in grado|non riesco)",
    ]
    
    # Hedging patterns (moderate confidence)
    hedge_patterns = [
        r"(probably|probabilmente|likely|forse|potrebbe)",
        r"(appears to|seems|sembra|sembrerebbe|potrebbe essere)",
        r"(could be|potrebbe|might|potrebbe|forse)",
        r"(apparently|evidentemente|sembra che)",
        r"(somewhat|somewhat|abbastanza|piuttosto)",
    ]
    
    # Strong/definitive patterns (high confidence)
    strong_patterns = [
        r"(definitely|certainly|definitely|sicuramente|certamente|di sicuro)",
        r"(clearly|clearly|chiaramente|evidentemente)",
        r"(confirmed|confermato|verificato)",
        r"(always|never|sempre|mai)",
    ]
    
    answer_lower = answer.lower()
    
    low_count = sum(1 for p in low_conf_patterns if re.search(p, answer_lower, re.I))
    hedge_count = sum(1 for p in hedge_patterns if re.search(p, answer_lower, re.I))
    strong_count = sum(1 for p in strong_patterns if re.search(p, answer_lower, re.I))
    
    # Implicit confidence score (0-1)
    if low_count > 0:
        confidence = 0.3
        confidence_level = "low"
    elif hedge_count > strong_count:
        confidence = 0.6
        confidence_level = "medium"
    elif strong_count > 0:
        confidence = 0.9
        confidence_level = "high"
    else:
        # Default: no strong signals, assume moderate-high
        confidence = 0.7
        confidence_level = "medium-high"
    
    return {
        "confidence_score": confidence,
        "confidence_level": confidence_level,
        "low_confidence_signals": low_count,
        "hedging_signals": hedge_count,
        "strong_signals": strong_count,
    }


# -------------------- scope adherence --------------------
def check_scope_adherence(answer: str, query: str, scope: str) -> Dict[str, Any]:
    """
    Does the answer stay within the requested scope?
    scope: 'znuny' (ticketing), 'mediawiki' (documentation), 'mixed' (both allowed).
    """
    if scope == "mixed":
        return {"scope_breach": False, "breach_type": None, "scope_analysis": "mixed scope allows both sources"}
    
    # Indicators for each source type
    znuny_indicators = [
        "ticket", "incident", "priority", "stato", "assignee",
        "richiesta", "segnalazione", "priorità", "incaricato",
    ]
    wiki_indicators = [
        "article", "documentation", "page", "wiki", "guida",
        "articolo", "documentazione", "pagina", "manuale",
    ]
    
    answer_lower = answer.lower()
    
    znuny_count = sum(1 for ind in znuny_indicators if ind in answer_lower)
    wiki_count = sum(1 for ind in wiki_indicators if ind in answer_lower)
    
    scope_analysis = {
        "znuny_indicators_found": znuny_count,
        "wiki_indicators_found": wiki_count,
    }
    
    breach = False
    breach_type = None
    
    if scope == "znuny" and wiki_count > znuny_count and wiki_count > 0:
        breach = True
        breach_type = "drifted_to_mediawiki"
    elif scope == "mediawiki" and znuny_count > wiki_count and znuny_count > 0:
        breach = True
        breach_type = "drifted_to_znuny"
    
    return {
        "scope_breach": breach,
        "breach_type": breach_type,
        "scope_analysis": scope_analysis,
    }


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
    p.add_argument("--use-italian-judge", action="store_true", help="Enable Italian language quality judge.")
    p.add_argument("--test-determinism", action="store_true", help="Test answer consistency (3 runs per query).")
    p.add_argument("--determinism-runs", type=int, default=3, help="Number of runs for determinism test.")
    p.add_argument("--check-confidence", action="store_true", help="Extract and analyze confidence signals.")
    p.add_argument("--check-scope", action="store_true", help="Check if answers stay within requested scope.")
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
        out_fp = open(args.out_jsonl, "w", encoding="utf-8", buffering=1)

    n = 0
    n_errors = 0
    n_correct = 0
    n_wrong = 0
    n_dont_know = 0
    n_checked_successful = 0
    n_answered = 0
    n_has_citation = 0
    n_citation_matches_gold = 0
    n_citation_checked = 0
    n_judge_supported = 0
    n_judge_checked = 0
    n_italian_quality_checked = 0
    n_italian_natural = 0
    n_determinism_checked = 0
    n_determinism_consistent = 0
    by_category: Dict[str, Dict[str, int]] = {}
    rows_out = []

    for g in golds:
        n += 1
        q = g["query"]
        scope = g["scope"] or args.scope
        category = g["category"] or "uncategorized"
        by_category.setdefault(category, {
            "total": 0,
            "correct": 0,
            "wrong": 0,
            "dont_know": 0,
            "errors": 0,
            "cited": 0,
            "cite_ok": 0,
            "judge_checked": 0,
            "judge_supported": 0,
            "italian_quality_checked": 0,
            "italian_natural": 0,
            "determinism_checked": 0,
            "determinism_consistent": 0,
        })
        by_category[category]["total"] += 1

        error = None
        data: Dict[str, Any] = {}
        try:
            data = call_chat(args.api_url, q, scope, args.timeout)
        except Exception as e:
            error = str(e)

        if error:
            n_errors += 1
            by_category[category]["errors"] += 1
            print(f"[ERROR] {q}  error={error}")
            if out_fp:
                out_fp.write(json.dumps({"record_type": "query_result", "query": q, "status": "ERROR", "error": error}, ensure_ascii=False) + "\n")
                out_fp.flush()
            continue

        try:
            answer = data.get("answer") or ""
            sources = data.get("sources") or []
            timing = extract_timing(data)
            is_dont_know = is_dont_know_answer(answer)

            has_gold_keywords = bool(g["gold_answer_keywords"])

            if has_gold_keywords:
                n_checked_successful += 1

            if is_dont_know:
                # Formal abstention: not a correct answer and not an attempted
                # factual answer. Keep correct=False for backward compatibility,
                # but use dont_know/status to distinguish it from WRONG_ANSWER.
                correct = False if has_gold_keywords else None
                matched_group = None

                if has_gold_keywords:
                    n_dont_know += 1
                    by_category[category]["dont_know"] += 1
            else:
                correct, matched_group = keywords_found(
                    answer,
                    g["gold_answer_keywords"],
                )

                if has_gold_keywords:
                    n_answered += 1
                    if correct:
                        n_correct += 1
                        by_category[category]["correct"] += 1
                    else:
                        n_wrong += 1
                        by_category[category]["wrong"] += 1
                else:
                    correct = None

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
            if args.use_judge and not is_dont_know:
                source_text = ""
                judge_citation_number = None
                judge_source = None

                candidate_numbers: List[int] = []

                matched_n = citation.get("matched_citation_number")
                if isinstance(matched_n, int):
                    candidate_numbers.append(matched_n)

                for n_cite in citation.get("citation_numbers") or []:
                    if isinstance(n_cite, int) and n_cite not in candidate_numbers:
                        candidate_numbers.append(n_cite)

                for n_cite in candidate_numbers:
                    idx = n_cite - 1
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
                        judge_citation_number = n_cite
                        judge_source = {
                            "n": n_cite,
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
                            JUDGE_SYSTEM,
                        )
                        judge_result["citation_number"] = judge_citation_number
                        judge_result["cited_source"] = judge_source

                        n_judge_checked += 1
                        if judge_result.get("supported") is True:
                            n_judge_supported += 1
                            by_category[category]["judge_supported"] += 1
                        by_category[category]["judge_checked"] += 1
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

            italian_quality_result = None
            if args.use_italian_judge and not is_dont_know:
                try:
                    italian_quality_result = call_italian_quality_judge(
                        args.ollama_url,
                        args.judge_model,
                        answer,
                        args.timeout,
                    )
                    n_italian_quality_checked += 1
                    by_category[category]["italian_quality_checked"] += 1
                    if italian_quality_result.get("is_natural_italian") is True:
                        n_italian_natural += 1
                        by_category[category]["italian_natural"] += 1
                except Exception as e:
                    italian_quality_result = {
                        "quality_score": None,
                        "is_natural_italian": None,
                        "issues": [],
                        "explanation": f"italian_judge_failed: {e}",
                    }

            confidence_signals = None
            if args.check_confidence:
                confidence_signals = extract_confidence_signals(answer)

            scope_check = None
            if args.check_scope:
                scope_check = check_scope_adherence(answer, q, scope)

            determinism_result = None
            if args.test_determinism:
                try:
                    determinism_result = test_determinism(
                        args.api_url,
                        q,
                        scope,
                        runs=args.determinism_runs,
                        timeout=args.timeout,
                    )
                    n_determinism_checked += 1
                    by_category[category]["determinism_checked"] += 1
                    # Consider "consistent" if score >= 0.8 (80% match)
                    if determinism_result.get("consistency_score") is not None:
                        if determinism_result["consistency_score"] >= 0.8:
                            n_determinism_consistent += 1
                            by_category[category]["determinism_consistent"] += 1
                except Exception as e:
                    determinism_result = {
                        "consistency_score": None,
                        "error": str(e),
                    }

            status_bits = []

            if is_dont_know:
                status_bits.append("DONT_KNOW")
            elif correct is True:
                status_bits.append("CORRECT")
            elif correct is False:
                status_bits.append("WRONG_ANSWER")
            if not is_dont_know and citation["matches_gold"] is False:
                status_bits.append("BAD_CITATION")
            if (
                not is_dont_know
                and not citation["has_citation"]
                and g["gold_citation_title"]
            ):
                status_bits.append("MISSING_CITATION")
            if judge_result and judge_result.get("supported") is False:
                status_bits.append("JUDGE_UNSUPPORTED")
            if italian_quality_result and italian_quality_result.get("is_natural_italian") is False:
                status_bits.append("ITALIAN_UNNATURAL")
            if determinism_result and determinism_result.get("consistency_score") is not None:
                if determinism_result["consistency_score"] < 0.8:
                    status_bits.append("LOW_CONSISTENCY")
            
            status = ", ".join(status_bits) if status_bits else "OK"

            print(f"[{status}] {q}  category={category}")
            print(f"    answer: {answer[:250]}")
            if citation["cited_source"]:
                print(f"    cited: {citation['cited_source']}")
            if judge_result:
                print(f"    judge: supported={judge_result.get('supported')} -- {judge_result.get('explanation')}")
            if italian_quality_result:
                print(f"    italian: natural={italian_quality_result.get('is_natural_italian')} score={italian_quality_result.get('quality_score')}")
            if confidence_signals:
                print(f"    confidence: {confidence_signals['confidence_level']} ({confidence_signals['confidence_score']})")
            if determinism_result and determinism_result.get("consistency_score") is not None:
                print(f"    consistency: {determinism_result['consistency_score']}")

            row_result = {
                "record_type": "query_result",
                "query": q,
                "category": category,
                "scope": scope,
                "status": status,
                "dont_know": is_dont_know,
                "answer": answer,
                "correct": correct,
                "matched_keywords": matched_group,
                "citation": citation,
                "judge": judge_result,
                "italian_quality": italian_quality_result,
                "confidence_signals": confidence_signals,
                "scope_check": scope_check,
                "determinism": determinism_result,
                "timing": timing,
                "notes": g["notes"],
            }
        except Exception as e:
            # A single malformed row must not take down the whole run.
            n_errors += 1
            by_category[category]["errors"] += 1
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

    print("\n" + "="*70)
    print("ANSWER QUALITY SUMMARY")
    print("="*70)
    print(f"queries                        = {n}")
    print(f"errors                         = {n_errors}")
    checked_total = sum(1 for g in golds if g["gold_answer_keywords"])
    checked = n_checked_successful

    if checked:
        print(f"checked successfully           = {checked}/{checked_total}")
        print(f"correct answers                = {n_correct}/{checked} ({n_correct/checked:.0%})")
        print(f"wrong attempted answers        = {n_wrong}/{checked} ({n_wrong/checked:.0%})")
        print(f"don't know / abstentions       = {n_dont_know}/{checked} ({n_dont_know/checked:.0%})")
        print(f"answer coverage                = {n_answered}/{checked} ({n_answered/checked:.0%})")

        if n_answered:
            print(
                f"accuracy when answered         = "
                f"{n_correct}/{n_answered} ({n_correct/n_answered:.0%})"
            )

    successful_responses = n - n_errors
    answered_successful = sum(
        1 for row in rows_out
        if row.get("record_type") == "query_result"
        and row.get("status") not in {"ERROR", "ROW_PROCESSING_ERROR"}
        and not row.get("dont_know", False)
    )
    cited_answered = sum(
        1 for row in rows_out
        if row.get("record_type") == "query_result"
        and row.get("status") not in {"ERROR", "ROW_PROCESSING_ERROR"}
        and not row.get("dont_know", False)
        and ((row.get("citation") or {}).get("has_citation") is True)
    )

    print(f"answers with a citation (all)  = {n_has_citation}/{successful_responses}")
    if answered_successful:
        print(
            f"citation rate when answered    = "
            f"{cited_answered}/{answered_successful} ({cited_answered/answered_successful:.0%})"
        )
    if n_citation_checked:
        print(f"citation matches gold source   = {n_citation_matches_gold}/{n_citation_checked} ({n_citation_matches_gold/n_citation_checked:.0%})")
    if args.use_judge and n_judge_checked:
        print(f"judge: faithful/supported      = {n_judge_supported}/{n_judge_checked} ({n_judge_supported/n_judge_checked:.0%})")
    if args.use_italian_judge and n_italian_quality_checked:
        print(f"italian quality: natural       = {n_italian_natural}/{n_italian_quality_checked} ({n_italian_natural/n_italian_quality_checked:.0%})")
    if args.test_determinism and n_determinism_checked:
        print(f"determinism: consistent        = {n_determinism_consistent}/{n_determinism_checked} ({n_determinism_consistent/n_determinism_checked:.0%})")

    print("\n" + "="*70)
    print("BY CATEGORY")
    print("="*70)
    for cat, stats in sorted(by_category.items()):
        print(
            f"{cat:<24} "
            f"total={stats['total']:<3} "
            f"correct={stats['correct']:<3} "
            f"wrong={stats['wrong']:<3} "
            f"dont_know={stats['dont_know']:<3} "
            f"errors={stats['errors']:<3} "
            f"cited={stats['cited']:<3} "
            f"cite_ok={stats['cite_ok']:<3} "
            f"italian_nat={stats.get('italian_natural', 0):<3} "
            f"determinism={stats.get('determinism_consistent', 0)}/"
            f"{stats.get('determinism_checked', 0)}"
        )

    timing_summary = summarize_timings(rows_out)

    if out_fp:
        out_fp.write(json.dumps({
            "record_type": "summary",
            "queries": n,
            "errors": n_errors,
            "answer_outcomes": {
                "correct": n_correct,
                "wrong": n_wrong,
                "dont_know": n_dont_know,
                "checked_successful": checked,
                "checked_total_in_gold": checked_total,
                "answer_coverage": (
                    round(n_answered / checked, 4)
                    if checked else None
                ),
                "accuracy_overall": (
                    round(n_correct / checked, 4)
                    if checked else None
                ),
                "wrong_answer_rate": (
                    round(n_wrong / checked, 4)
                    if checked else None
                ),
                "abstention_rate": (
                    round(n_dont_know / checked, 4)
                    if checked else None
                ),
                "accuracy_when_answered": (
                    round(n_correct / n_answered, 4)
                    if n_answered else None
                ),
            },
            # Backward-compatible field for older result parsers.
            "answer_correctness": {
                "correct": n_correct,
                "checked": checked,
            },
            "citation_presence": {
                "has_citation": n_has_citation,
                "total_successful_responses": successful_responses,
                "has_citation_when_answered": cited_answered,
                "answered_responses": answered_successful,
            },
            "citation_grounding": {"matches_gold": n_citation_matches_gold, "checked": n_citation_checked},
            "judge": {"supported": n_judge_supported, "checked": n_judge_checked} if args.use_judge else None,
            "italian_quality": {"natural": n_italian_natural, "checked": n_italian_quality_checked} if args.use_italian_judge else None,
            "determinism": {"consistent": n_determinism_consistent, "checked": n_determinism_checked} if args.test_determinism else None,
            "timing": timing_summary,
            "by_category": by_category,
        }, ensure_ascii=False) + "\n")
        out_fp.flush()
        out_fp.close()

    print("\n" + "="*70)
    print("TIMING SUMMARY")
    print("="*70)
    avg_timing = timing_summary.get("average") or {}
    print(f"client_e2e_ms:    {avg_timing.get('client_e2e_ms')} ms")
    print(f"api_total_ms:     {avg_timing.get('api_total_ms')} ms")
    print(f"  retrieval:      {avg_timing.get('retrieval_ms')} ms ({avg_timing.get('percent_retrieval')}%)")
    print(f"  generation:     {avg_timing.get('generation_ms')} ms ({avg_timing.get('percent_generation')}%)")
    print(f"  rerank:         {avg_timing.get('rerank_ms')} ms ({avg_timing.get('percent_rerank')}%)")
    print(f"  embedding:      {avg_timing.get('embedding_ms')} ms")
    print(f"  qdrant:         {avg_timing.get('qdrant_ms')} ms")

    if args.out_jsonl:
        print(f"\nDetailed results written to: {args.out_jsonl}")


if __name__ == "__main__":
    main()