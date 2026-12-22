# scripts/eval/retrieval_eval.py
"""
Retrieval metrics against /search:
- computes precision@k, recall@k, hits@k, and MRR@k
- FIXES:
  * gold size counts GOLD DOCUMENTS (not keys)
  * true positives counted at DOCUMENT level (dedup chunks)
  * matching uses a stable doc identity with priority: parent_id > title > source
  * recall clipped to [0,1]
  * MRR/precision/recall computed on doc-level ranked list (deduped)
- results saved to data/export/retrl_eval_*.csv and summary printed

CSV format (UTF-8). At least one of the gold_* columns must be present per row:
    query, gold_title, gold_parent_id, gold_source
Multiple golds may be separated by "||".

Env knobs (unchanged):
  API_URL=http://localhost:8001
  DATA_CSV=data/eval/queries_gold.csv
  K_LIST=1,3,5,10
  MATCH_ON_CAND=title,parent_id         # kept for compatibility (not used for OR counting anymore)
  MATCH_ON_GOLD=title,parent_id         # kept for compatibility (not used for OR counting anymore)
  MIN_SCORE=
  SOURCE_FILTER=
  PARENT_FILTER=
"""

from __future__ import annotations
import os, csv, time, datetime as dt
from typing import Dict, Any, List, Set
import requests

import json
from statistics import mean

# -------- config --------
API_URL         = os.getenv("API_URL", "http://localhost:8001").rstrip("/")
DATA_CSV        = os.getenv("DATA_CSV", "data/eval/queries_gold.csv")
K_LIST          = [int(x) for x in os.getenv("K_LIST", "1,3,5,10").split(",") if x.strip()]

# kept (not used for OR union anymore, but kept so your env doesn’t break)
MATCH_ON_CAND   = [s.strip() for s in os.getenv("MATCH_ON_CAND", "title,parent_id").split(",") if s.strip()]
MATCH_ON_GOLD   = [s.strip() for s in os.getenv("MATCH_ON_GOLD", "title,parent_id").split(",") if s.strip()]

MIN_SCORE       = os.getenv("MIN_SCORE")        # optional
SOURCE_FILTER   = os.getenv("SOURCE_FILTER")    # optional
PARENT_FILTER   = os.getenv("PARENT_FILTER")    # optional

OUT_DIR = "data/export"
os.makedirs(OUT_DIR, exist_ok=True)
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_CSV = os.path.join(OUT_DIR, f"retrl_eval_{STAMP}.csv")
OUT_JSON = os.path.join(OUT_DIR, f"retrl_eval_{STAMP}.json")
OUT_SUMMARY_JSON = os.path.join(OUT_DIR, f"retrl_eval_{STAMP}_summary.json")
OUT_SUMMARY_CSV  = os.path.join(OUT_DIR, f"retrl_eval_{STAMP}_summary.csv")


_session = requests.Session()

# -------- helpers --------
def _norm(s: Any) -> str:
    if s is None:
        return ""
    s = str(s).strip().lower()
    return " ".join(s.split())

def _split_multi(val: str) -> List[str]:
    if val is None:
        return []
    parts = [x.strip() for x in str(val).split("||")]
    return [p for p in parts if p]

def load_queries(csv_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            q = (row.get("query") or "").strip()
            if not q:
                continue
            rows.append({
                "query": q,
                "gold_title": row.get("gold_title") or "",
                "gold_parent_id": row.get("gold_parent_id") or "",
                "gold_source": row.get("gold_source") or "",
            })
    if not rows:
        raise RuntimeError(f"No rows found in {csv_path}.")
    return rows


def safe_mean(vals):
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    return round(sum(xs) / len(xs), 6) if xs else None

def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# -------- doc-level identities --------
def gold_doc_ids(row: Dict[str, Any]) -> Set[str]:
    """
    Return GOLD document ids using a stable priority:
      parent_id > title > source
    Only ONE field is used (whichever has values first), so gold size = #docs.
    """
    pids = [_norm(x) for x in _split_multi(row.get("gold_parent_id", "")) if _norm(x)]
    if pids:
        return set(pids)
    titles = [_norm(x) for x in _split_multi(row.get("gold_title", "")) if _norm(x)]
    if titles:
        return set(titles)
    sources = [_norm(x) for x in _split_multi(row.get("gold_source", "")) if _norm(x)]
    return set(sources)

def cand_doc_id(item: Dict[str, Any]) -> str:
    """
    Build CANDIDATE doc id with the same priority: parent_id > title > source.
    If all are empty, returns "" (won’t match).
    """
    pid = _norm(item.get("parent_id", ""))
    if pid:
        return pid
    title = _norm(item.get("title", ""))
    if title:
        return title
    return _norm(item.get("source", ""))

def dedupe_rank_order(ids: List[str]) -> List[str]:
    seen = set()
    out = []
    for d in ids:
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out

# -------- API call --------
def call_search(q: str, k: int) -> List[Dict[str, Any]]:
    payload: Dict[str, Any] = {"q": q, "k": k}
    if MIN_SCORE:
        try:
            payload["min_score"] = float(MIN_SCORE)
        except Exception:
            pass
    if SOURCE_FILTER:
        payload["source_filter"] = SOURCE_FILTER
    if PARENT_FILTER:
        payload["parent_filter"] = PARENT_FILTER
    resp = _session.post(f"{API_URL}/search", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json() or []

# -------- metrics (doc-level) --------
def metrics_for_query(cands: List[Dict[str, Any]], gold_ids: Set[str], ks: List[int]) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    if not gold_ids:
        # no labels → None metrics
        for k in ks:
            res[f"hits@{k}"] = None
            res[f"p@{k}"] = None
            res[f"r@{k}"] = None
        res["mrr@maxk"] = None
        return res

    # candidate doc ids (ranked), DEDUP to avoid chunk inflation
    ranked_doc_ids = [cand_doc_id(it) for it in cands]
    unique_ranked = dedupe_rank_order(ranked_doc_ids)

    # MRR: first correct doc rank (in the deduped ranked list)
    first_rank = None
    for i, did in enumerate(unique_ranked, start=1):
        if did in gold_ids:
            first_rank = i
            break
    res["mrr@maxk"] = 0.0 if first_rank is None else round(1.0 / first_rank, 6)

    G = max(1, len(gold_ids))
    for k in ks:
        topk = unique_ranked[:k]
        correct = len(set(topk) & gold_ids)
        # standard definitions; recall clipped to [0,1]
        res[f"hits@{k}"] = 1 if correct > 0 else 0
        res[f"p@{k}"] = round(correct / float(k), 6)
        res[f"r@{k}"] = round(min(1.0, correct / float(G)), 6)

    return res

def safe_mean(vals: List[Any]) -> float | None:
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    return round(sum(xs) / len(xs), 6) if xs else None

# -------- main --------
def main():
    print(f"[retrieval-eval] API_URL={API_URL}")
    print(f"[retrieval-eval] DATA_CSV={DATA_CSV}")
    print(f"[retrieval-eval] K_LIST={K_LIST}")
    print(f"[retrieval-eval] MATCH_ON_GOLD={MATCH_ON_GOLD}  MATCH_ON_CAND={MATCH_ON_CAND}")
    print(f"[retrieval-eval] Doc identity priority: parent_id > title > source")

    data = load_queries(DATA_CSV)
    max_k = max(K_LIST)

    rows_out: List[Dict[str, Any]] = []
    t0 = time.time()

    for i, row in enumerate(data, start=1):
        q = row["query"]
        gold_ids = gold_doc_ids(row)  # set of DOC ids

        try:
            cands = call_search(q, k=max_k)
        except Exception as e:
            print(f"[{i}/{len(data)}] '{q}': ERROR {type(e).__name__}: {e}")
            continue

        m = metrics_for_query(cands, gold_ids, K_LIST)
        line: Dict[str, Any] = {
            "idx": i,
            "query": q,
            "gold_size": len(gold_ids),        # FIXED: counts docs
            "returned": len(cands),
            "mrr@maxk": m["mrr@maxk"],
        }
        for k in K_LIST:
            line[f"hits@{k}"] = m[f"hits@{k}"]
            line[f"p@{k}"]    = m[f"p@{k}"]
            line[f"r@{k}"]    = m[f"r@{k}"]
        rows_out.append(line)

        # compact per-row log
        human = " ".join([f"p@{k}={line[f'p@{k}']}" for k in K_LIST])
        print(f"[{i}/{len(data)}] {q!r} gold={line['gold_size']} → {human}  mrr={line['mrr@maxk']}")

    # write CSV
    fieldnames = ["idx","query","gold_size","returned","mrr@maxk"] + \
                 [f"hits@{k}" for k in K_LIST] + \
                 [f"p@{k}" for k in K_LIST] + \
                 [f"r@{k}" for k in K_LIST]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    write_json(OUT_JSON, rows_out)

    summary = build_summary(rows_out, K_LIST)
    write_json(OUT_SUMMARY_JSON, summary)

    # compact summary CSV
    fields = ["query_or_overall","gold_size","returned","mrr@maxk"] + \
            [f"hits@{k}" for k in K_LIST] + [f"p@{k}" for k in K_LIST] + [f"r@{k}" for k in K_LIST]
    with open(OUT_SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for q, v in summary["per_query"].items():
            w.writerow({"query_or_overall": q, **v})
        w.writerow({"query_or_overall": "__overall__", **summary["overall"]})


    # summary
    agg: Dict[str, Any] = {"mrr@maxk": safe_mean([r["mrr@maxk"] for r in rows_out])}
    for k in K_LIST:
        agg[f"hits@{k}"] = safe_mean([r[f"hits@{k}"] for r in rows_out])
        agg[f"p@{k}"]    = safe_mean([r[f"p@{k}"] for r in rows_out])
        agg[f"r@{k}"]    = safe_mean([r[f"r@{k}"] for r in rows_out])

    print("\n=== Retrieval summary ===")
    print(f"MRR@{max(K_LIST)} = {agg['mrr@maxk']}")
    for k in K_LIST:
        print(f"k={k:>2}  hits@k={agg[f'hits@{k}']}  p@k={agg[f'p@{k}']}  r@k={agg[f'r@{k}']}")
    print(f"\n[retrieval-eval] wrote {len(rows_out)} rows → {OUT_CSV}  in ~{round(time.time()-t0,2)}s")

def build_summary(rows, ks):
    per_query = {}
    for r in rows:
        q = r["query"]
        per_query[q] = {
            "gold_size": r["gold_size"],
            "returned":  r["returned"],
            "mrr@maxk":  r["mrr@maxk"],
            **{f"hits@{k}": r[f"hits@{k}"] for k in ks},
            **{f"p@{k}":    r[f"p@{k}"]    for k in ks},
            **{f"r@{k}":    r[f"r@{k}"]    for k in ks},
        }
    overall = {
        "mrr@maxk": safe_mean([r["mrr@maxk"] for r in rows]),
        **{f"hits@{k}": safe_mean([r[f"hits@{k}"] for r in rows]) for k in ks},
        **{f"p@{k}":    safe_mean([r[f"p@{k}"]    for r in rows]) for k in ks},
        **{f"r@{k}":    safe_mean([r[f"r@{k}"]    for r in rows]) for k in ks},
    }
    return {"per_query": per_query, "overall": overall}



if __name__ == "__main__":
    main()
