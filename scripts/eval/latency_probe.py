# scripts/eval/latency_probe.py
"""
Latency probe for company-chatbot API.
- Sends a small set of queries to /chat
- Captures server-side timings (ms_retr, ms_prep, ms_gen, ms_total)
- Captures end-to-end client latency (e2e_ms)
- Writes results to CSV under data/export/
- Prints a short summary per query and overall

Usage:
  python scripts/eval/latency_probe.py
Environment (optional):
  API_URL=http://api:8001
  PROBE_QUERIES="vpn, reset password, come configurare vpn"
  PROBE_RUNS=3
  PROBE_SLEEP=0.25   # seconds between calls
"""

import os
import csv
import time
import datetime as dt
from typing import List, Dict, Any

import requests

_session = requests.Session()

def get_env_list(key: str, default: List[str]) -> List[str]:
    raw = os.getenv(key, "")
    if not raw.strip():
        return default
    return [s.strip() for s in raw.split(",") if s.strip()]


API_URL = os.getenv("API_URL", "http://localhost:8001").rstrip("/")
QUERIES = get_env_list(
    "PROBE_QUERIES",
    [
        "how to reset a user password",
        "how to create a ticket",
        "what is the escalation procedure for a critical incident",
        "how to configure VPN access for a new employee",
        "where can I find the backup policy",
        "how to request a new software license",
        "come si apre un ticket",
        "qual è la procedura per un incidente critico",
        "come configurare l'accesso VPN",
        "dove trovo la documentazione del backup",
    ],
)
RUNS_PER_QUERY = int(os.getenv("PROBE_RUNS", "3"))
SLEEP_BETWEEN = float(os.getenv("PROBE_SLEEP", "0.25"))

OUT_DIR = "data/export"
os.makedirs(OUT_DIR, exist_ok=True)
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_CSV = os.path.join(OUT_DIR, f"latency_{STAMP}.csv")


def call_chat(q: str, timeout: float = 180.0) -> Dict[str, Any]:
    """Call /chat and capture response + e2e timing. Never raises."""
    url = f"{API_URL}/chat"
    started = time.perf_counter()
    ok = False
    status = None
    err = None
    data = None
    try:
        resp = _session.post(url, json={"q": q}, timeout=timeout)
        status = resp.status_code
        resp.raise_for_status()
        data = resp.json()
        ok = True
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    ended = time.perf_counter()

    timing = (data or {}).get("timing") or {}
    return {
        "ok": ok,
        "status": status,
        "error": err,
        "answer_len": len(((data or {}).get("answer") or "")),
        "sources_len": len(((data or {}).get("sources") or [])),
        "timing": timing,
        "e2e_ms": round((ended - started) * 1000, 2),
    }


def write_csv(rows: List[Dict[str, Any]], path: str) -> None:
    fieldnames = [
        "ts",
        "query",
        "run_idx",
        "status",
        "ok",
        "error",
        "answer_len",
        "sources_len",
        # server-side timings
        "ms_retr",
        "ms_prep",
        "ms_gen",
        "ms_total",
        # client-side total
        "e2e_ms",
        # server-side retrieval counts
        "retr_k",
        "selected_k",
        # model and top score
        "model",
        "top_score",
        #  retriever internals surfaced by server.py
        "t_embed_ms",
        "t_qdrant_ms",
        "t_rerank_ms",
        "k_dense",
        "k_prefilter",
        "k_rerank",
        "keep_top",
        "prefilter_for_rerank",
        "rerank_batch_size",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(rows: List[Dict[str, Any]]) -> None:
    from statistics import mean

    def safe_mean(vals):
        vals = [v for v in vals if isinstance(v, (int, float))]
        return round(mean(vals), 2) if vals else None

    print("\n=== Summary per query ===")
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(r["query"], []).append(r)

    for q, rs in by_q.items():
        ms_total = safe_mean([r.get("ms_total") for r in rs])
        e2e = safe_mean([r.get("e2e_ms") for r in rs])
        ms_retr = safe_mean([r.get("ms_retr") for r in rs])
        ms_prep = safe_mean([r.get("ms_prep") for r in rs]) 
        ms_gen = safe_mean([r.get("ms_gen") for r in rs])
        t_embed = safe_mean([r.get("t_embed_ms") for r in rs])
        t_qdrant = safe_mean([r.get("t_qdrant_ms") for r in rs])
        t_rerank = safe_mean([r.get("t_rerank_ms") for r in rs])
        ok_rate = round(100.0 * sum(1 for r in rs if r.get("ok")) / len(rs), 1)

        print(
            f"- {q!r}: ok={ok_rate}%, "
            f"e2e_ms≈{e2e}, total_ms≈{ms_total}, "
            f"retr_ms≈{ms_retr}, prep_ms≈{ms_prep}, gen_ms≈{ms_gen}, "
            f"embed_ms≈{t_embed}, qdrant_ms≈{t_qdrant}, rerank_ms≈{t_rerank}"
        )

    print("\n=== Overall ===")
    ms_total_all = safe_mean([r.get("ms_total") for r in rows])
    e2e_all = safe_mean([r.get("e2e_ms") for r in rows])
    ms_retr_all = safe_mean([r.get("ms_retr") for r in rows])
    ms_gen_all = safe_mean([r.get("ms_gen") for r in rows])
    t_embed_all = safe_mean([r.get("t_embed_ms") for r in rows])
    t_qdrant_all = safe_mean([r.get("t_qdrant_ms") for r in rows])
    t_rerank_all = safe_mean([r.get("t_rerank_ms") for r in rows])
    ok_rate_all = round(100.0 * sum(1 for r in rows if r.get("ok")) / max(len(rows), 1), 1)
    ms_prep_all = safe_mean([r.get("ms_prep") for r in rows])
    print(
        f"ok={ok_rate_all}%, e2e_ms≈{e2e_all}, total_ms≈{ms_total_all}, "
        f"retr_ms≈{ms_retr_all}, prep_ms≈{ms_prep_all}, gen_ms≈{ms_gen_all}, "
        f"embed_ms≈{t_embed_all}, qdrant_ms≈{t_qdrant_all}, rerank_ms≈{t_rerank_all}\n"
    )

def main():
    # Warm-up to avoid first-call spikes (model/page cache, Qdrant cache)
    for _ in range(2):
        _ = call_chat(QUERIES[0])
        time.sleep(0.1)

    print(
        f"[probe] API_URL={API_URL}")
    print(
        f"[probe] queries={QUERIES}")
    print(
        f"[probe] runs per query={RUNS_PER_QUERY}; sleep={SLEEP_BETWEEN}s")
    rows: List[Dict[str, Any]] = []

    for q in QUERIES:
        for i in range(1, RUNS_PER_QUERY + 1):
            res = call_chat(q)
            t = dt.datetime.now().isoformat(timespec="seconds")
            timing = res.get("timing", {}) or {}

            row = {
                "ts": t,
                "query": q,
                "run_idx": i,
                "status": res.get("status"),
                "ok": res.get("ok"),
                "error": res.get("error"),
                "answer_len": res.get("answer_len"),
                "sources_len": res.get("sources_len"),
                "ms_retr": timing.get("ms_retr"),
                "ms_prep": timing.get("ms_prep"),
                "ms_gen": timing.get("ms_gen"),
                "ms_total": timing.get("ms_total"),
                "e2e_ms": res.get("e2e_ms"),
                "retr_k": timing.get("retr_k"),
                "selected_k": timing.get("selected_k"),
                "model": timing.get("model"),
                "top_score": timing.get("top_score"),
                # NEW: retriever internals
                "t_embed_ms": timing.get("t_embed_ms"),
                "t_qdrant_ms": timing.get("t_qdrant_ms"),
                "t_rerank_ms": timing.get("t_rerank_ms"),
                "k_dense": timing.get("k_dense"),
                "k_prefilter": timing.get("k_prefilter"),
                "k_rerank": timing.get("k_rerank"),
                "keep_top": timing.get("keep_top"),
                "prefilter_for_rerank": timing.get("prefilter_for_rerank"),
                "rerank_batch_size": timing.get("rerank_batch_size"),
            }
            rows.append(row)
            print(
                f"[{t}] q={q!r} run={i} ok={row['ok']} status={row['status']} "
                f"e2e_ms={row['e2e_ms']} total_ms={row['ms_total']} retr_ms={row['ms_retr']} "
                f"prep_ms={row['ms_prep']} gen_ms={row['ms_gen']} "
                f"embed_ms={row['t_embed_ms']} qdrant_ms={row['t_qdrant_ms']} rerank_ms={row['t_rerank_ms']}"
            )

            time.sleep(SLEEP_BETWEEN)

    write_csv(rows, OUT_CSV)
    print(f"\n[probe] wrote {len(rows)} rows → {OUT_CSV}")
    summarize(rows)


if __name__ == "__main__":
    main()