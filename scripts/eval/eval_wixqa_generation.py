#!/usr/bin/env python3
# script/eval/eval_wixqa_generation.py
# -*- coding: utf-8 -*-
"""
WixQA evaluation with two modes:
  - expertwritten: compare against expert gold answers (EM, F1, ROUGE-1/2/L, BLEU)
  - simulator: LLM-as-judge scoring of the model answer (Factuality, Helpfulness in [0..1])

Resumable: keeps a JSON state with last processed index and appends rows to CSV.

Assumptions:
- Dataset JSONL has fields: {"question": "...", "answer": "..."}  (gold under "answer")
- Your API serves POST /chat with body {"query": "..."} and returns {"answer": "...", "retrieval_metrics": {...}}.
"""

import os, sys, json, time, argparse, csv, re, math, statistics, string, requests
from typing import List, Dict, Any, Tuple
import numpy as np

# ----- Defaults (adjustable) -----
DEFAULT_SPLIT  = os.getenv('WIXQA_SPLIT',  '/app/data/export/wixqa/wixqa_synthetic_test.jsonl')
DEFAULT_OUT    = os.getenv('WIXQA_OUT',    '/app/data/export/wixqa/wixqa_eval_results.csv')
DEFAULT_STATE  = os.getenv('WIXQA_STATE',  '/app/data/export/wixqa/wixqa_eval_state.json')
API_URL        = os.getenv('API_URL',      'http://api:8000').rstrip('/')
TIMEOUT_S      = float(os.getenv('EVAL_TIMEOUT', '120'))
TOPK_KEEP      = int(os.getenv('EVAL_TOPK_KEEP', '12'))  # for info only; real topK is controlled by the API
# ---------------------------------

# ---------- IO helpers ----------
def load_jsonl(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def load_state(path: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path,'r',encoding='utf-8') as f:
            return json.load(f)
    return {"processed": 0}

def save_state(path: str, s: Dict[str, Any]):
    tmp = path + ".tmp"
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def open_csv(out_path: str, fieldnames: List[str]):
    exists = os.path.exists(out_path)
    is_empty = False
    if exists:
        try:
            is_empty = os.path.getsize(out_path) == 0
        except OSError:
            is_empty = True
    f = open(out_path, 'a', newline='', encoding='utf-8')
    w = csv.DictWriter(f, fieldnames=fieldnames)
    if (not exists) or is_empty:
        w.writeheader()
    return f, w, exists and (not is_empty)


# ---------- Normalization & metrics ----------
_punc_tbl = str.maketrans('', '', string.punctuation)

def _norm_loose(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.strip().lower()
    s = s.strip("\"'`“”‘’")           # strip common quotes
    s = s.translate(_punc_tbl)         # drop punctuation
    s = _ws.sub(' ', s)                # collapse spaces
    return s

def soft_em(pred: str, gold: str) -> int:
    return int(_norm_loose(pred) == _norm_loose(gold))


_ws = re.compile(r'\s+')

def _norm(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.strip()
    s = _ws.sub(' ', s)
    return s

def _tok(s: str) -> List[str]:
    s = s.lower()
    s = re.sub(r'[^a-z0-9àèéìòóùçäöüß]+',' ', s)  # keep common EU letters
    return [t for t in s.split() if t]

def ngrams(tokens: List[str], n: int):
    return list(zip(*[tokens[i:] for i in range(n)]))

def exact_match(pred: str, gold: str) -> int:
    return int(_norm(pred).lower() == _norm(gold).lower())

def f1(pred: str, gold: str) -> float:
    p = _tok(pred); g = _tok(gold)
    if not p and not g: return 1.0
    if not p or not g:  return 0.0
    from collections import Counter
    pc, gc = Counter(p), Counter(g)
    overlap = sum((pc & gc).values())
    if overlap == 0: return 0.0
    prec = overlap / max(1, len(p))
    rec  = overlap / max(1, len(g))
    return 2 * prec * rec / (prec + rec)

def bleu(pred: str, gold: str, max_n: int = 4) -> float:
    p = _tok(pred); g = _tok(gold)
    if not p or not g: return 0.0
    from collections import Counter
    precisions = []
    for n in range(1, max_n+1):
        pn = Counter(ngrams(p, n))
        gn = Counter(ngrams(g, n))
        overlap = sum((pn & gn).values())
        total = max(1, sum(pn.values()))
        precisions.append(overlap/total)
    bp = 1.0 if len(p) > len(g) else math.exp(1 - len(g)/max(1,len(p)))
    gm = math.exp(sum(math.log(max(x,1e-9)) for x in precisions)/max_n)
    return bp * gm

def rouge_n(pred: str, gold: str, n: int) -> float:
    p = _tok(pred); g = _tok(gold)
    if not p or not g: return 0.0
    from collections import Counter
    pn = Counter(ngrams(p, n)); gn = Counter(ngrams(g, n))
    overlap = sum((pn & gn).values())
    return overlap / max(1, sum(gn.values()))  # recall-style ROUGE-N

def rouge_l(pred: str, gold: str) -> float:
    a, b = _norm(pred), _norm(gold)
    if not a or not b: return 0.0
    # char-level LCS approx
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n):
        for j in range(m):
            dp[i+1][j+1] = dp[i][j]+1 if a[i]==b[j] else max(dp[i][j+1], dp[i+1][j])
    L = dp[n][m]
    prec = L/max(1,n); rec=L/max(1,m)
    return 2*prec*rec/max(prec+rec,1e-9)

# ---------- API calls ----------
def call_chat(query: str) -> Dict[str, Any]:
    """Call your FastAPI /chat endpoint. Adjust keys if your API differs."""
    r = requests.post(f"{API_URL}/chat", json={"q": query}, timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()

def call_judge(prompt: str, max_tokens: int = 8) -> str:
    """Use the same API to get a scalar judgment text (simulator mode)."""
    # We reuse /chat to avoid adding another model path; your system prompt should not block numeric outputs.
    r = requests.post(f"{API_URL}/chat", json={"q": prompt}, timeout=TIMEOUT_S)

    r.raise_for_status()
    return (r.json().get("answer") or r.text or "").strip()

_num_re = re.compile(r'(\d+(?:\.\d+)?)')

def _score_1to5_to_0to1(txt: str, default: float = 3.0) -> float:
    m = _num_re.search(txt or "")
    val = float(m.group(1)) if m else default
    return max(0.0, min(1.0, (val-1.0)/4.0))  # map 1..5 -> 0..1

# ---------- Simulator prompts ----------
FACTUALITY_JUDGE = (
    "Sei un giudice di accuratezza fattuale. Valuta da 1 a 5 quanto bene la Risposta "
    "contiene le informazioni essenziali della Risposta di Riferimento (gold) per la domanda data. "
    "Restituisci SOLO un numero 1..5.\n\n"
    "Domanda:\n{q}\n\nRiferimento (gold):\n{gold}\n\nRisposta del sistema:\n{pred}\n\nVoto (1..5):"
)

HELPFULNESS_JUDGE = (
    "Sei un giudice di utilità. Valuta da 1 a 5 quanto la Risposta è chiara, strutturata e direttamente utile "
    "per la domanda, citando o facendo riferimento al contesto quando opportuno. Restituisci SOLO un numero 1..5.\n\n"
    "Domanda:\n{q}\n\nRiferimento (gold):\n{gold}\n\nRisposta del sistema:\n{pred}\n\nVoto (1..5):"
)

# ---------- Main evaluation ----------
def evaluate(split_path: str, out_csv: str, state_path: str, mode: str, max_n: int = 0):
    assert mode in ("expertwritten", "simulator", "both"), "mode must be expertwritten|simulator|both"

    # CSV schema
    fields = [
        "idx","question","gold","pred","em", "soft_em","f1","rouge1","rouge2","rougeL","bleu",
        "fact_sim","help_sim","latency_s",
        "k_dense","k_rerank","t_embed_ms","t_qdrant_ms","t_rerank_ms"
    ]

    f_csv, writer, _ = open_csv(out_csv, fields)
    state = load_state(state_path)
    processed = int(state.get("processed", 0))
    n_done = 0

    try:
        for idx, ex in enumerate(load_jsonl(split_path)):
            if idx < processed:
                continue
            if max_n and n_done >= max_n:
                break

            q    = ex.get("question") or ex.get("query") or ""
            gold = ex.get("answer") or ex.get("gold") or ""

            t0 = time.time()
            try:
                js = call_chat(q)
                pred = _norm(js.get("answer") or js.get("text") or "")
            except Exception as e:
                # Record a failed row to allow resume
                writer.writerow({
                    "idx": idx, "question": q, "gold": gold, "pred": "",
                    "em": 0, "f1": 0.0, "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "bleu": 0.0,
                    "fact_sim": "", "help_sim": "", "latency_s": round(time.time()-t0,3),
                    "k_dense": "", "k_rerank": "", "t_embed_ms": "", "t_qdrant_ms": "", "t_rerank_ms": ""
                })
                f_csv.flush()
                state["processed"] = idx + 1
                save_state(state_path, state)
                n_done += 1
                continue

            latency = time.time() - t0
            rm = js.get("retrieval_metrics") or {}
            row = {
                "idx": idx,
                "question": q,
                "gold": gold,
                "pred": pred,
                "em": exact_match(pred, gold),
                "soft_em": soft_em(pred, gold),
                "f1": round(f1(pred, gold), 4),
                "rouge1": round(rouge_n(pred, gold, 1), 4),
                "rouge2": round(rouge_n(pred, gold, 2), 4),
                "rougeL": round(rouge_l(pred, gold), 4),
                "bleu": round(bleu(pred, gold), 4),
                "fact_sim": "",
                "help_sim": "",
                "latency_s": round(latency, 3),
                "k_dense": rm.get("k_dense",""),
                "k_rerank": rm.get("k_rerank",""),
                "t_embed_ms": rm.get("t_embed_ms",""),
                "t_qdrant_ms": rm.get("t_qdrant_ms",""),
                "t_rerank_ms": rm.get("t_rerank_ms",""),
            }

            if mode in ("simulator","both"):
                try:
                    ftxt = call_judge(FACTUALITY_JUDGE.format(q=q, gold=gold, pred=pred))
                    htxt = call_judge(HELPFULNESS_JUDGE.format(q=q, gold=gold, pred=pred))
                    row["fact_sim"] = round(_score_1to5_to_0to1(ftxt), 4)
                    row["help_sim"] = round(_score_1to5_to_0to1(htxt), 4)
                except Exception:
                    row["fact_sim"] = ""
                    row["help_sim"] = ""

            writer.writerow(row)
            f_csv.flush()

            state["processed"] = idx + 1
            save_state(state_path, state)
            n_done += 1
    finally:
        f_csv.close()

    # Summary
    import pandas as pd
    df = pd.read_csv(out_csv)
    n = len(df)
    def m(name, dflt=0.0):
        return round(float(df[name].mean()), 4) if name in df and len(df[name].dropna()) else dflt

    p50 = round(float(df["latency_s"].median()), 3) if "latency_s" in df else 0.0
    p95 = round(float(df["latency_s"].quantile(0.95)), 3) if "latency_s" in df else 0.0

    summary = {
        "n": n,
        "EM": m("em"),
        "F1": m("f1"),
        "ROUGE1": m("rouge1"),
        "ROUGE2": m("rouge2"),
        "ROUGE-L": m("rougeL"),
        "BLEU": m("bleu"),
        "Fact_sim": m("fact_sim",""),
        "Help_sim": m("help_sim",""),
        "Latency_p50_s": p50,
        "Latency_p95_s": p95,
    }
    print("[summary]", json.dumps(summary, ensure_ascii=False))
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=DEFAULT_SPLIT, help="Path to WixQA JSONL")
    ap.add_argument("--out", default=DEFAULT_OUT, help="CSV output path")
    ap.add_argument("--state", default=DEFAULT_STATE, help="State file path")
    ap.add_argument("--mode", choices=["expertwritten","simulator","both"], default="both")
    ap.add_argument("--max_n", type=int, default=0, help="Cap number of examples (0 = all)")
    args = ap.parse_args()
    sys.exit(evaluate(args.split, args.out, args.state, args.mode, args.max_n))

if __name__ == "__main__":
    main()
