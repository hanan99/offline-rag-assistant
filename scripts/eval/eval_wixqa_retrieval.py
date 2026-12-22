#!/usr/bin/env python3
import os, json, time, argparse, csv
from typing import List, Dict, Any
import numpy as np

# ---- FIXED PATHS (your files) ----
DEFAULT_SPLIT = "/app/data/export/wixqa/wixqa_expertwritten_test.jsonl"
DEFAULT_OUT   = "/app/data/export/wixqa/wixqa_expertwritten_retrieval.csv"
# You can run again with --split pointing to:
#   /app/data/export/wixqa/wixqa_simulated_test.jsonl
#   /app/data/export/wixqa/wixqa_synthetic_test.jsonl
# ----------------------------------

RETRIEVER_IMPORT_OK = True
try:
    import sys
    sys.path.append('/app')  
    from app.retrieval.retriever import Retriever  # retriever
except Exception:
    RETRIEVER_IMPORT_OK = False
    import requests

def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def hit_at_k(gold: List[str], pred_ids: List[str]) -> int:
    gold_set = set(gold)
    return 1 if any(pid in gold_set for pid in pred_ids) else 0

def mrr_at_k(gold: List[str], pred_ids: List[str]) -> float:
    gold_set = set(gold)
    for rank, pid in enumerate(pred_ids, start=1):
        if pid in gold_set:
            return 1.0 / rank
    return 0.0

def enrich_with_kbid_from_qdrant(collection: str, preds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Gather ids that lack kb_id
    missing = []
    for p in preds:
        payload = p.get('payload') or {}
        if not payload.get('kb_id'):
            if p.get('id') is not None:
                missing.append(p['id'])
    if not missing:
        return preds

    qc = QdrantClient(url=os.getenv('QDRANT_URL', 'http://qdrant:6333').rstrip('/'))
    # Qdrant expects integer or string ids; we keep as-is
    # Use retrieve (faster than scroll) when you know the ids
    try:
        got = qc.retrieve(collection_name=collection, ids=missing, with_payload=True)
    except Exception:
        # Some SDKs before 1.8 lack retrieve; fallback to points scroll by filter is overkill.
        # We'll just return original preds in that case.
        return preds

    # Map id -> payload
    by_id = {}
    for g in got:
        try:
            gid = g.id
        except AttributeError:
            gid = g.get('id')
        pay = getattr(g, 'payload', None) or g.get('payload') or {}
        by_id[str(gid)] = pay

    # Inject kb_id/title/source if present
    for p in preds:
        pid = p.get('id')
        payload = p.get('payload') or {}
        if pid is None:
            continue
        extra = by_id.get(str(pid))
        if not extra:
            continue
        # merge but do not delete existing keys
        for k in ('kb_id','title','source'):
            v = extra.get(k)
            if v is not None:
                if 'payload' not in p or p['payload'] is None:
                    p['payload'] = {}
                p['payload'][k] = v
    return preds

def evaluate(split_path: str, topk_list: List[int], collection: str, api_url: str, use_reranker: bool):
    results = {k: {'n': 0, 'hit': 0, 'mrr': 0.0, 'lat_ms': []} for k in topk_list}

    if RETRIEVER_IMPORT_OK:
        os.environ['QDRANT_COLLECTION'] = collection
        os.environ['USE_RERANKER'] = 'true' if use_reranker else 'false'
        retr = Retriever()
        def _search(q: str):
            t0 = time.time()
            hits = retr.search(q)  # expected: each hit has id, score, payload (may be partial)
            lat = (time.time() - t0) * 1000.0
            # Back-fill kb_id if missing
            hits = enrich_with_kbid_from_qdrant(collection, hits)
            # Map to (kb_id, score)
            out = []
            for h in hits:
                payload = h.get('payload') or {}
                kb_id = payload.get('kb_id') or payload.get('parent_id') or payload.get('page_id')
                score = h.get('score') or payload.get('score')
                if kb_id is not None:
                    out.append({'kb_id': str(kb_id), 'score': float(score) if score is not None else 0.0})
            return out, lat
    else:
        def _search(q: str):
            t0 = time.time()
            r = requests.post(f'{api_url}/search', json={'q': q}, timeout=120)
            r.raise_for_status()
            data = r.json()
            lat = (time.time() - t0) * 1000.0
            # Back-fill kb_id if missing
            data = enrich_with_kbid_from_qdrant(collection, data)
            out = []
            for item in data:
                payload = item.get('payload') or {}
                kb_id = payload.get('kb_id') or payload.get('parent_id') or payload.get('page_id')
                score = item.get('score') or payload.get('score')
                if kb_id is not None:
                    out.append({'kb_id': str(kb_id), 'score': float(score) if score is not None else 0.0})
            return out, lat

    for row in load_jsonl(split_path):
        q = row['question']
        gold_ids = [str(x) for x in row.get('article_ids', [])]
        preds, lat_ms = _search(q)
        preds = sorted(preds, key=lambda x: x['score'], reverse=True)
        pred_ids = [p['kb_id'] for p in preds]

        for K in topk_list:
            k_pred_ids = pred_ids[:K]
            results[K]['n'] += 1
            results[K]['hit'] += hit_at_k(gold_ids, k_pred_ids)
            results[K]['mrr'] += mrr_at_k(gold_ids, k_pred_ids)
            results[K]['lat_ms'].append(lat_ms)

    summary = []
    for K in topk_list:
        n = results[K]['n'] or 1
        hit = results[K]['hit']
        mrr = results[K]['mrr']
        lat_list = results[K]['lat_ms']
        avg_hit = hit / n
        recall_at_k = avg_hit
        mrr_k = mrr / n
        p50 = float(np.percentile(lat_list, 50)) if lat_list else 0.0
        p95 = float(np.percentile(lat_list, 95)) if lat_list else 0.0
        summary.append({
            'K': K, 'n': n,
            'Hit@K': round(avg_hit, 4),
            'Recall@K': round(recall_at_k, 4),
            'MRR@K': round(mrr_k, 4),
            'Latency_p50_ms': round(p50, 1),
            'Latency_p95_ms': round(p95, 1),
        })
    return {'per_k': summary}

def write_csv(out_path: str, rows: List[Dict[str, Any]]):
    fieldnames = ['K','n','Hit@K','Recall@K','MRR@K','Latency_p50_ms','Latency_p95_ms']
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()
        for r in rows: w.writerow(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default=DEFAULT_SPLIT)
    ap.add_argument('--collection', default='wix_kb_corpus')
    ap.add_argument('--api_url', default=os.getenv('API_URL', 'http://api:8000'))
    ap.add_argument('--use_reranker', action='store_true')
    ap.add_argument('--topk', default='5,10,20')
    ap.add_argument('--out_csv', default=DEFAULT_OUT)
    args = ap.parse_args()

    topk = [int(x) for x in args.topk.split(',')]
    res = evaluate(args.split, topk, args.collection, args.api_url, args.use_reranker)
    write_csv(args.out_csv, res['per_k'])
    print(f'[ok] wrote {args.out_csv}')
    for row in res['per_k']:
        print(row)

if __name__ == '__main__':
    main()