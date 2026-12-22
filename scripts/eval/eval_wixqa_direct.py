#!/usr/bin/env python3
import os, json, time, argparse, csv
from typing import List, Dict, Any
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer

# Fixed paths
DEFAULT_SPLIT = '/app/data/export/wixqa/wixqa_expertwritten_test.jsonl'
DEFAULT_OUT   = '/app/data/export/wixqa/wixqa_expertwritten_retrieval_direct.csv'

def load_jsonl(path: str):
    with open(path, 'r', encoding='utf-8') as f:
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

def evaluate(split_path: str, topk_list: List[int], collection: str, embed_model: str, limit: int):
    model = SentenceTransformer(embed_model)
    qc = QdrantClient(url=os.getenv('QDRANT_URL','http://qdrant:6333').rstrip('/'))

    results = {k: {'n': 0, 'hit': 0, 'mrr': 0.0, 'lat_ms': []} for k in topk_list}

    for row in load_jsonl(split_path):
        q = row['question']
        gold_ids = [str(x) for x in row.get('article_ids', [])]

        t0 = time.time()
        qv = model.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()
        sr = qc.search(collection_name=collection, query_vector=qv, limit=limit, with_payload=True)
        lat_ms = (time.time() - t0) * 1000.0

        pred_ids = []
        for p in sr:
            payload = getattr(p, 'payload', None) or {}
            kb_id = payload.get('kb_id') or payload.get('parent_id') or payload.get('page_id')
            if kb_id:
                pred_ids.append(str(kb_id))

        for K in topk_list:
            k_pred_ids = pred_ids[:K]
            results[K]['n'] += 1
            results[K]['hit'] += hit_at_k(gold_ids, k_pred_ids)
            results[K]['mrr'] += mrr_at_k(gold_ids, k_pred_ids)
            results[K]['lat_ms'].append(lat_ms)

    summary = []
    for K in topk_list:
        n = results[K]['n'] or 1
        avg_hit = results[K]['hit'] / n
        mrr_k = results[K]['mrr'] / n
        lat_list = results[K]['lat_ms']
        p50 = float(np.percentile(lat_list,50)) if lat_list else 0.0
        p95 = float(np.percentile(lat_list,95)) if lat_list else 0.0
        summary.append({
            'K': K, 'n': n,
            'Hit@K': round(avg_hit,4),
            'Recall@K': round(avg_hit,4),
            'MRR@K': round(mrr_k,4),
            'Latency_p50_ms': round(p50,1),
            'Latency_p95_ms': round(p95,1),
        })
    return {'per_k': summary}

def write_csv(out_path: str, rows: List[Dict[str, Any]]):
    fieldnames = ['K','n','Hit@K','Recall@K','MRR@K','Latency_p50_ms','Latency_p95_ms']
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows: w.writerow(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default=DEFAULT_SPLIT)
    ap.add_argument('--collection', default='wix_kb_corpus')
    ap.add_argument('--embed_model', default='/models/bge-m3')
    ap.add_argument('--limit', type=int, default=30, help='Qdrant top-k to fetch before slicing to K')
    ap.add_argument('--topk', default='5,10,20')
    ap.add_argument('--out_csv', default=DEFAULT_OUT)
    args = ap.parse_args()

    topk = [int(x) for x in args.topk.split(',')]
    res = evaluate(args.split, topk, args.collection, args.embed_model, args.limit)
    write_csv(args.out_csv, res['per_k'])
    print(f'[ok] wrote {args.out_csv}')
    for row in res['per_k']:
        print(row)

if __name__ == '__main__':
    main()