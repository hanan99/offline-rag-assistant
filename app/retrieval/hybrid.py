# app/retrieval/hybrid.py
# Minimal BM25 using rank_bm25 (pip install rank_bm25 in your image)

from rank_bm25 import BM25Okapi
import re

class TinyBM25:
    def __init__(self, docs, ids):
        tok = lambda t: re.findall(r"\w+", (t or "").lower())
        self.tokens = [tok(d) for d in docs]
        self.ids = ids
        self.bm = BM25Okapi(self.tokens)

    def search(self, q, topk=20):
        scores = self.bm.get_scores(re.findall(r"\w+", q.lower()))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:topk]
        return [(self.ids[i], float(scores[i])) for i in order]
