# app/retrieval/retriever.py
# ✅✅
from __future__ import annotations  # Allows postponed evaluation of type hints.

import json
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import requests
from sentence_transformers import CrossEncoder, SentenceTransformer

from core.settings import (
    CHAT_K_DENSE,
    CHAT_K_LEX,
    CHAT_K_FUSED,
    CHAT_K_RERANK,
    RRF_K,
    MIN_S,
    TOP_K,
    QDRANT_URL,
    QDRANT_COLLECTION,
    EMBED_MODEL_PATH,
    USE_RERANKER,
    RERANKER_MODEL,
    RERANKER_KEEP_TOP,
    PREFILTER_FOR_RERANK,
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_CHARS,
    USE_MMR,
    HNSW_EF,
    QDRANT_TIMEOUT,
    QDRANT_RETRY,
    USE_LEXICAL,
    LEXICAL_DB_PATH,
    LEXICAL_TOP_K,
    CHAT_DENSE_CAP,
    DEFAULT_SCOPE,
)



os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")  # Forces Hugging Face transformers to work offline.
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")  # Prevents accidental dataset downloads.
os.environ.setdefault("HF_HOME", "/models/hf")  # Default HF cache/model directory inside the container.

_QDRANT_SESSION = requests.Session()  # Reuse HTTP connections for Qdrant calls (faster, fewer TCP handshakes).

# Only include the Qdrant payload fields we actually use.
# Smaller payloads mean faster HTTP responses and less JSON parsing overhead.
_PAYLOAD_INCLUDE = tuple(
    s.strip()
    for s in os.getenv(
        "QDRANT_PAYLOAD_INCLUDE",
        (
            "title,source,text,parent_id,ticket_id,ticket_number,"
            "page_id,rev_id,created,created_date,changed,"
            "customer_id,owner,owner_name,assigned_agent,"
            "status,queue,ticket_chunk_type,"
            "id,url,link,meta,metadata"
        ),
    ).split(",")
    if s.strip()
)
_VALID_SCOPES = {"mixed", "wiki", "znuny"}

_COLLECTION = QDRANT_COLLECTION 

IP_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
HOSTLIKE_RE = re.compile(r"\b[a-zA-Z0-9][a-zA-Z0-9._-]{2,}\b")


def _extract_ip_tokens(q: str) -> List[str]:
    return IP_RE.findall(q or "")


def _extract_hostlike_tokens(q: str) -> List[str]:
    out = []
    for t in HOSTLIKE_RE.findall(q or ""):
        tl = t.lower()
        if IP_RE.fullmatch(tl):
            continue
        if tl in {"ip", "server", "host", "hostname", "address"}:
            continue
        out.append(t)
    return out

_DEFAULT_SCOPE = (DEFAULT_SCOPE or "mixed").strip().lower()
if _DEFAULT_SCOPE not in _VALID_SCOPES:
    _DEFAULT_SCOPE = "mixed"


def _add_scope_filter(must: List[Dict[str, Any]], scope_key: str) -> None:
    """
    Apply logical source scope inside the unified Qdrant collection.

    mixed -> no source restriction
    wiki  -> source is wiki39 or wiki2
    znuny -> source is znuny
    """
    sk = (scope_key or "mixed").strip().lower()

    if sk == "wiki":
        must.append({
            "key": "source",
            "match": {"any": ["wiki39", "wiki2"]},
        })
    elif sk == "znuny":
        must.append({
            "key": "source",
            "match": {"value": "znuny"},
        })

def _l2_norm(vec: np.ndarray) -> np.ndarray:
    """
    L2-normalize a vector in float32.

    Qdrant cosine similarity behaves most consistently when vectors are unit-normalized.
    """
    v = vec.astype("float32", copy=False)                                   # Ensures the vector uses float32 without unnecessary copies.
    n = np.linalg.norm(v) + 1e-12                                           # Small epsilon avoids division-by-zero edge cases.
    return (v / n).astype("float32")                                        # Returns a normalized float32 vector.


def rrf_fuse(
    dense_hits: List[dict],
    lex_hits: List[dict],
    *,
    k: int = 60,
    rrf_k: int = 60,
    w_dense: float = 1.0,
    w_lex: float = 1.0,
) -> List[dict]:
    """
    Reciprocal Rank Fusion (RRF).

    Combines dense and lexical ranked lists into one fused ranking.
    Each hit should look roughly like:
      {"id": ..., "score": ..., "payload": ...}

    Output hits keep original fields and also receive:
      - "_rrf": fused rank score
    """
    by_id: Dict[str, dict] = {}

    def _hid(h: dict) -> str:
        p = h.get("payload") or {}

        # Prefer stable business identifiers first so dense + lexical hits dedupe correctly.
        for key in ("id", "doc_id", "page_id", "ticket_id", "parent_id", "ticket_number"):
            v = h.get(key) or p.get(key)
            if v not in (None, "", "None", "null"):
                return f"{key}:{v}"

        hid = h.get("id")
        if hid not in (None, "", "None", "null"):
            return f"qid:{hid}"

        # Last resort: source + title.
        return f"fallback:{(p.get('source') or '')}:{(p.get('title') or '')}"

    # Dense ranking contribution.
    for rank, h in enumerate(dense_hits, start=1):
        hid = _hid(h)
        base = by_id.get(hid)
        if base is None:
            base = dict(h)
            base["_rrf"] = 0.0
            by_id[hid] = base
        base["_rrf"] += w_dense * (1.0 / (rrf_k + rank))

    # Lexical ranking contribution.
    for rank, h in enumerate(lex_hits, start=1):
        hid = _hid(h)
        base = by_id.get(hid)
        if base is None:
            base = dict(h)
            base["_rrf"] = 0.0
            by_id[hid] = base
        base["_rrf"] += w_lex * (1.0 / (rrf_k + rank))

    fused = list(by_id.values())
    fused.sort(key=lambda x: float(x.get("_rrf") or 0.0), reverse=True)
    return fused[:k]


class Retriever:
    """
    Process-wide retriever used by the API.

    Responsibilities:
      - Build dense query embeddings with SentenceTransformer.
      - Search the configured Qdrant collection with cosine similarity.
      - Optionally run lexical BM25 retrieval from SQLite FTS5.
      - Optionally fuse dense + lexical with RRF.
      - Optionally rerank a small chat candidate set with CrossEncoder.
      - Expose lightweight timing/counter metrics via self.last_metrics.
    """

    def __init__(
        self,
        qdrant_url: str = QDRANT_URL,
        default_scope: str = _DEFAULT_SCOPE,
        embed_model_path: str = EMBED_MODEL_PATH,
        min_score: float = MIN_S,
        top_k: int = TOP_K,
        use_reranker: bool = USE_RERANKER,
        reranker_model: str = RERANKER_MODEL,
        reranker_keep_top: int = RERANKER_KEEP_TOP,
    ):
        # ---- Configuration ----
        self.qdrant_url = qdrant_url.rstrip("/")                                    # Base Qdrant URL inside Docker network.
        self.default_scope = (default_scope or _DEFAULT_SCOPE).strip().lower()
        if self.default_scope not in _VALID_SCOPES:
            self.default_scope = _DEFAULT_SCOPE

        self._checked_collections: set[str] = set()                                 # Cache successful collection checks so we do not re-check on every query.
        self.min_score = float(min_score)
        self.top_k = int(top_k)
        self.keep_top = max(1, int(reranker_keep_top))                              # Never keep fewer than 1 candidate after rerank/trim.
        self._embed_lock = threading.Lock()                                         # Guards SentenceTransformer.encode in multi-thread request scenarios.
        self._rerank_lock = threading.Lock()                                        # Guards CrossEncoder.predict in multi-thread request scenarios.
        self._lex_local = threading.local()                                         # Keeps one SQLite connection per thread.
        self.last_metrics: Dict[str, Any] = {}                                      # Last retrieval metrics exposed to /diag/retriever.

        # Limit torch CPU parallelism to avoid oversubscribing the VM.
        try:
            import torch

            torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "2")))
            torch.set_num_interop_threads(int(os.getenv("TORCH_NUM_INTEROP_THREADS", "1")))
        except Exception:
            pass

        # ---- Embedder (CPU, local path) ----
        t0 = time.time()
        self.embedder = SentenceTransformer(embed_model_path, device="cpu")                             # Local embedding model for dense retrieval.
        probe = self.embedder.encode(["ping"], convert_to_numpy=True, normalize_embeddings=False)[0]    # One probe vector to determine dimension.
        self.dim = int(probe.shape[0])                                                                  # Dense vector dimension expected by Qdrant collections.
        self._ensure_collection("mixed")                                                  # Validate default collection exists and matches embedding dimension.
        self._log(f"embedder ready: dim={self.dim} model={embed_model_path} in {time.time() - t0:.1f}s")

        # ---- Optional CrossEncoder reranker ----
        self.reranker = None
        self.rerank_batch = int(RERANKER_BATCH_SIZE)
        if use_reranker:
            self._log(f"reranker loading: model={reranker_model!r} exists={os.path.exists(reranker_model)}")
            try:
                max_len = int(os.getenv("RERANKER_MAX_LEN", "256"))
                self.reranker = CrossEncoder(reranker_model, device="cpu", max_length=max_len)          # Pairwise scorer for (query, passage).
                try:
                    self.reranker.model.eval()                                                          # Put model in inference mode if available.
                except Exception:
                    pass
                self._log(f"reranker ready: {reranker_model} max_len={max_len} keep_top={self.keep_top}")
            except Exception as e:
                self._log(f"reranker disabled (load failed): {e}")                                      # Fail open: retrieval still works without reranker.

        self._log(
            f"rerank enabled={bool(self.reranker)} "
            f"prefilter={PREFILTER_FOR_RERANK} "
            f"batch={self.rerank_batch} "
            f"max_chars={RERANKER_MAX_CHARS} "
            f"mmr={USE_MMR}"
        )

    def embed_query(self, text: str) -> np.ndarray:
        """
        Encode a user query into a dense embedding.

        Prefixing with "query: " matches E5-style usage and is harmless for similar embedding families.
        """
        q = "query: " + (text or "").strip()
        with self._embed_lock:
            v = self.embedder.encode([q], convert_to_numpy=True, normalize_embeddings=False)[0]
        return _l2_norm(v)

    @staticmethod
    def _fts5_safe(q: str) -> str:
        q = (q or "").strip()
        if not q:
            return ""

        q = re.sub(r"[^\w\s.\-@]", " ", q)
        q = " ".join(q.split())

        terms = []
        for tok in q.split():
            tok = tok.strip()
            if not tok:
                continue
            if any(ch in tok for ch in (".", "-", "_", "@")):
                terms.append(f'"{tok}"')
            else:
                terms.append(tok)

        if not terms:
            return ""

        if len(terms) <= 3:
            return " AND ".join(terms)
        return " OR ".join(terms)

    def _get_lex_con(self) -> sqlite3.Connection:
        """
        Return a per-thread read-only SQLite connection for lexical search.
        """
        con = getattr(self._lex_local, "con", None)
        if con is None:
            con = sqlite3.connect(f"file:{LEXICAL_DB_PATH}?mode=ro", uri=True)  # Read-only DB connection to the FTS5 index.
            con.row_factory = sqlite3.Row
            self._lex_local.con = con
        return con

    def close_lex_con(self) -> None:
        """
        Close the current thread's lexical SQLite connection if one exists.
        """
        con = getattr(self._lex_local, "con", None)
        if con is not None:
            try:
                con.close()
            finally:
                self._lex_local.con = None

    def lexical_search(
        self,
        query: str,
        top_k: int,
        scope_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        BM25 search over the SQLite FTS5 index.

        Returns Qdrant-like hit dicts:
          {"id": ..., "score": ..., "_lex": ..., "payload": {...}, "_retrieval": "bm25"}
        """
        if not USE_LEXICAL:
            return []
        if not query or not query.strip():
            return []

        fts_query = self._fts5_safe(query)                                      # Converts raw query into an FTS5-safe AND query.
        if not fts_query:
            return []

        con = self._get_lex_con()
        cur = con.cursor()
        source_sql = ""
        params: List[Any] = [fts_query]

        sk = (scope_key or "").strip().lower()

        if sk == "wiki":
            source_sql = """
            AND (
                lower(source) LIKE '%mediawiki%'
                OR lower(source) IN ('wiki39', 'wiki2', 'docscomm')
            )
            """
        elif sk == "znuny":
            source_sql = """
            AND (
                lower(source) LIKE '%znuny%'
                OR lower(source) LIKE '%otrs%'
            )
            """

        sql = f"""
            SELECT title, text, source, doc_id, url, meta_json, bm25(docs_fts) AS bm25_score
            FROM docs_fts
            WHERE docs_fts MATCH ?
            {source_sql}
            ORDER BY bm25_score
            LIMIT ?;
        """

        params.append(int(top_k))
        rows = cur.execute(sql, params).fetchall()

        hits: List[Dict[str, Any]] = []
        seen = set()

        for r in rows:
            bm25_score = float(r["bm25_score"])                                             # In SQLite FTS5, smaller BM25 is better (often negative).
            score = 1.0 + (-bm25_score) if bm25_score < 0 else 1.0 / (1.0 + bm25_score)     # Convert to "higher is better" for easier downstream use.

            payload = {
                "title": r["title"] or "",
                "text": r["text"] or "",
                "source": r["source"] or "lexical",
                "url": r["url"] or "",
            }  # Mimics Qdrant payload shape.

            try:
                meta = json.loads(r["meta_json"] or "{}")
                if isinstance(meta, dict):
                    payload.update({k: v for k, v in meta.items() if v is not None})        # Merge metadata into payload for downstream parity.

                    # Normalize common aliases into the payload so dense/lexical hits dedupe better.
                    if "doc_id" not in payload and meta.get("doc_id") is not None:
                        payload["doc_id"] = meta["doc_id"]
                    if "ticket_id" not in payload and meta.get("TicketID") is not None:
                        payload["ticket_id"] = meta["TicketID"]
                    if "page_id" not in payload and meta.get("PageID") is not None:
                        payload["page_id"] = meta["PageID"]
                    if "parent_id" not in payload and meta.get("ParentID") is not None:
                        payload["parent_id"] = meta["ParentID"]
            except Exception:
                pass  # Ignore bad meta_json rows instead of failing the whole lexical search.

            if r["doc_id"] is not None and payload.get("doc_id") is None:
                payload["doc_id"] = str(r["doc_id"])  # Keep a stable document id in payload whenever available.

            if payload.get("link") is None and payload.get("url"):
                payload["link"] = payload["url"]  # Keep URL fields consistent with dense hits.

            stable_id = payload.get("id") or payload.get("ticket_id") or payload.get("page_id") or payload.get("parent_id") or str(r["doc_id"])
            key = (payload.get("source") or "lexical", str(stable_id))
            if key in seen:
                continue
            seen.add(key)

            hits.append({
                "id": str(stable_id),
                "score": 0.0,  # Dense score does not exist here; lexical score lives in _lex.
                "_lex": float(score),
                "payload": payload,
                "_retrieval": "bm25",
            })

        return hits


    def aggregation_search(
    self,
    subject: str,
    *,
    scope_key: Optional[str] = "wiki",
    limit: int = 5000,
) -> List[Dict[str, Any]]:
        """
        Wide FTS5 retrieval for collection-wide aggregation queries.

        This is independent from USE_LEXICAL so the normal chat retrieval
        path can remain dense/reranker-only while aggregation queries use
        the local FTS5 index explicitly.

        The caller must pass the extracted aggregation subject only,
        for example:
            Nutanix
            VMware
            Commvault
        """
        subject = (subject or "").strip()

        if not subject:
            return []

        fts_query = self._fts5_safe(subject)

        if not fts_query:
            return []

        con = self._get_lex_con()
        cur = con.cursor()

        source_sql = ""
        params: List[Any] = [fts_query]

        sk = (scope_key or "mixed").strip().lower()

        if sk == "wiki":
            source_sql = """
            AND (
                lower(source) LIKE '%mediawiki%'
                OR lower(source) IN ('wiki39', 'wiki2', 'docscomm')
            )
            """
        elif sk == "znuny":
            source_sql = """
            AND (
                lower(source) LIKE '%znuny%'
                OR lower(source) LIKE '%otrs%'
            )
            """

        safe_limit = min(
            max(int(limit), 1),
            50000,
        )

        sql = f"""
            SELECT
                title,
                text,
                source,
                doc_id,
                url,
                meta_json,
                bm25(docs_fts) AS bm25_score
            FROM docs_fts
            WHERE docs_fts MATCH ?
            {source_sql}
            ORDER BY bm25_score
            LIMIT ?;
        """

        params.append(safe_limit)

        rows = cur.execute(sql, params).fetchall()

        hits: List[Dict[str, Any]] = []

        for row in rows:
            payload = {
                "title": row["title"] or "",
                "text": row["text"] or "",
                "source": row["source"] or "",
                "url": row["url"] or "",
            }

            try:
                meta = json.loads(row["meta_json"] or "{}")
                if isinstance(meta, dict):
                    payload.update({
                        key: value
                        for key, value in meta.items()
                        if value is not None
                    })
            except Exception:
                pass

            if row["doc_id"] is not None and not payload.get("doc_id"):
                payload["doc_id"] = str(row["doc_id"])

            if payload.get("url") and not payload.get("link"):
                payload["link"] = payload["url"]

            bm25_score = float(row["bm25_score"])

            lexical_score = (
                1.0 + (-bm25_score)
                if bm25_score < 0
                else 1.0 / (1.0 + bm25_score)
            )

            hits.append({
                "id": str(payload.get("doc_id") or row["doc_id"] or ""),
                "score": 0.0,
                "_lex": lexical_score,
                "payload": payload,
                "_retrieval": "aggregation_fts5",
            })

        self._log(
            f"aggregation search subject={subject!r} "
            f"scope={sk} rows={len(rows)} "
            f"limit={safe_limit}"
        )

        return hits


    def _doc_key(self, h: Dict[str, Any]) -> tuple:
        """
        Build a stable dedupe key for one hit.
        """
        p = h.get("payload") or {}
        if h.get("id") is not None:
            return ("id", str(h["id"]))
        for k in ("id", "doc_id", "page_id", "ticket_id", "parent_id", "ticket_number"):
            v = p.get(k)
            if v:
                return (k, str(v))
        src = (p.get("source") or "").strip().lower()
        title = (p.get("title") or "").strip().lower()
        urlish = (p.get("link") or p.get("url") or "").strip()
        return ("fallback", src, title, urlish)

    def _merge_hits(self, a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge two hits that refer to the same underlying document.
        Dense score winner becomes the base; metadata is combined.
        """
        sa = float(a.get("score") or 0.0)
        sb = float(b.get("score") or 0.0)

        base = a if sa >= sb else b
        other = b if base is a else a

        bp = base.get("payload") or {}
        op = other.get("payload") or {}
        if op:
            merged_payload = dict(op)
            merged_payload.update(bp)  # Base hit wins field conflicts.
            base["payload"] = merged_payload

        lx_a = base.get("_lex")
        lx_b = other.get("_lex")
        if lx_a is None and lx_b is not None:
            base["_lex"] = lx_b
        elif lx_a is not None and lx_b is not None:
            base["_lex"] = float(max(lx_a, lx_b))  # Keep the better lexical score if both exist.

        if base.get("_rerank") is None and other.get("_rerank") is not None:
            base["_rerank"] = other["_rerank"]

        if float(base.get("score") or 0.0) > 0.0 and base.get("_lex") is not None:
            base["_retrieval"] = "hybrid"  # Dense + lexical evidence present.

        return base
    
    
    def _add_query_hard_filters(self, must: List[Dict[str, Any]], hard_filters: Optional[Dict[str, Any]]) -> None:
        """
        Add only high-confidence parser filters to Qdrant.

        Safety rule:
        - ticket_number is exact and safe
        - mentioned_ips is exact and safe
        - company/server/software/GLiNER entities are NOT hard filters

        Important:
        Keep the Qdrant filter simple. Do not nest "should" inside "must",
        because that can produce 400 Bad Request depending on Qdrant version.
        """
        if not hard_filters:
            return

        ticket_numbers = hard_filters.get("ticket_number") or []
        if isinstance(ticket_numbers, str):
            ticket_numbers = [ticket_numbers]

        # Usually there is only one ticket number in the query.
        # Use the first one as exact payload filter.
        for tn in ticket_numbers:
            tn = str(tn).strip()
            if tn:
                must.append({"key": "ticket_number", "match": {"value": tn}})
                break

        ips = hard_filters.get("mentioned_ips") or []
        if isinstance(ips, str):
            ips = [ips]

        # If the query contains multiple IPs, requiring all of them is acceptable.
        # Usually there is only one IP.
        for ip in ips:
            ip = str(ip).strip()
            if ip:
                must.append({"key": "mentioned_ips", "match": {"value": ip}})

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        source_filter: Optional[str] = None,
        parent_filter: Optional[str] = None,
        scope: Optional[str] = None,
        for_chat: bool = False,
        return_metrics: bool = False,
        hard_filters: Optional[Dict[str, Any]] = None,
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
        """
        Main retrieval entrypoint.

        Supports:
          - dense vector retrieval from Qdrant
          - optional lexical BM25 retrieval
          - optional RRF fusion
          - optional CrossEncoder reranking
          - chat-specific trimming for latency control
        """
        chat_return_k = self.keep_top if for_chat else self.keep_top
        scope_key = (scope or self.default_scope or _DEFAULT_SCOPE).strip().lower()
        if scope_key not in _VALID_SCOPES:
            scope_key = self.default_scope

        collection = _COLLECTION
        self._ensure_collection()

        metrics: Dict[str, Any] = {
            "scope": scope_key,
            "collection": collection,
            "k_dense": 0,
            "k_prefilter": 0,
            "k_rerank": 0,
            "keep_top": self.keep_top,
            "prefilter_for_rerank": PREFILTER_FOR_RERANK,
            "rerank_batch_size": self.rerank_batch,
            "t_embed_ms": 0.0,
            "t_qdrant_ms": 0.0,
            "t_rerank_ms": 0.0,
            "k_lexical": 0,
            "k_dense_after_qdrant": 0,
            "k_after_fusion": 0,
            "hard_filters": hard_filters or {},
            "used_hard_filters": bool(hard_filters),
            "retried_without_hard_filters": False,
            "k_after_hard_filter": None,
        }  # Full-shaped metrics dict for every query, even when some phases are skipped.

        if not query or not query.strip():
            self.last_metrics = dict(metrics)  # Keep diagnostics consistent even for empty queries.
            return ([], metrics) if return_metrics else []

        eff_top_k = int(top_k if top_k is not None else self.top_k)  # Initial dense top-k before any rerank/trim.
        if self.reranker and for_chat:
            eff_top_k = max(eff_top_k, CHAT_K_DENSE)  # Ensure enough candidates for reranker.
        elif not self.reranker and for_chat:
            eff_top_k = min(eff_top_k, CHAT_DENSE_CAP)  # Bound dense work if chat path has no reranker.

        # ---- Dense embedding ----
        t0 = time.perf_counter()
        vec = self.embed_query(query)  # Dense query embedding (L2-normalized).
        t_embed = time.perf_counter()

        with_payload = {"include": list(_PAYLOAD_INCLUDE)} if _PAYLOAD_INCLUDE else True  # Restrict payload fields to reduce response size.
        body: Dict[str, Any] = {
            "vector": vec.tolist(),
            "limit": eff_top_k,
            "with_payload": with_payload,
            "with_vector": bool(self.reranker is not None and for_chat and USE_MMR),  # Only request stored vectors if MMR will actually use them.
            "score_threshold": float(min_score if min_score is not None else self.min_score),
            "params": {"hnsw_ef": HNSW_EF},
        }  # Qdrant /points/search body.

        flt: Dict[str, Any] = {}
        must = []

        _add_scope_filter(must, scope_key)

        if source_filter:
            must.append({"key": "source", "match": {"value": source_filter}})

        self._add_query_hard_filters(must, hard_filters)

        if must:
            flt["must"] = must

        if parent_filter:
            flt["should"] = [
                {"key": "parent_id", "match": {"value": parent_filter}},
                {"key": "page_id", "match": {"value": parent_filter}},
                {"key": "ticket_id", "match": {"value": parent_filter}},
            ]
            flt["min_should"] = 1  # OR across common parent/document identifier fields.

        if flt:
            body["filter"] = flt

        # ---- Qdrant dense search with retry ----
        url = f"{self.qdrant_url}/collections/{collection}/points/search"
        t_q0 = time.perf_counter()
        hits: List[Dict[str, Any]] = []
        attempt = 0

        while attempt <= max(0, QDRANT_RETRY):
            try:
                r = _QDRANT_SESSION.post(url, json=body, timeout=QDRANT_TIMEOUT)
                if r.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}")  # Retry only on server-side problems or transport issues.
                r.raise_for_status()
                hits = r.json().get("result", []) or []

                for h in hits:
                    h["_retrieval"] = "dense"
                    h["payload"] = h.get("payload") or {}
                    h["_dense"] = float(h.get("score") or 0.0)  # Preserve original Qdrant dense score before fusion/rerank changes it.
                break
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                attempt += 1
                if attempt > QDRANT_RETRY:
                    raise  # Let the API layer report retrieval failure after retries are exhausted.
        
        if hard_filters:
            metrics["k_after_hard_filter"] = len(hits)


        # ---- Over-filter protection ----
        # For exact ticket_number lookup, 1 hit is a valid success.
        # Retry without hard filters only when the filter returns zero hits.
        if hard_filters and len(hits) == 0 and body.get("filter"):
            self._log(
                f"hard-filter retry: got {len(hits)} hits with hard_filters={hard_filters}; retrying without hard filters"
            )

            retry_body = dict(body)
            retry_filter = dict(retry_body.get("filter") or {})

            # Remove only parser hard filters, keep source_filter / parent_filter if present.
            retry_must = []
            for condition in retry_filter.get("must", []):
                condition_str = json.dumps(condition, sort_keys=True)
                if "ticket_number" in condition_str or "mentioned_ips" in condition_str:
                    continue
                retry_must.append(condition)

            if retry_must:
                retry_filter["must"] = retry_must
            else:
                retry_filter.pop("must", None)

            if retry_filter:
                retry_body["filter"] = retry_filter
            else:
                retry_body.pop("filter", None)

            r = _QDRANT_SESSION.post(url, json=retry_body, timeout=QDRANT_TIMEOUT)
            r.raise_for_status()
            hits = r.json().get("result", []) or []

            for h in hits:
                h["_retrieval"] = "dense_retry_without_hard_filter"
                h["payload"] = h.get("payload") or {}
                h["_dense"] = float(h.get("score") or 0.0)

            metrics["retried_without_hard_filters"] = True
            metrics["k_after_hard_filter"] = 0
        
        t_qdrant = time.perf_counter()

        # ---- Optional lexical BM25 + RRF fusion ----
        dense_hits = hits
        lex_hits: List[Dict[str, Any]] = []

        if USE_LEXICAL and for_chat:
            try:
                metrics["k_dense_after_qdrant"] = len(dense_hits)

                lex_hits = self.lexical_search(
                    query,
                    min(CHAT_K_LEX, LEXICAL_TOP_K),
                    scope_key=scope_key,
                )
                metrics["k_lexical"] = len(lex_hits)

                dense_top = dense_hits[: min(len(dense_hits), CHAT_K_DENSE)]

                fused = rrf_fuse(
                    dense_top,
                    lex_hits,
                    k=CHAT_K_FUSED,
                    rrf_k=RRF_K,
                    w_dense=1.0,
                    w_lex=1.0,
                )

                hits = fused
                for h in hits:
                    if h.get("_rrf") is not None:
                        h["score"] = float(h["_rrf"])
                metrics["k_after_fusion"] = len(hits)            
            except Exception as e:
                self._log(f"lexical/RRF failed; continuing with dense only: {e}")
                hits = dense_hits  # Fail open: dense retrieval still works even if lexical path breaks.

        k_dense = len(hits)  # Current candidate count after dense retrieval (or after dense+lexical fusion if used).
        k_pref = 0  # How many passages are sent to the CrossEncoder.
        k_rerank = k_dense  # How many hits remain after reranking/trimming.
        t_rerank = 0.0

        # ---- Optional CrossEncoder rerank ----
        if self.reranker and hits and for_chat:
            pre_limit = min(len(hits), max(PREFILTER_FOR_RERANK, CHAT_K_RERANK))
            pre = hits[:pre_limit]
            k_pref = len(pre)

            if USE_MMR:
                vecs = [h.get("vector") for h in pre if h.get("vector") is not None]
                if len(vecs) == len(pre) and vecs:
                    try:
                        idxs = self.mmr_select(vec, vecs, k=min(len(pre), len(vecs)), lambda_=0.55)
                        pre = [pre[i] for i in idxs]
                        k_pref = len(pre)
                    except Exception as e:
                        self._log(f"mmr failed; continuing without mmr: {e}")

            pairs = []
            for h in pre:
                p = h.get("payload") or {}
                t = (p.get("text") or "")[:RERANKER_MAX_CHARS]
                pairs.append((query, t))

            t_r0 = time.perf_counter()
            try:
                with self._rerank_lock:
                    scores = self.reranker.predict(
                        pairs,
                        batch_size=self.rerank_batch,
                        show_progress_bar=False,
                    )
                scores = [float(x) for x in (scores.tolist() if hasattr(scores, "tolist") else scores)]

                for h, s in zip(pre, scores):
                    h["_rerank"] = float(s)

                pre.sort(key=lambda x: x.get("_rerank", 0.0), reverse=True)
                hits = pre[:chat_return_k]
            except Exception as e:
                self._log(f"reranker error; falling back to current order: {e}")
                hits = hits[:chat_return_k]
            finally:
                t_r1 = time.perf_counter()
                t_rerank = (t_r1 - t_r0) * 1000.0
                k_rerank = len(hits)
        else:
            k_rerank = len(hits)

        if for_chat:
            hits = hits[:chat_return_k]

        metrics.update({
            "k_dense": k_dense,
            "k_prefilter": k_pref,
            "k_rerank": k_rerank,
            "t_embed_ms": round((t_embed - t0) * 1000.0, 2),
            "t_qdrant_ms": round((t_qdrant - t_q0) * 1000.0, 2),
            "t_rerank_ms": round(t_rerank, 2),
        })  # Final per-query metrics exposed to diagnostics.

        self.last_metrics = dict(metrics)  # Preserve last query metrics for /diag/retriever.
        return (hits, metrics) if return_metrics else hits

    @staticmethod
    def mmr_select(v_query, vectors, k: int = 40, lambda_: float = 0.5):
        """
        Maximal Marginal Relevance (MMR) selection.

        Keeps a result set relevant to the query while reducing near-duplicate passages.
        Assumes vectors are already L2-normalized.
        """
        V = np.array(vectors, dtype="float32")  # shape: [n, d]
        selected: List[int] = []
        cand = list(range(len(V)))

        vq = np.asarray(v_query, dtype="float32").reshape(-1)
        qsim = V @ vq  # Query similarity for every candidate vector.

        while cand and len(selected) < min(k, len(V)):
            if not selected:
                i = int(max(cand, key=lambda j: qsim[j]))  # First pick = most relevant to the query.
            else:
                max_sim_to_sel = np.max(V[cand] @ V[selected].T, axis=1)  # Redundancy penalty against already selected items.
                scores = lambda_ * qsim[cand] - (1 - lambda_) * max_sim_to_sel
                i = cand[int(scores.argmax())]
            selected.append(i)
            cand.remove(i)

        return selected

    def citations(
        self,
        hits: List[Dict[str, Any]],
        max_sources: int = 10,
        dedupe: bool = True,
        by: Tuple[str, ...] = ("parent_id", "title"),
    ) -> List[Dict[str, Any]]:
        """
        Build small citation dicts for API/UI.

        Optionally deduplicates so one document appears only once.
        Handles both flat payloads and nested metadata/meta shapes.
        """
        out = []
        seen: set[tuple] = set()

        for h in hits[: max_sources or len(hits)]:
            p = h.get("payload") or {}
            meta_nested = (
                p.get("meta") if isinstance(p.get("meta"), dict)
                else p.get("metadata") if isinstance(p.get("metadata"), dict)
                else {}
            )  # Supports both payload.meta and payload.metadata.

            title = (
                p.get("title")
                or meta_nested.get("title")
                or meta_nested.get("page_title")
                or ""
            )
            source = (
                p.get("source")
                or meta_nested.get("source")
                or ""
            )
            parent_id = (
                p.get("parent_id")
                or meta_nested.get("parent_id")
                or p.get("page_id")
                or meta_nested.get("page_id")
                or ""
            )
            ticket_number = (
                p.get("ticket_number")
                or meta_nested.get("ticket_number")
                or ""
            )
            link = (
                p.get("link")
                or p.get("url")
                or meta_nested.get("link")
                or meta_nested.get("url")
                or ""
            )
            text = (
                p.get("text")
                or meta_nested.get("text")
                or ""
            )

            ident = ()
            if dedupe:
                ident_parts = []
                for field in by:
                    ident_parts.append(str((p.get(field) or meta_nested.get(field) or "")).strip().lower())
                ident = tuple(ident_parts)
                if ident in seen:
                    continue
                seen.add(ident)
            else:
                ident = (id(h),)

            out.append({
                "score": round(float(h.get("score", 0.0)), 3),
                "_lex": h.get("_lex"),
                "_rerank": h.get("_rerank"),
                "_retrieval": h.get("_retrieval"),
                "title": title,
                "source": source,
                "parent_id": parent_id,
                "ticket_number": ticket_number,
                "link": link,
                "snippet": text[:1200],
            })

        return out

    def fetch_company_title_chunks(
        self,
        query: str,
        company_name: str,
        *,
        scope: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """
        Run a dense search restricted to MediaWiki titles containing the company.

        This recovers company-specific pages when global semantic retrieval is
        dominated by similarly structured pages belonging to other companies.

        The returned scores are real Qdrant cosine-similarity scores, so existing
        confidence gating remains meaningful.
        """
        query = re.sub(r"\s+", " ", str(query or "")).strip()
        company_name = re.sub(
            r"\s+",
            " ",
            str(company_name or ""),
        ).strip(" \t\r\n-:;,.?")

        if not query or not company_name:
            return []

        scope_key = (
            scope
            or self.default_scope
            or _DEFAULT_SCOPE
        ).strip().lower()

        if scope_key not in _VALID_SCOPES:
            scope_key = self.default_scope

        if scope_key == "znuny":
            return []

        collection = _COLLECTION
        self._ensure_collection()

        vector = self.embed_query(query)

        must: List[Dict[str, Any]] = [
            {
                "key": "title",
                "match": {
                    "text": company_name,
                },
            }
        ]

        # This branch is specifically for MediaWiki company pages.
        _add_scope_filter(must, "wiki")

        body: Dict[str, Any] = {
            "vector": vector.tolist(),
            "limit": min(max(int(limit), 1), 100),
            "with_payload": {
                "include": list(_PAYLOAD_INCLUDE),
            } if _PAYLOAD_INCLUDE else True,
            "with_vector": False,

            # Do not apply the global minimum here. The company filter already
            # provides a strong deterministic restriction. The normal downstream
            # confidence gate will still decide whether the result is sufficient.
            "score_threshold": 0.0,
            "params": {
                "hnsw_ef": HNSW_EF,
            },
            "filter": {
                "must": must,
            },
        }

        url = (
            f"{self.qdrant_url}/collections/"
            f"{collection}/points/search"
        )

        try:
            response = _QDRANT_SESSION.post(
                url,
                json=body,
                timeout=QDRANT_TIMEOUT,
            )
            response.raise_for_status()
        except Exception as exc:
            self._log(
                "company-title dense search failed "
                f"company={company_name!r}: {exc}"
            )
            return []

        points = response.json().get("result", []) or []

        hits: List[Dict[str, Any]] = []
        seen_ids = set()

        for point in points:
            payload = point.get("payload") or {}
            point_id = point.get("id")

            chunk_id = str(
                payload.get("id")
                or point_id
                or ""
            ).strip()

            if chunk_id:
                dedupe_key = ("id", chunk_id)
            else:
                dedupe_key = (
                    "fallback",
                    str(payload.get("source") or ""),
                    str(payload.get("page_id") or ""),
                    str(payload.get("title") or ""),
                    str(payload.get("text") or "")[:300],
                )

            if dedupe_key in seen_ids:
                continue

            seen_ids.add(dedupe_key)

            dense_score = float(point.get("score") or 0.0)

            hits.append({
                "id": point_id,
                "score": dense_score,
                "payload": payload,
                "_dense": dense_score,
                "_retrieval": "company_title_dense",
            })

        self._log(
            "company-title dense search "
            f"company={company_name!r} "
            f"points={len(points)} "
            f"returned={len(hits)} "
            f"scope={scope_key}"
        )

        return hits
    
    
    def fetch_sibling_chunks(
        self,
        parent_scores: Dict[str, float],
        *,
        scope: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """
        Fetch sibling chunks from Qdrant by parent_id.

        This is used when vector retrieval finds one chunk from a MediaWiki page,
        but the answer may exist in another chunk from the same page, such as a
        grid_table following an introductory prose chunk.

        parent_scores maps:
            parent_id -> dense score of the originally retrieved chunk

        Returned items use the same raw shape as search():
            {
                "id": ...,
                "score": ...,
                "payload": {...},
                "_dense": ...,
                "_retrieval": "sibling",
            }
        """
        if not parent_scores:
            return []

        scope_key = (scope or self.default_scope or _DEFAULT_SCOPE).strip().lower()
        if scope_key not in _VALID_SCOPES:
            scope_key = self.default_scope

        parent_ids = [
            str(parent_id).strip()
            for parent_id in parent_scores
            if str(parent_id).strip()
        ]

        if not parent_ids:
            return []

        collection = _COLLECTION
        self._ensure_collection()

        must: List[Dict[str, Any]] = [
            {
                "key": "parent_id",
                "match": {
                    "any": parent_ids,
                },
            }
        ]

        _add_scope_filter(must, scope_key)

        body: Dict[str, Any] = {
            "filter": {
                "must": must,
            },
            "limit": min(max(int(limit), 1), 200),
            "with_payload": True,
            "with_vector": False,
        }

        url = f"{self.qdrant_url}/collections/{collection}/points/scroll"

        try:
            response = _QDRANT_SESSION.post(
                url,
                json=body,
                timeout=QDRANT_TIMEOUT,
            )
            response.raise_for_status()
        except Exception as exc:
            self._log(f"sibling scroll failed: {exc}")
            return []

        points = response.json().get("result", {}).get("points", []) or []
        siblings: List[Dict[str, Any]] = []

        for point in points:
            payload = point.get("payload") or {}
            parent_id = str(payload.get("parent_id") or "").strip()

            if not parent_id:
                continue

            inherited_score = float(parent_scores.get(parent_id, 0.0))

            # Slight penalty keeps the originally retrieved chunk ahead when both
            # chunks are equally useful, while still allowing rich table siblings
            # to be selected later.
            sibling_score = max(0.0, inherited_score - 0.01)

            siblings.append({
                "id": point.get("id"),
                "score": sibling_score,
                "payload": payload,
                "_dense": sibling_score,
                "_retrieval": "sibling",
            })

        self._log(
            f"sibling scroll parents={len(parent_ids)} "
            f"points={len(points)} returned={len(siblings)} scope={scope_key}"
        )

        return siblings

    def fetch_tickets_by_time(
        self,
        *,
        days: Optional[int] = None,
        most_recent_only: bool = False,
        max_points: int = 5000,
    ) -> List[Dict[str, Any]]:
        """
        Structured (non-semantic) retrieval for time-sensitive Znuny queries.

        No embedding, no dense scoring — pure Qdrant filter + sort by
        created_date. Paginates through Qdrant's scroll cursor until the
        full date range is exhausted (bounded by max_points as a safety
        ceiling), rather than a single capped call. This matters because
        company filtering happens AFTER this fetch, in Python (in
        retrieval_flow_service.py) — if this fetch were capped too early,
        a specific company's tickets could silently fall outside the
        returned window with no indication of truncation.

        Returns raw chunk-level points (NOT deduplicated to unique tickets —
        one ticket can span many chunks; dedup happens in the caller).
        """
        must: List[Dict[str, Any]] = [
            {"key": "source", "match": {"value": "znuny"}},
        ]

        if days is not None:
            cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
            must.append({
                "key": "created_date",
                "range": {"gte": cutoff},
            })

        collection = _COLLECTION
        self._ensure_collection()

        url = f"{self.qdrant_url}/collections/{collection}/points/scroll"
        all_points: List[Dict[str, Any]] = []
        offset = None
        page_size = 250

        while True:
            body: Dict[str, Any] = {
                "filter": {"must": must},
                "limit": page_size,
                "with_payload": True,
                "with_vector": False,
                "order_by": {"key": "created_date", "direction": "desc"},
            }
            if offset is not None:
                body["offset"] = offset

            try:
                response = _QDRANT_SESSION.post(url, json=body, timeout=QDRANT_TIMEOUT)
                response.raise_for_status()
            except Exception as exc:
                self._log(f"temporal fetch page failed days={days}: {exc}")
                break

            result = response.json().get("result", {}) or {}
            points = result.get("points", []) or []
            all_points.extend(points)

            offset = result.get("next_page_offset")

            truncated = len(all_points) >= max_points
            if not points or offset is None or truncated:
                if truncated:
                    self._log(
                        f"temporal fetch hit safety cap max_points={max_points} "
                        f"days={days} — results may be incomplete"
                    )
                break

            if most_recent_only:
                break

        hits: List[Dict[str, Any]] = [
            {
                "id": p.get("id"),
                "payload": p.get("payload") or {},
                "_retrieval": "temporal_structured",
            }
            for p in all_points[:max_points]
        ]

        self._log(
            f"temporal fetch days={days} most_recent_only={most_recent_only} "
            f"returned={len(hits)}"
        )

        return hits

    def _ensure_collection(self, scope_key: Optional[str] = None):
        """
        Validate one Qdrant collection for existence and vector dimension compatibility.

        Checks are cached so we do not hit Qdrant on every query.
        """
        col = _COLLECTION
        if col in self._checked_collections:
            return

        r = _QDRANT_SESSION.get(f"{self.qdrant_url}/collections/{col}", timeout=10)
        if r.status_code != 200:
            raise RuntimeError(f"Qdrant collection '{col}' not found ({r.status_code}).")

        cfg = r.json().get("result", {}).get("config", {})
        vectors = (cfg.get("params") or {}).get("vectors", {})

        # Handles both single-vector collections and named-vector collections.
        if isinstance(vectors, dict) and "size" in vectors:
            have_size = int(vectors.get("size") or 0)
        else:
            first = next(iter(vectors.values()), {}) if isinstance(vectors, dict) else {}
            have_size = int((first or {}).get("size") or 0)

        if have_size and have_size != self.dim:
            raise RuntimeError(f"Vector dim mismatch in '{col}': Qdrant={have_size}, embedder={self.dim}")

        self._checked_collections.add(col)
        self._log(f"collection ok: {col} (size={have_size or self.dim}, distance=Cosine)")

    def _log(self, msg: str):
        print(f"[retriever] {msg}", flush=True)  # Lightweight stdout logging for Docker/Uvicorn logs.


_retriever_singleton: Optional[Retriever] = None  # Process-wide singleton retriever instance.

def get_retriever() -> Retriever:
    """
    Return a single process-wide Retriever instance.

    Safe to call from request handlers.
    """
    global _retriever_singleton
    if _retriever_singleton is None:
        _retriever_singleton = Retriever()
    return _retriever_singleton