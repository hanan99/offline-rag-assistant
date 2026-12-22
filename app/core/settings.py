# app/core/settings.py
# ✅
from __future__ import annotations
import os, json


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}

REDACT_UI_SNIPPETS = _env_bool("REDACT_UI_SNIPPETS", default=False)
# ---------------- Logging (optional; you can keep logging config in api/server/main) ----------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# ---------- Config ------------------------------------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
# LLM_MODEL = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "llama3.2:latest"))
# LLM_MODEL = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "llama3.2:3b"))
LLM_MODEL = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "llama3.1:8b"))

QUERY_PLANNER_ENABLED = (
    os.getenv("QUERY_PLANNER_ENABLED", "false").strip().lower()
    in {"1", "true", "yes", "on"}
)

QUERY_PLANNER_URL = os.getenv(
    "QUERY_PLANNER_URL",
    OLLAMA_URL,
)

QUERY_PLANNER_MODEL = os.getenv(
    "QUERY_PLANNER_MODEL",
    LLM_MODEL,
)

QUERY_PLANNER_TIMEOUT = int(
    os.getenv("QUERY_PLANNER_TIMEOUT", "180")
)

OLLAMA_TIMEOUT_GENERATE = int(os.getenv("OLLAMA_TIMEOUT_GENERATE", "180"))
OLLAMA_TIMEOUT_CHAT = int(os.getenv("OLLAMA_TIMEOUT_CHAT", "300"))

# --- System prompt file (strict) ---
SYSTEM_PROMPT_FILE = os.getenv("SYSTEM_PROMPT_FILE", "/data/prompts/system_strict.txt")

DEFAULT_SYSTEM_PROMPT = os.getenv(
    "DEFAULT_SYSTEM_PROMPT",
    "You are an INTERNAL company assistant for the company.\n"
    "Use ONLY the provided retrieval context.\n"
    "If the answer is not explicitly supported, say: I don’t know based on the indexed documents.\n"
)


# Generation knobs (deterministic)
GEN_TEMPERATURE      = float(os.getenv("GEN_TEMPERATURE", "0.0"))           # Removes randomness
GEN_TOP_P            = float(os.getenv("GEN_TOP_P", "0.9"))                 
GEN_SEED             = int(os.getenv("GEN_SEED", "42"))                     # Makes sampling reproducible
GEN_REPEAT_PENALTY   = float(os.getenv("GEN_REPEAT_PENALTY", "1.0"))        # When = 1 neutral (no penalty).
GEN_NUM_CTX          = int(os.getenv("GEN_NUM_CTX", "8192"))                # Model context window we request from Ollama.
MAX_TOKENS_OUT       = int(os.getenv("MAX_TOKENS_OUT", "768"))             # Output token cap

OWN_COMPANY_NAME = "Example Company"
# Temporal/aggregation query support
TEMPORAL_INTENT_ENABLED = os.getenv("TEMPORAL_INTENT_ENABLED", "true").lower() == "true"
TEMPORAL_INTENT_LLM_MODEL = os.getenv("TEMPORAL_INTENT_LLM_MODEL", "llama3.1:8b")
TEMPORAL_INTENT_TIMEOUT = float(os.getenv("TEMPORAL_INTENT_TIMEOUT", "8.0"))
TEMPORAL_MAX_RESULTS = int(os.getenv("TEMPORAL_MAX_RESULTS", "5000"))

# optional: stop sequences
STOP_SEQS_JSON  = os.getenv("STOP_SEQS", "")            # If env var STOP_SEQS contains JSON, it parses it into a list.
try:
    STOP_SEQS = json.loads(STOP_SEQS_JSON) if STOP_SEQS_JSON else None
except Exception:
    STOP_SEQS = None

OLLAMA_OPTIONS = {
    "temperature": GEN_TEMPERATURE,
    "top_p": GEN_TOP_P,
    "seed": GEN_SEED,
    "repeat_penalty": GEN_REPEAT_PENALTY,
    "num_ctx": GEN_NUM_CTX,
    "num_predict": MAX_TOKENS_OUT,
    "stop": ["\n\nSources:", "\n\nSOURCES:", "\n\n---", "\n\nContext:"]
}
if STOP_SEQS:
    OLLAMA_OPTIONS["stop"] = STOP_SEQS

# ---------------- Retrieval knobs ----------------
RETRIEVAL_DISABLED = os.getenv("RETRIEVAL_DISABLED", "false").lower() in ("1","true","yes")
TOP_K   = int(os.getenv("RETRIEVE_TOP_K", "60"))        # How many results to request from retriever/Qdrant by default.
MIN_S   = float(os.getenv("MIN_SCORE", "0.20"))         # Minimum similarity score threshold (cosine score typically) uses to filter results.

CHAT_K_DENSE   = int(os.getenv("CHAT_K_DENSE", "30"))
CHAT_K_LEX     = int(os.getenv("CHAT_K_LEX", "16"))
CHAT_K_FUSED   = int(os.getenv("CHAT_K_FUSED", "25"))
CHAT_K_RERANK  = int(os.getenv("CHAT_K_RERANK", "14"))
RRF_K          = int(os.getenv("RRF_K", "60"))

DEFAULT_SCOPE = os.getenv("DEFAULT_SCOPE", "mixed")

# ------------------- URLs (link building) ----------------
ZNUNY_TICKET_URL   = os.getenv("ZNUNY_TICKET_URL", "").rstrip("/")      # Base URL used to build ticket links for Znuny/OTRS.
MEDIAWIKI_VIEW_URL = os.getenv("MEDIAWIKI_VIEW_URL", "").rstrip("/")    # optional generic
MEDIAWIKI39_VIEW_URL = os.getenv("MEDIAWIKI39_VIEW_URL", "").rstrip("/")
MEDIAWIKI2_VIEW_URL  = os.getenv("MEDIAWIKI2_VIEW_URL", "").rstrip("/")

# ------------- Memory knobs
MEMORY_MAX_TURNS = int(os.getenv("MEMORY_MAX_TURNS", "12"))                     # How many turns of chat to keep for context.
MEMORY_MAX_MESSAGES = max(2, MEMORY_MAX_TURNS * 2)                              # Ensures at least 2 messages even if someone sets turns too low.
MEMORY_MODE = os.getenv("MEMORY_MODE", "turns").lower()                         # "turns -> keep last N messages or "tokens" -> as many messages as token budget.
MEMORY_MAX_HISTORY_TOKENS = int(os.getenv("MEMORY_MAX_HISTORY_TOKENS", "900"))  # only history, not context/snippets

# DB history window for /chat
MEMORY_DB_LIMIT = int(os.getenv("MEMORY_DB_LIMIT", "80"))


# In-memory conversation cap for /chat/continue
MAX_TURNS = int(os.getenv("MAX_TURNS", "12"))
SESSIONS_PATH = os.getenv("SESSIONS_PATH", "/data/sessions.jsonl")

# ---------- Query rewrite (follow-ups -> standalone for retrieval) 
# These knobs control a feature where you take a short follow-up question and rewrite it into a standalone query before retrieval.
QUERY_REWRITE_ENABLE = os.getenv("QUERY_REWRITE_ENABLE", "true").lower() in ("1","true","yes")
QUERY_REWRITE_MAX_TURNS = int(os.getenv("QUERY_REWRITE_MAX_TURNS", "6"))                            # How many recent chat messages you feed into the rewriter prompt
QUERY_REWRITE_NUM_PREDICT = int(os.getenv("QUERY_REWRITE_NUM_PREDICT", "96"))                       # How long the rewrite output is allowed to be

# ---------- Query normalization toggles ----------
QUERY_LOWERCASE = os.getenv("QUERY_LOWERCASE", "false").lower() in ("1","true","yes")           # If true, your _normalize_query() lowercases the user query.
QUERY_STRIP_PUNCT = os.getenv("QUERY_STRIP_PUNCT", "false").lower() in ("1","true","yes")       # If true, _normalize_query() removes most punctuation but preserves characters useful for URLs/emails/paths.


# ---------------- Strict abstention gate ----------------
# Abstention gate thresholds. If retrieval is weak, respond with dont_know.
STRICT_MIN_TOP_SCORE = float(os.getenv("STRICT_MIN_TOP_SCORE", "0.10"))
STRICT_MIN_AVG_TOPK  = float(os.getenv("STRICT_MIN_AVG_TOPK", "0.05"))
STRICT_AVG_K         = int(os.getenv("STRICT_AVG_K", "3"))

QDRANT_URL = (os.getenv("QDRANT_URL", "http://qdrant:6333") or "").strip().rstrip("/")                        # Where Qdrant is reachable (inside Docker network by default)
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "gb10_e5-large")
EMBED_MODEL_PATH  = os.getenv("EMBED_MODEL", "/models/hf/intfloat__multilingual-e5-large")             # Local path or HF name for the SentenceTransformer model (bge-m3 -> 1024-d)                                   # Vector-score cutoff in Qdrant (cosine similarity in [0,1]); lower shows more items
                                     # Max items Qdrant returns before optional rerank/trim

# Reranker knobs
USE_RERANKER = os.getenv("USE_RERANKER", "true").strip().lower() in ("1", "true", "yes", "y", "on")   # Converts the env var to a boolean.
RERANKER_MODEL = (os.getenv("RERANKER_MODEL", "/models/bge-reranker-v2-m3") or "").strip().strip('"').strip("'")
RERANKER_KEEP_TOP = int(os.getenv("RERANKER_KEEP_TOP", "8"))                                          # After reranking, keep only the top N for chat.

# Light prefilter & batching to cut CPU time while keeping precision
PREFILTER_FOR_RERANK = int(os.getenv("PREFILTER_FOR_RERANK", "20"))        # Even if Qdrant returns 30–60 results, you only send the top 32 to the reranker.
RERANKER_BATCH_SIZE  = int(os.getenv("RERANKER_BATCH_SIZE", "32"))         # How many pairs are scored per batch in CrossEncoder. (biggger batches -> Faster -> More RAM)
RERANKER_MAX_CHARS   = int(os.getenv("RERANKER_MAX_CHARS", "800"))        # Truncate each candidate chunk text to 800 characters before reranking.(Reduce CPU time)

# Optional MMR diversification (needs vectors) -> to reduce near-duplicate hits before reranking.
USE_MMR = os.getenv("USE_MMR", "false").strip().lower() in ("1","true","yes","y","on")


# Qdrant search tuning
HNSW_EF           = int(os.getenv("QDRANT_HNSW_EF", "1024"))    # ef controls recall/latency tradeoff at query time for HNSW (Higher ef -> Better recall but slower)
QDRANT_TIMEOUT    = float(os.getenv("QDRANT_TIMEOUT", "20"))   # seconds
QDRANT_RETRY      = int(os.getenv("QDRANT_RETRY", "1"))        #  retries on timeout/5xx

# For BM25 hybrid retrieval
USE_LEXICAL     = os.getenv("USE_LEXICAL", "false").lower() in ("1","true","yes")      # Enables SQLite FTS5 BM25 search in addition to dense retrieval.
LEXICAL_DB_PATH = os.getenv("LEXICAL_DB_PATH", "/app/data/export/lexical.sqlite")      # Path to SQLite database containig the FTS index
LEXICAL_TOP_K   = int(os.getenv("LEXICAL_TOP_K", "60"))                                # How many BM25 hits to fetch before merging/deduping

CHAT_DENSE_CAP = int(os.getenv("CHAT_DENSE_CAP", "20"))


# core/settings.py
CONTENT_RICHNESS_MIN_CHARS = int(os.getenv("CONTENT_RICHNESS_MIN_CHARS", "80"))
ENABLE_JUNK_CHUNK_DEMOTION = os.getenv("ENABLE_JUNK_CHUNK_DEMOTION", "true").lower() == "true"
MAX_CHUNKS_PER_DOC_IN_CONTEXT = int(os.getenv("MAX_CHUNKS_PER_DOC_IN_CONTEXT", "1"))