import os
from typing import Optional, List, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# === Configuration (with safer defaults) ===
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")  # default matches docker-compose network
COLL=os.getenv("QDRANT_COLLECTION","company_docs")

# Single global client (lazy: create immediately is fine for short scripts;
# for long-lived apps, consider creating on first use with a factory)
_client=QdrantClient(url=QDRANT_URL)

def ensure_collection(dim:int):
    """
    Create the collection if it doesn't exist.
    Uses COSINE distance to match normalized embeddings (SentenceTransformers normalize=True).
    """
    names=[c.name for c in _client.get_collections().collections]
    if COLL not in names:
        _client.create_collection(collection_name=COLL, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))


def upsert(points):
    """
    Upsert a batch of points (id, vector, payload).
    Accepts either PointStruct objects or dicts with the same shape.
    Returns Qdrant's upsert result (useful for logging).
    """
    _client.upsert(collection_name=COLL, points=points)

def search(
    vec: list[float] | Any,
    limit: int = 10,
    qfilter: Optional[Any] = None,
):
    """
    Nearest-neighbor search with optional metadata filter.
    Defaults: return payloads (for downstream formatting), but not raw vectors.
    """
    return _client.search(
        collection_name=COLL,
        query_vector=vec,
        limit=limit,
        query_filter=qfilter,
    )
