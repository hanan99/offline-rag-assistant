from sentence_transformers import SentenceTransformer
# Caches
_model = None          # holds the loaded model
_model_name = None     # tracks which model is currently loaded

def get_model(name:str):
    """
    Load (or reuse) a SentenceTransformer embedding model.
    - If no model is loaded, or the requested name differs,
      load a new one and cache it.
    - Otherwise, return the cached model.
    """
    global _model, _model_name
    if _model is None or _model_name != name:
        _model = SentenceTransformer(name)
        _model_name = name
    return _model
def embed_texts(texts, name):
    """
    Encode a list of texts into embedding vectors. Returns a Numpy array of shape (len(texts), dim).
    """
    return get_model(name).encode(
        texts, 
        normalize_embeddings=True,      # Ensure vectors are unit-normalized
        convert_to_numpy=True)          # easier to send to Qdrant


def embed_query(q, name):
    """
    Encode a single query into an embedding vector.
    Returns a 1D NumPy array of shape (dim,).
    """
    return embed_texts([q], name)[0]
