"""
dense_retriever.py
------------------
Retrieves top-k documents using a dense bi-encoder (SentenceTransformer)
against a Qdrant vector store.
"""

import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "aleynahukmet/bge-medical-small-en-v1.5"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "mAsha_rag_crossencoder_1"

# Lazy singletons — loaded once on first call
_model: SentenceTransformer | None = None
_client: QdrantClient | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[DenseRetriever] Loading model '{MODEL_NAME}' on {DEVICE} …")
        _model = SentenceTransformer(MODEL_NAME).to(DEVICE)
    return _model


def _get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)
    return _client


def dense_search(query: str, limit: int = 5) -> tuple[list[str], list[str], list[float]]:
    """
    Returns
    -------
    documents : list[str]
    groups    : list[str]   (group_name metadata field)
    scores    : list[float] (cosine similarity, higher = more relevant)
    """
    model = _get_model()
    client = _get_client()

    query_vector = model.encode(query)
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=limit,
    )

    documents = [r.payload["text"] for r in results]
    groups = [r.payload.get("group_name", "Unknown") for r in results]
    scores = [r.score for r in results]

    print(f"[DenseRetriever] {len(documents)} documents retrieved.")
    return documents, groups, scores


def encode_texts(texts: list[str], batch_size: int = 64, show_progress: bool = True):
    """Encode a list of texts to dense vectors (used during indexing)."""
    return _get_model().encode(texts, batch_size=batch_size, show_progress_bar=show_progress)
