"""
sparse_retriever.py
-------------------
Retrieves top-k documents using TF-IDF (BM25-style sparse retrieval).
The vectorizer is fitted once on the full corpus and reused thereafter.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_vectorizer: TfidfVectorizer | None = None
_tfidf_matrix = None
_corpus: list[str] = []


def fit(corpus: list[str]) -> None:
    """Fit the TF-IDF vectorizer on *corpus* (call once at startup)."""
    global _vectorizer, _tfidf_matrix, _corpus
    _corpus = corpus
    _vectorizer = TfidfVectorizer()
    _tfidf_matrix = _vectorizer.fit_transform(corpus)
    print(f"[SparseRetriever] Fitted on {len(corpus)} documents.")


def sparse_search(query: str, limit: int = 3) -> tuple[list[str], list[float]]:
    """
    Returns
    -------
    documents : list[str]
    scores    : list[float]
    """
    if _vectorizer is None or _tfidf_matrix is None:
        raise RuntimeError("SparseRetriever not fitted. Call `fit(corpus)` first.")

    query_vec = _vectorizer.transform([query])
    scores = _tfidf_matrix.dot(query_vec.T).toarray().flatten()
    top_indices = np.argsort(scores)[::-1][:limit]

    documents = [_corpus[i] for i in top_indices]
    top_scores = [float(scores[i]) for i in top_indices]

    print(f"[SparseRetriever] {len(documents)} documents retrieved.")
    return documents, top_scores
