"""
hybrid_retriever.py
-------------------
Combines dense (bi-encoder) and sparse (TF-IDF) retrieval, then re-ranks
the merged candidate set with a Cross-Encoder.
"""

import numpy as np

from retrieval.dense_retriever import dense_search
from retrieval.sparse_retriever import sparse_search
from retrieval.reranker import rerank

# Interpolation weights: dense contributes more by default
W_DENSE = 0.8
W_SPARSE = 0.2


def hybrid_search_with_reranking(
    query: str,
    limit: int = 5,
) -> tuple[list[str], list[str], list[float]]:
    """
    Parameters
    ----------
    query : str
    limit : int   Number of final documents to return.

    Returns
    -------
    top_documents : list[str]
    top_groups    : list[str]
    top_scores    : list[float]
    """
    # --- Dense retrieval ---
    dense_docs, dense_groups, dense_scores = dense_search(query, limit=limit)

    # --- Sparse retrieval ---
    sparse_docs, sparse_scores = sparse_search(query, limit=3)

    # --- Merge ---
    combined_docs = dense_docs + sparse_docs
    combined_scores = (
        [W_DENSE * s for s in dense_scores] + [W_SPARSE * s for s in sparse_scores]
    )

    if not combined_docs:
        print("[HybridRetriever] No documents from either retriever.")
        return [], [], []

    print(f"[HybridRetriever] {len(combined_docs)} combined candidates before reranking.")

    # --- Rerank ---
    rerank_scores = rerank(query, combined_docs)

    # Merge retrieval + rerank scores
    final_scores = [r + c for r, c in zip(rerank_scores, combined_scores)]
    ranked_idx = np.argsort(final_scores)[::-1]

    top_documents = [combined_docs[i] for i in ranked_idx[:limit]]

    # group_name only exists for dense results
    top_groups = []
    for i in ranked_idx[:limit]:
        top_groups.append(dense_groups[i] if i < len(dense_groups) else "Unknown")

    top_scores = [final_scores[i] for i in ranked_idx[:limit]]

    print(f"[HybridRetriever] Returning top {len(top_documents)} documents.")
    return top_documents, top_groups, top_scores
