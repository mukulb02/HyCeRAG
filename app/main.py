import time
import numpy as np
import torch

from retrieval.hybrid_retriever import hybrid_search_with_reranking
from generation.bart_generator import generate_answer

np.random.seed(42)
torch.manual_seed(42)

SIMILARITY_THRESHOLD = 0.6


def truncate_context(context: str, max_words: int = 500) -> str:
    words = context.split()
    return " ".join(words[:max_words]) if len(words) > max_words else context


def chat(query: str) -> dict:
    start_time = time.time()

    documents, groups, scores = hybrid_search_with_reranking(query, limit=5)

    if not documents:
        return {
            "answer": "No relevant documents found for the given query.",
            "processing_time": f"{time.time() - start_time:.2f} seconds",
            "metadata": {"retrieved_groups": []},
        }

    for i, (doc, group) in enumerate(zip(documents, groups), start=1):
        print(f"\nDocument {i}:")
        print(f"  Group : {group}")
        print(f"  Content (first 500 chars):\n  {doc[:500]}")
        print("-" * 80)

    context = " ".join(documents[:3])
    truncated_context = truncate_context(context, max_words=300)

    if scores and max(scores) > SIMILARITY_THRESHOLD:
        prompt = f"Context: {truncated_context}\n\nQuestion: {query}\nAnswer:"
        answer = generate_answer(prompt)
    else:
        answer = "Unable to find an answer in the provided documents."

    return {
        "answer": answer,
        "processing_time": f"{time.time() - start_time:.2f} seconds",
        "metadata": {"retrieved_groups": groups},
    }
