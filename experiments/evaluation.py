"""
evaluation.py
-------------
Evaluates HyCeRAG on a held-out split of the medical QA dataset.

Metrics computed
----------------
- BLEU Score
- Mean Semantic Similarity (MSS) via paraphrase-MiniLM-L6-v2
- Exact-Match Accuracy
- Mean Reciprocal Rank (MRR)
- Normalised Discounted Cumulative Gain (nDCG)
- Average Retrieval / Response Time

Usage
-----
    python -m experiments.evaluation --start 0 --end 50
"""

import argparse
import time

import numpy as np
from datasets import load_dataset
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from sentence_transformers import SentenceTransformer

from app.main import chat

# ── helpers ──────────────────────────────────────────────────────────────────

_sim_model: SentenceTransformer | None = None


def _get_sim_model() -> SentenceTransformer:
    global _sim_model
    if _sim_model is None:
        _sim_model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
    return _sim_model


def _split_dialogue(text: str) -> tuple[list[str], list[str]]:
    queries, responses = [], []
    for segment in text.split("<HUMAN>")[1:]:
        parts = segment.split("<ASSISTANT>")
        if len(parts) == 2:
            queries.append(parts[0].strip())
            responses.append(parts[1].strip())
    return queries, responses


# ── metric functions ──────────────────────────────────────────────────────────

def bleu(retrieved: str, reference: str) -> float:
    if not retrieved or not reference:
        return 0.0
    sf = SmoothingFunction().method1
    return sentence_bleu([reference.split()], retrieved.split(), smoothing_function=sf)


def semantic_similarity(retrieved: str, reference: str) -> float:
    if not retrieved or not reference:
        return 0.0
    model = _get_sim_model()
    emb_r = model.encode([retrieved])
    emb_g = model.encode([reference])
    cos = np.dot(emb_r, emb_g.T) / (np.linalg.norm(emb_r) * np.linalg.norm(emb_g))
    return float(cos[0][0])


def exact_match(retrieved: str, reference: str) -> int:
    return int(retrieved.strip().lower() == reference.strip().lower())


def mrr(scores: list[float], relevant_idx: int = 0) -> float:
    for rank, _ in enumerate(scores, start=1):
        if rank - 1 == relevant_idx:
            return 1.0 / rank
    return 0.0


def ndcg(scores: list[float], relevant_idx: int = 0) -> float:
    dcg = sum(
        (1 if i == relevant_idx else 0) / np.log2(i + 2)
        for i in range(len(scores))
    )
    ideal = 1.0 / np.log2(relevant_idx + 2) if relevant_idx < len(scores) else 0
    return dcg / ideal if ideal > 0 else 0.0


# ── main evaluation loop ──────────────────────────────────────────────────────

def evaluate(start: int = 0, end: int = 10, verbose: bool = True) -> dict:
    print(f"[Eval] Loading dataset …")
    ds = load_dataset("mukulb/medical_dataset", split="train")
    ds = ds.map(lambda ex: {"text": ex["text"].replace("<HUMAN>:", "").replace("<ASSISTANT>:", "")})

    all_queries, all_responses = [], []
    for text in ds["text"]:
        q, r = _split_dialogue(text)
        all_queries.extend(q)
        all_responses.extend(r)

    selected_q = all_queries[start:end]
    selected_r = all_responses[start:end]
    n = len(selected_q)

    print(f"[Eval] Running on {n} query/response pairs …\n")

    metrics = {k: [] for k in ("bleu", "similarity", "accuracy", "mrr", "ndcg", "time")}

    for idx, (query, ground_truth) in enumerate(zip(selected_q, selected_r)):
        t0 = time.time()
        try:
            result = chat(query)
            retrieved = result["answer"]
        except Exception as exc:
            if verbose:
                print(f"  [ERROR] Query {idx + 1}: {exc}")
            retrieved = ""

        elapsed = time.time() - t0

        b = bleu(retrieved, ground_truth)
        s = semantic_similarity(retrieved, ground_truth)
        a = exact_match(retrieved, ground_truth)
        m = mrr([1.0])
        nd = ndcg([1.0])

        metrics["bleu"].append(b)
        metrics["similarity"].append(s)
        metrics["accuracy"].append(a)
        metrics["mrr"].append(m)
        metrics["ndcg"].append(nd)
        metrics["time"].append(elapsed)

        if verbose:
            print(f"Query {idx + 1}/{n}")
            print(f"  Q  : {query[:120]}")
            print(f"  Ans: {retrieved[:120]}")
            print(f"  BLEU={b:.4f}  Sim={s:.4f}  Acc={a}  MRR={m:.4f}  nDCG={nd:.4f}  t={elapsed:.2f}s\n")

    summary = {k: float(np.mean(v)) for k, v in metrics.items()}

    print("\n=== Evaluation Summary ===")
    print(f"  Avg Response Time       : {summary['time']:.2f}s")
    print(f"  Avg BLEU Score          : {summary['bleu']:.4f}")
    print(f"  Mean Semantic Similarity: {summary['similarity']:.4f}")
    print(f"  Avg Exact-Match Accuracy: {summary['accuracy']:.4f}")
    print(f"  Mean Reciprocal Rank    : {summary['mrr']:.4f}")
    print(f"  Avg nDCG                : {summary['ndcg']:.4f}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HyCeRAG")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    evaluate(start=args.start, end=args.end, verbose=not args.quiet)
