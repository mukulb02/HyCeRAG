"""
reranker.py
-----------
Cross-Encoder reranker using ms-marco-MiniLM-L-6-v2.
Scores each (query, document) pair and returns raw logits.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _tokenizer is None:
        print(f"[Reranker] Loading cross-encoder '{MODEL_NAME}' …")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE)
        _model.eval()


def rerank(query: str, documents: list[str]) -> list[float]:
    """
    Parameters
    ----------
    query     : str
    documents : list[str]

    Returns
    -------
    scores : list[float]   Same length as *documents*, higher = more relevant.
    """
    _load()

    pairs = [(query, doc) for doc in documents]
    inputs = _tokenizer(
        pairs, padding=True, truncation=True, return_tensors="pt", max_length=512
    ).to(DEVICE)

    with torch.no_grad():
        logits = _model(**inputs).logits.squeeze()

    if logits.dim() == 0:
        scores = [logits.item()]
    else:
        scores = logits.cpu().tolist()

    print(f"[Reranker] Scored {len(scores)} document(s).")
    return scores
