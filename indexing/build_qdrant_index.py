"""
build_qdrant_index.py
---------------------
One-time script to encode the MASHQA dataset and upload vectors to Qdrant.
Run this before starting the API server.

Usage
-----
    python -m indexing.build_qdrant_index
"""

import numpy as np
import torch
from datasets import load_dataset
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, VectorParams

from retrieval.dense_retriever import encode_texts
from retrieval.sparse_retriever import fit as fit_sparse

np.random.seed(42)
torch.manual_seed(42)

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "mAsha_rag_crossencoder_1"
DATASET_NAME = "mukulb/clustered_MASHQA_with_groups"
VECTOR_DIM = 384
BATCH_SIZE = 64


def _collection_has_data(client: QdrantClient, name: str, expected: int) -> bool:
    try:
        count = client.count(collection_name=name).count
        print(f"[Index] Collection '{name}' has {count} vectors (expected {expected}).")
        return count >= expected
    except UnexpectedResponse:
        return False


def _ensure_collection(client: QdrantClient, name: str) -> None:
    try:
        client.get_collection(collection_name=name)
        print(f"[Index] Collection '{name}' already exists.")
    except UnexpectedResponse as e:
        if "Not found" in str(e):
            print(f"[Index] Creating collection '{name}' …")
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
        else:
            raise


def build_index() -> None:
    # 1. Load dataset
    print(f"[Index] Loading dataset '{DATASET_NAME}' …")
    ds = load_dataset(DATASET_NAME, split="train")

    def clean(example):
        example["text"] = (
            example["text"].replace("<HUMAN>:", "").replace("<ASSISTANT>:", "")
        )
        return example

    ds = ds.map(clean)
    corpus: list[str] = ds["text"]
    groups: list[str] = ds["group_name"]

    # 2. Fit sparse retriever (TF-IDF) — persisted in memory for the running process
    fit_sparse(corpus)

    # 3. Connect to Qdrant
    client = QdrantClient(url=QDRANT_URL)

    if _collection_has_data(client, COLLECTION_NAME, len(corpus)):
        print("[Index] Index already up-to-date. Nothing to do.")
        return

    # 4. Encode
    print(f"[Index] Encoding {len(corpus)} documents …")
    vectors = encode_texts(corpus, batch_size=BATCH_SIZE, show_progress=True)

    # 5. Create collection if needed
    _ensure_collection(client, COLLECTION_NAME)

    # 6. Upload
    payload = [
        {"text": text, "group_name": group} for text, group in zip(corpus, groups)
    ]
    ids = list(range(len(payload)))

    print("[Index] Uploading vectors to Qdrant …")
    client.upload_collection(
        collection_name=COLLECTION_NAME,
        vectors=vectors,
        payload=payload,
        ids=ids,
        batch_size=32,
    )
    print("[Index] Upload complete.")


if __name__ == "__main__":
    build_index()
