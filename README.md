# HyCeRAG 🏥

**Hybrid Cross-Encoder Retrieval-Augmented Generation for Medical Question Answering**

> IIIT Una · School of Computing  
> Nikhil · Nishtha Hooda · Vikram Kumar · Nedal Ababneh  
> Funded by HIMCOSTE

---

## Overview

HyCeRAG is a modular RAG pipeline that combines:

- **Dense retrieval** — bi-encoder (`bge-medical-small-en-v1.5`) + Qdrant vector store
- **Sparse retrieval** — TF-IDF over the full MASHQA corpus
- **Cross-Encoder reranking** — `ms-marco-MiniLM-L-6-v2` refines the merged candidate list
- **Seq2Seq generation** — `facebook/bart-large-cnn` produces the final answer

The system is served as a FastAPI REST API and has been deployed as the backend for the
**Strisakhi** and **Strisaksham** Android applications.

---

## Architecture

```
Query
  │
  ├─► Dense Retriever (BGE bi-encoder → Qdrant cosine search)   ─┐
  │                                                               ├─► Hybrid Merge (0.8 dense + 0.2 sparse)
  └─► Sparse Retriever (TF-IDF over MASHQA corpus)              ─┘
                                                                  │
                                                          Cross-Encoder Reranker
                                                                  │
                                                        Top-k Documents (context)
                                                                  │
                                                        BART-large-CNN Generator
                                                                  │
                                                              Answer
```

---

## Repository Layout

```
HyCeRAG/
├── app/
│   ├── main.py            # chat() orchestration function
│   └── api.py             # FastAPI routes (/predict GET & POST)
├── retrieval/
│   ├── dense_retriever.py # BGE bi-encoder + Qdrant
│   ├── sparse_retriever.py# TF-IDF
│   ├── hybrid_retriever.py# Merge + rerank pipeline
│   └── reranker.py        # Cross-Encoder scoring
├── generation/
│   └── bart_generator.py  # BART-large-CNN wrapper
├── indexing/
│   └── build_qdrant_index.py  # One-time index builder
├── datasets/
│   └── README.md          # Dataset info
├── docs/
│   ├── architecture.png
│   └── methodology.png
├── experiments/
│   ├── evaluation.py      # Full evaluation suite
│   └── results/
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- A running [Qdrant](https://qdrant.tech/documentation/quick_start/) instance on `localhost:6333`

```bash
# Run Qdrant via Docker
docker run -p 6333:6333 qdrant/qdrant
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Build the vector index (one-time)

```bash
python -m indexing.build_qdrant_index
```

This downloads the MASHQA dataset, encodes all documents with the BGE model, and uploads them to Qdrant.

### 4. Start the API server

```bash
python -m app.api
# or
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Query

```bash
# GET
curl "http://localhost:8000/predict?query=What+are+the+symptoms+of+PCOS?"

# POST
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"query": "What are the symptoms of PCOS?"}'
```

---

## Evaluation

```bash
python -m experiments.evaluation --start 0 --end 100
```

| Metric | Value |
|---|---|
| Avg BLEU Score | — |
| Mean Semantic Similarity | — |
| Exact-Match Accuracy | — |
| Mean Reciprocal Rank | — |
| Avg nDCG | — |

*(Fill in after running evaluation)*

---

## Models Used

| Role | Model | Source |
|---|---|---|
| Dense encoder | `aleynahukmet/bge-medical-small-en-v1.5` | Hugging Face |
| Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Hugging Face |
| Generator | `facebook/bart-large-cnn` | Hugging Face |

---

## Datasets

| Dataset | Purpose |
|---|---|
| `mukulb/clustered_MASHQA_with_groups` | Retrieval corpus |
| `mukulb/medical_dataset` | Evaluation |

---

## Citation

If you use HyCeRAG in your research, please cite:

```bibtex
@article{hycerag2025,
  title   = {HyCeRAG: Hybrid Cross-Encoder Retrieval-Augmented Generation for Medical QA},
  author  = {Nikhil and Hooda, Nishtha and Kumar, Vikram and Ababneh, Nedal},
  year    = {2025},
  note    = {IIIT Una, School of Computing. Funded by HIMCOSTE.}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
