# Datasets

HyCeRAG uses two publicly available Hugging Face datasets.

| Dataset | Split used | Purpose |
|---|---|---|
| [`mukulb/clustered_MASHQA_with_groups`](https://huggingface.co/datasets/mukulb/clustered_MASHQA_with_groups) | `train` | Qdrant index corpus |
| [`mukulb/medical_dataset`](https://huggingface.co/datasets/mukulb/medical_dataset) | `train` | Evaluation queries & ground-truth responses |

Both datasets are downloaded automatically at runtime via the `datasets` library.
No manual download is required.

## Preprocessing

Both datasets use a dialogue format with `<HUMAN>:` / `<ASSISTANT>:` tags.
The tags are stripped before encoding or evaluation.
