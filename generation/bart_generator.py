"""
bart_generator.py
-----------------
Wraps facebook/bart-large-cnn for answer generation.
Accepts a prompt string (context + question) and returns a decoded answer.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "facebook/bart-large-cnn"

_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _tokenizer is None:
        print(f"[BARTGenerator] Loading model '{MODEL_NAME}' on {DEVICE} …")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
        _model.eval()


def generate_answer(
    prompt: str,
    max_new_tokens: int = 300,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
) -> str:
    """
    Parameters
    ----------
    prompt : str   Full prompt string (context + question + "Answer:").

    Returns
    -------
    answer : str
    """
    _load()

    input_ids = _tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)

    with torch.no_grad():
        output_ids = _model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=_tokenizer.eos_token_id,
        )

    answer = _tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    return answer
