# Build LLM from Scratch

A hands-on project for building a large language model from the ground up, following the core stages of data preprocessing, tokenization, and embedding preparation.

## Project Structure

```
.
├── notebooks/
│   └── Tokenizer.ipynb     # Step-by-step tokenization and embedding walkthrough
├── assets/
│   └── class-9-science.pdf # Source text used for tokenizer training
├── main.py
├── requirements.txt
└── pyproject.toml
```

## Notebooks

### [Tokenizer.ipynb](notebooks/Tokenizer.ipynb)

Covers the full pipeline from raw text to input embeddings:

1. **Text ingestion** — read a info from `verdict.txt`
2. **Basic tokenization** — splits text on whitespace and punctuation using `re`
3. **Vocabulary creation** — builds a word-to-integer mapping from sorted unique tokens
4. **SimpleTokenizerV1** — encode/decode with a fixed vocabulary (raises `KeyError` on unknown words)
5. **SimpleTokenizerV2** — adds `<|unk|>` and `<|endoftext|>` special tokens to handle out-of-vocabulary words and document boundaries
6. **Byte Pair Encoding (BPE)** — uses OpenAI's `tiktoken` library with the GPT-2 tokenizer, which handles unknown subwords natively
7. **Sliding window data sampling** — creates input/target pairs for next-token prediction using a configurable context size and stride
8. **GPTDatasetV1** — a PyTorch `Dataset` that tokenizes a text corpus and returns sliding-window chunks
9. **Token embeddings** — maps token IDs to dense vectors via `torch.nn.Embedding`
10. **Positional embeddings** — adds learned position encodings so the model knows token order; final input embeddings are `token_embeddings + pos_embeddings`

## Setup

```bash
pip install -r requirements.txt
pip install tiktoken torch
```

## Dependencies

- `pypdf` — PDF text extraction
- `tiktoken` — OpenAI's BPE tokenizer (GPT-2 encoding)
- `torch` — embeddings and data loading
