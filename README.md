# RAG document Q&A chatbot

[![tests](https://github.com/Jaydeep655/rag-document-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/Jaydeep655/rag-document-chatbot/actions/workflows/tests.yml)

**Live demo:** https://jaydeep-rag-chatbot.streamlit.app

Ask questions about a PDF and get an answer with its source page. Retrieval combines meaning search and keyword search,
and is measured on a public benchmark.

![An answer with its page citation](docs/demo.png)

## How it works

```mermaid
flowchart LR
    P[PDF] --> C[Chunks with page numbers<br/>800 characters, 100 overlap]
    C --> E[MiniLM embeddings in FAISS]
    C --> K[TF-IDF keyword index]
    Q[Question] --> E & K
    E & K --> F[Reciprocal rank fusion<br/>top 4 chunks]
    F --> L[FLAN-T5] --> A[Answer with source page]
```

Embeddings find paraphrases; keywords find exact names, codes and numbers. Fusion keeps the chunks that either search
ranks highly.

## Retrieval results

`evaluate.py` indexes all 2,067 paragraphs of the SQuAD v1.1 validation set (2,904 chunks) and asks 1,000 random
questions. A hit means a chunk from the right paragraph was returned.

| Search | Top 1 | Top 2 | Top 4 | Top 8 |
|---|---|---|---|---|
| Embeddings only | 62.0% | 73.4% | 82.6% | 89.1% |
| Keywords only | 68.0% | 78.6% | 86.1% | 90.4% |
| **Hybrid (used in the app)** | **70.3%** | **80.9%** | **89.0%** | **94.4%** |

![Retrieval hit rate by method](docs/retrieval.png)

SQuAD questions were written by people looking at the paragraph, so they share many words with it. That favours keyword
search; expect embeddings to matter more when users phrase things their own way.

## Limits

- These numbers measure retrieval, not the final answers. FLAN-T5 is a small model that runs on a free CPU: answers are
  short and can be wrong, so the retrieved passages are always shown.
- Scanned PDFs need OCR first.

Set `ANTHROPIC_API_KEY` to answer with a larger hosted model instead of FLAN-T5.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
pip install datasets matplotlib pytest && python evaluate.py && pytest
```

`sample_handbook.pdf` describes a fictional company (made by `make_sample.py`).

Built by [Jaydeep Dandiwala](https://github.com/Jaydeep655).
