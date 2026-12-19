# RAG Document Q&A Chatbot

Ask questions about a PDF and get an answer with its source page.

1. Extract text per page and split it into overlapping chunks (800 characters, 100 overlap) with LangChain.
2. Embed the chunks with MiniLM sentence embeddings and index them in FAISS.
3. Retrieve the top 4 chunks and prompt the language model to answer only from them.

The demo uses FLAN-T5 on CPU, so it needs no API key. Set `ANTHROPIC_API_KEY` to answer with Claude instead. FLAN-T5 is a small model: answers are short and can be wrong, so the retrieved passages are always shown.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
`sample_handbook.pdf` describes a fictional company (made by `make_sample.py`).
