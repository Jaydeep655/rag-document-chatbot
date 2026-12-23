"""Retrieval-augmented question answering over PDFs."""
import io
import os

import numpy as np
import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_LLM = "google/flan-t5-base"
CLAUDE_MODEL = "claude-haiku-5-5"
TOP_K = 4
CANDIDATES = 50
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
NOT_FOUND = "I couldn't find that in the document."
PROMPT = (
    "Answer the question using only the context. If the answer is not in the context, say \"not found\".\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)


def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True})


class HybridIndex:
    """Meaning search (MiniLM + FAISS) and keyword search (TF-IDF), merged by reciprocal rank fusion.

    Embeddings find paraphrases; keywords find exact names, codes and numbers. On SQuAD the mix beats either one
    (see evaluate.py).
    """

    def __init__(self, chunks, embeddings):
        self.chunks = chunks
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk"] = i
        self.dense = FAISS.from_documents(chunks, embeddings)
        try:
            self.vectorizer = TfidfVectorizer(sublinear_tf=True, stop_words="english")
            self.matrix = self.vectorizer.fit_transform(c.page_content for c in chunks)
        except ValueError:  # nothing but stop words or symbols: fall back to embeddings only
            self.vectorizer = None

    def by_meaning(self, question, k=CANDIDATES):
        return [d.metadata["chunk"] for d in self.dense.similarity_search(question, k=min(k, len(self.chunks)))]

    def by_keyword(self, question, k=CANDIDATES):
        if self.vectorizer is None:
            return []
        scores = (self.matrix @ self.vectorizer.transform([question]).T).toarray().ravel()
        return [int(i) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]

    def search(self, question, k=TOP_K):
        return [self.chunks[i] for i in fuse(self.by_meaning(question), self.by_keyword(question))[:k]]


def fuse(*rankings, constant=60):
    """Reciprocal rank fusion: items ranked highly by several searches come first."""
    points = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            points[item] = points.get(item, 0) + 1 / (constant + rank)
    return sorted(points, key=points.get, reverse=True)


def build_index(files, embeddings):
    """files: iterable of (name, pdf bytes). Returns a HybridIndex, or None if there is no text."""
    pages = []
    for name, data in files:
        for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(Document(page_content=text, metadata={"source": name, "page": number}))
    chunks = SPLITTER.split_documents(pages)
    return HybridIndex(chunks, embeddings) if chunks else None


class LocalLLM:
    """FLAN-T5 on CPU, so the public demo needs no API key."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            LOCAL_LLM, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()

    def __call__(self, prompt):
        ids = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=120, num_beams=2)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)


class ClaudeLLM:
    """Used instead of the local model when ANTHROPIC_API_KEY is set."""

    def __init__(self):
        from langchain_anthropic import ChatAnthropic
        self.model = ChatAnthropic(model=CLAUDE_MODEL, max_tokens=500)

    def __call__(self, prompt):
        return self.model.invoke(prompt).content


def load_llm():
    return ClaudeLLM() if os.environ.get("ANTHROPIC_API_KEY") else LocalLLM()


def answer(question, store, llm):
    """Return (answer, retrieved chunks), best match first."""
    docs = store.search(question)
    context = "\n\n".join(d.page_content for d in docs)
    text = llm(PROMPT.format(context=context, question=question)).strip()
    if not text or "not found" in text.lower():
        text = NOT_FOUND
    return text, docs
