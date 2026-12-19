"""Retrieval-augmented question answering over PDFs."""
import io
import os

import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from pypdf import PdfReader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_LLM = "google/flan-t5-base"
CLAUDE_MODEL = "claude-haiku-5-5"
TOP_K = 4
NOT_FOUND = "I couldn't find that in the document."
PROMPT = (
    "Answer the question using only the context. If the answer is not in the context, say \"not found\".\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)


def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True})


def build_index(files, embeddings):
    """files: iterable of (name, pdf bytes). Returns a FAISS store, or None if there is no text."""
    pages = []
    for name, data in files:
        for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(Document(page_content=text, metadata={"source": name, "page": number}))
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(pages)
    return FAISS.from_documents(chunks, embeddings) if chunks else None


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
    docs = store.similarity_search(question, k=TOP_K)
    context = "\n\n".join(d.page_content for d in docs)
    text = llm(PROMPT.format(context=context, question=question)).strip()
    if not text or "not found" in text.lower():
        text = NOT_FOUND
    return text, docs
