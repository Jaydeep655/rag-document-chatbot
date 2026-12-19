"""RAG chatbot: ask questions about your own PDFs, with page citations.

Run: streamlit run app.py
Optional: set ANTHROPIC_API_KEY to answer with Claude instead of the local FLAN-T5 model.
"""
from pathlib import Path

import streamlit as st

import rag

SAMPLE = Path(__file__).parent / "sample_handbook.pdf"
SAMPLE_QUESTIONS = [
    "How many days of paid annual leave do employees get?",
    "What is the hotel limit per night?",
    "How should a lost laptop be reported?",
]
MAX_MB = 10

st.set_page_config(page_title="RAG Document Chatbot", page_icon="📄", layout="wide")
get_embeddings = st.cache_resource(show_spinner="Loading the embedding model...")(rag.load_embeddings)
get_llm = st.cache_resource(show_spinner="Loading the language model (first visit only)...")(rag.load_llm)

st.title("📄 RAG Chatbot: Ask Questions About Your Documents")
st.caption("Answers come only from the passages retrieved from your PDF, with the source page cited.")

with st.sidebar:
    st.header("Document")
    uploads = st.file_uploader(f"Upload PDFs (up to {MAX_MB} MB each)", type="pdf", accept_multiple_files=True)
    if not uploads:
        st.info("Using a sample employee handbook for a fictional company. Upload a PDF to use your own.")
    st.caption("This is a public demo: please don't upload confidential documents. "
               "Files are kept in memory for your session only.")

files = [(u.name, u.getvalue()) for u in uploads] if uploads else [(SAMPLE.name, SAMPLE.read_bytes())]
if any(len(data) > MAX_MB * 1024 * 1024 for _, data in files):
    st.error(f"Please keep each PDF under {MAX_MB} MB.")
    st.stop()

# The index lives in this visitor's session, so uploads are never shared between visitors
key = [(u.file_id, u.name) for u in uploads] if uploads else "sample"
if st.session_state.get("key") != key:
    with st.spinner("Indexing the document..."):
        try:
            st.session_state["store"] = rag.build_index(files, get_embeddings())
        except Exception:
            st.error("That PDF could not be read. It may be damaged or password-protected.")
            st.stop()
    st.session_state["key"] = key
    st.session_state["messages"] = []

store = st.session_state["store"]
if store is None:
    st.error("No text found in that PDF. Scanned pages need OCR first.")
    st.stop()


def show(message):
    with st.chat_message(message["role"]):
        st.write(message["text"])
        if message.get("sources"):
            with st.expander("Retrieved passages"):
                for s in message["sources"]:
                    st.markdown(f"**{s['source']}, page {s['page']}**")
                    st.text(s["text"])


for m in st.session_state["messages"]:
    show(m)

question = st.chat_input("Ask a question about the document")
if not uploads:
    for col, q in zip(st.columns(len(SAMPLE_QUESTIONS)), SAMPLE_QUESTIONS):
        if col.button(q, use_container_width=True):
            question = q

if question:
    user = {"role": "user", "text": question}
    show(user)
    with st.spinner("Searching the document and writing an answer..."):
        text, docs = rag.answer(question, store, get_llm())
    if text != rag.NOT_FOUND:
        text += f"\n\n*Source: {docs[0].metadata['source']}, page {docs[0].metadata['page']}*"
    reply = {"role": "assistant", "text": text,
             "sources": [{**d.metadata, "text": d.page_content} for d in docs]}
    show(reply)
    st.session_state["messages"] += [user, reply]
