"""RAG chatbot: ask questions about your own PDFs, with page citations.

Run: streamlit run app.py
Optional: set ANTHROPIC_API_KEY to answer with Claude instead of the local FLAN-T5 model.
"""
from html import escape
from pathlib import Path

import streamlit as st

import rag
import ui

SAMPLE = Path(__file__).parent / "sample_handbook.pdf"
SAMPLE_QUESTIONS = [
    "How many days of paid annual leave do employees get?",
    "What is the hotel limit per night?",
    "How quickly must a lost laptop be reported?",
]
MAX_MB = 10

st.set_page_config(page_title="RAG Document Chatbot", page_icon=":material/description:", layout="wide")
ui.setup(accent="#2563EB", soft="#DBEAFE")
get_embeddings = st.cache_resource(show_spinner="Loading the embedding model...")(rag.load_embeddings)
get_llm = st.cache_resource(show_spinner="Loading the language model (first visit only)...")(rag.load_llm)

ui.hero(
    "Retrieval-augmented generation",
    "Ask questions about any PDF",
    "Answers come only from passages retrieved from your document, and every answer cites its page.",
    ["LangChain", "FAISS", "Sentence-Transformers", "FLAN-T5", "Streamlit"],
)

with st.sidebar:
    st.header("Your document")
    ui.hint("Start with the sample handbook, or upload your own PDF.")
    uploads = st.file_uploader(f"Upload PDFs, up to {MAX_MB} MB each", type="pdf", accept_multiple_files=True)

files = [(u.name, u.getvalue()) for u in uploads] if uploads else [(SAMPLE.name, SAMPLE.read_bytes())]
if any(len(data) > MAX_MB * 1024 * 1024 for _, data in files):
    st.error(f"That file is over {MAX_MB} MB. Please upload a smaller PDF.")
    st.stop()

# The index lives in this visitor's session, so uploads are never shared between visitors
key = [(u.file_id, u.name) for u in uploads] if uploads else "sample"
if st.session_state.get("key") != key:
    with st.spinner("Reading and indexing the document..."):
        try:
            st.session_state["store"] = rag.build_index(files, get_embeddings())
        except Exception:
            st.error("That PDF could not be read. It may be damaged or password-protected. Try another file.")
            st.stop()
    st.session_state["key"] = key
    st.session_state["messages"] = []

store = st.session_state["store"]
if store is None:
    st.error("No text found in that PDF. Scanned pages need OCR before they can be searched.")
    st.stop()

chunks = list(store.docstore._dict.values())
pages = len({(c.metadata["source"], c.metadata["page"]) for c in chunks})
with st.sidebar:
    names = ", ".join(escape(name) for name, _ in files)
    label = "Sample: fictional company handbook" if not uploads else f"{len(files)} file{'s' * (len(files) > 1)}"
    ui.html(f'<div class="app-card"><p class="app-label">{label}</p><h3>{names}</h3>'
            f'<p class="app-hint">{pages} page{"s" * (pages != 1)} split into {len(chunks)} searchable passages. '
            f'Each answer reads the {rag.TOP_K} closest passages.</p></div>')
    if st.button("Clear conversation", use_container_width=True, disabled=not st.session_state["messages"]):
        st.session_state["messages"] = []
        st.rerun()
    ui.hint("Public demo: please don't upload confidential files. "
            "Uploads stay in memory for your visit only and are never stored.")


def show(message):
    avatar = ":material/person:" if message["role"] == "user" else ":material/description:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["text"])
        if message.get("cite"):
            ui.html(f'<span class="app-pill tone-info">Source: {escape(message["cite"])}</span>')
        if message.get("sources"):
            with st.expander(f"Show the {len(message['sources'])} passages it read"):
                for s in message["sources"]:
                    st.markdown(f"**{s['source']}, page {s['page']}**")
                    st.text(s["text"])


for m in st.session_state["messages"]:
    show(m)

question = st.chat_input("Ask a question about the document")
if not st.session_state["messages"]:
    st.subheader("Try a question" if not uploads else "Ask your first question")
    if not uploads:
        for col, q in zip(st.columns(len(SAMPLE_QUESTIONS)), SAMPLE_QUESTIONS):
            if col.button(q, use_container_width=True):
                question = q
    ui.hint("The first answer can take up to a minute while the language model loads on this free server. "
            "After that, answers take a few seconds.")

if question:
    user = {"role": "user", "text": question}
    show(user)
    with st.spinner("Searching the document and writing an answer..."):
        text, docs = rag.answer(question, store, get_llm())
    found = text != rag.NOT_FOUND
    reply = {"role": "assistant", "text": text,
             "cite": f"{docs[0].metadata['source']}, page {docs[0].metadata['page']}" if found else None,
             "sources": [{**d.metadata, "text": d.page_content} for d in docs]}
    st.session_state["messages"] += [user, reply]
    st.rerun()

ui.footer("rag-document-chatbot")
