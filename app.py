import logging
import re

import streamlit as st

from src.followup import rewrite
from src.generator import generate
from src.retriever import Retriever
from src.vector_store import VectorStore

st.set_page_config(page_title="AskMyDocs")
st.title("AskMyDocs")


@st.cache_resource
def services():
    store = VectorStore()
    return store, Retriever(store)


store, retriever = services()
history = st.session_state.setdefault("history", [])

with st.sidebar:
    files = st.file_uploader("Documents", type=["pdf", "txt", "md", "docx"],
                             accept_multiple_files=True)
    size = st.slider("Chunk size (words)", 80, 200, 150)
    overlap = st.slider("Overlap (words)", 0, 60, 30)
    top_k = st.slider("Chunks per answer", 1, 8, 4)
    if st.button("Add documents") and files:
        for f in files:
            try:
                with st.spinner(f"Processing {f.name}"):
                    added = store.add(f.name, f.getvalue(), size, overlap)
                st.success(f"{f.name}: {added} chunks" if added else f"{f.name}: already added")
            except Exception as error:
                logging.exception("Ingestion failed")
                st.error(f"{f.name}: {error}")
    if st.button("Clear knowledge base"):
        store.clear()
        history.clear()
    names = sorted({c["source"] for c in store.all_chunks()})
    selected = st.multiselect("Search in", names, default=names)


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        for n, c in enumerate(message.get("sources", []), 1):
            with st.expander(f"[{n}] {c['source']}, page {c['page']}"):
                st.text(c["text"])


for message in history:
    show(message)

if question := st.chat_input("Ask about your documents"):
    history.append({"role": "user", "text": question})
    show(history[-1])
    try:
        with st.spinner("Searching and answering"):
            query = rewrite(question, history[:-1])
            if re.search(r"\babout\??$|summar|overview", question.strip(), re.I):
                docs = [c for c in store.all_chunks() if c["source"] in selected]
                chunks = sorted(docs, key=lambda c: c["page"])[:6]
            else:
                chunks = retriever.retrieve(query, selected, top_k)
            answer = generate(query, chunks)
        history.append({"role": "assistant", "text": answer, "sources": chunks})
        show(history[-1])
    except Exception as error:
        logging.exception("Question failed")
        st.error(f"Could not answer: {error}")