"""Streamlit interface for the citation-backed RAG assistant."""

from __future__ import annotations

from pathlib import Path

from rag_assistant.generation import GroundedAnswerer
from rag_assistant.ingestion import ingest_paths
from rag_assistant.retrieval import LocalIndex

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover - only used when Streamlit is absent
    raise RuntimeError("Run `pip install streamlit` to use the web UI") from exc


st.set_page_config(page_title="Technical Docs RAG", page_icon="📚", layout="wide")
st.title("Citation-Backed Technical Docs RAG Assistant")
st.caption("Answers are grounded in indexed documentation and include source citations.")

index_path = Path(st.sidebar.text_input("Index path", "index.json"))
source_paths = st.sidebar.text_input("Source folder or file", "docs")
max_chars = st.sidebar.slider("Chunk size", min_value=400, max_value=4000, value=1800, step=100)
use_openai = st.sidebar.checkbox("Use OpenAI generation", value=False)

if st.sidebar.button("Build index"):
    paths = [Path(value.strip()) for value in source_paths.split(",") if value.strip()]
    with st.spinner("Ingesting documents..."):
        chunks = ingest_paths(paths, max_chars=max_chars)
        LocalIndex(chunks).save(index_path)
    st.sidebar.success(f"Indexed {len(chunks)} chunks.")

question = st.text_area("Question", placeholder="How is authentication configured?")
if st.button("Ask", type="primary") and question.strip():
    try:
        index = LocalIndex.load(index_path)
        results = index.search(question, top_k=5)
        answerer = GroundedAnswerer.from_openai() if use_openai else GroundedAnswerer()
        st.markdown(answerer.answer(question, results))
        if results:
            with st.expander("Retrieved context"):
                for result in results:
                    st.markdown(f"**{result.chunk.citation}** · score `{result.score:.3f}`")
                    st.code(result.chunk.text)
    except FileNotFoundError:
        st.error(f"Index not found at {index_path}. Build an index first.")
