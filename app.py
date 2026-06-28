"""Streamlit chat UI for the Personal Knowledge Assistant.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src.config import load_config
from src.rag import RAGPipeline
from src.vectorstore import VectorStore

st.set_page_config(page_title="Personal Knowledge Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading index and model…")
def get_pipeline():
    cfg = load_config()
    if not VectorStore.exists(cfg.index_dir):
        return None, cfg, "no_index"
    try:
        rag = RAGPipeline(cfg)
    except Exception as e:  # pragma: no cover
        return None, cfg, f"error:{e}"
    return rag, cfg, "ok"


rag, cfg, status = get_pipeline()

st.title("📚 Personal Knowledge Assistant")
st.caption("Grounded, citation-aware Q&A over your Obsidian vault of AI/ML paper summaries.")

# ---- Sidebar -----------------------------------------------------------
with st.sidebar:
    st.header("Status")
    if status == "no_index":
        st.error("No index found. Build it first:")
        st.code("python cli.py index", language="bash")
        st.stop()
    elif status.startswith("error"):
        st.error(status)
        st.stop()

    st.success(f"Index loaded · {rag.retriever.store.index.ntotal} chunks")
    st.write(f"**Embeddings:** `{cfg.embeddings.model}`")
    st.write(f"**LLM:** `{cfg.llm.model}` via Ollama")

    ok, msg = rag.llm.is_available()
    if ok:
        st.success("Ollama reachable")
    else:
        st.warning(msg)

    st.divider()
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, cfg.retrieval.top_k)
    show_scores = st.checkbox("Show similarity scores", value=True)
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ---- Chat state --------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(m["sources"], start=1):
                    score = f" · {s['score']:.3f}" if show_scores else ""
                    st.markdown(f"**[{i}] {s['citation']}**{score}  \n`{s['source']}`")
                    st.caption(s["snippet"])

# ---- Input -------------------------------------------------------------
if prompt := st.chat_input("Ask about your notes…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            ans = rag.answer(prompt, top_k=top_k)
        st.markdown(ans.text)
        sources = [
            {
                "citation": rc.chunk.citation,
                "source": rc.chunk.source,
                "score": rc.score,
                "snippet": rc.chunk.text.replace("\n", " ")[:300] + "…",
            }
            for rc in ans.sources
        ]
        if sources:
            with st.expander("Sources"):
                for i, s in enumerate(sources, start=1):
                    score = f" · {s['score']:.3f}" if show_scores else ""
                    st.markdown(f"**[{i}] {s['citation']}**{score}  \n`{s['source']}`")
                    st.caption(s["snippet"])

    st.session_state.messages.append(
        {"role": "assistant", "content": ans.text, "sources": sources}
    )
