from __future__ import annotations

from typing import Dict, List

import streamlit as st
import requests

from rag.utils import setup_logging
from rag.loader import load_and_chunk_txt
from rag.store import ChromaEmbeddingStore
from rag.llm_ollama import ollama_is_running, ask_ollama_with_context

logger = setup_logging()

st.set_page_config(page_title="Phase 4: RAG + Ollama", layout="centered")
st.title("Phase 4: RAG Answering with Ollama (Free, Local)")
st.write("Retrieval uses embeddings + Chroma. Answer generation uses a local Ollama model. No API keys.")

# ---- Load + chunk (runs on each Streamlit rerun)
chunks = load_and_chunk_txt("data/documents", max_chars=800, overlap_chars=100)
if not chunks:
    st.warning("No .txt documents found in `data/documents/`. Add at least one .txt file and restart.")
    st.stop()

# Sidebar: KB statss
st.sidebar.header("Knowledge Base")
docs: Dict[str, int] = {}
for c in chunks:
    docs.setdefault(c.doc_name, 0)
    docs[c.doc_name] += 1
st.sidebar.write(f"Documents: {len(docs)}")
st.sidebar.write(f"Chunks (current): {len(chunks)}")
st.sidebar.json(docs)

# Fixed embedding model for MVP (avoid mixing vector spaces)
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

@st.cache_resource
def get_store(model_name: str):
    return ChromaEmbeddingStore(
        persist_dir="data/vectorstore",
        collection_name="docs",
        model_name=model_name,
    )

store = get_store(EMBED_MODEL_NAME)

st.sidebar.header("Vector store")
st.sidebar.write(f"Indexed chunks in store: {store.count()}")

# Ollama status
st.sidebar.header("Ollama")
if ollama_is_running():
    st.sidebar.success("Ollama server detected (localhost:11434).")
else:
    st.sidebar.error("Ollama not reachable. Open Ollama app or run: `ollama serve`")

# ---- Index controls
st.subheader("Index documents (required once)")
col1, col2 = st.columns(2)

with col1:
    if st.button("Index / Update chunks"):
        logger.info(f"Starting indexing: {len(chunks)} chunks to process")
        store.upsert_chunks(chunks)
        deleted = store.sync_deletions(chunks)
        logger.info(f"Indexing complete: {len(chunks)} indexed, {deleted} deleted")
        st.success(
            f"Indexed/updated {len(chunks)} chunks. "
            f"Deleted stale: {deleted}. "
            f"Store count: {store.count()}"
        )

with col2:
    if st.button("Reset store (delete all)"):
        store.reset_collection()
        st.warning("Vector store reset. Please index again.")

st.divider()

# ---- Ask section
st.subheader("Ask")
question = st.text_input("Your question:", placeholder="e.g., What inspection is required after hydraulic pressure loss?")
top_k = st.slider("Retrieve how many chunks?", 1, 8, 3)

with st.expander("LLM settings (Ollama)"):
    ollama_model = st.text_input("Ollama model name", value="mistral")  # e.g. mistral, llama3
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2)
    show_retrieved = st.checkbox("Show retrieved chunks", value=True)

if st.button("Answer", disabled=not bool(question.strip())):
    if store.count() == 0:
        st.error("Vector store is empty. Click 'Index / Update chunks' first.")
        st.stop()

    if not ollama_is_running():
        st.error("Ollama is not running. Open the Ollama app or run `ollama serve`, then try again.")
        st.stop()

    # 1) Retrieve
    logger.info(f"Searching for: '{question[:100]}' with top_k={top_k}")
    retrieved = store.search(question, top_k=top_k)
    logger.info(f"Retrieved {len(retrieved)} chunks")

    # 2) Build contexts
    contexts: List[Dict[str, str]] = [
        {"source": f"{r.doc_name} (chunk {r.chunk_id}, score {r.score:.3f})", "text": r.text}
        for r in retrieved
    ]

    if show_retrieved:
        st.markdown("### Retrieved sources (used as context)")
        for c in contexts:
            st.markdown(f"**{c['source']}**")
            st.text_area(label=c["source"], value=c["text"], height=140)

    # 3) Ask Ollama
    st.markdown("### Answer")
    try:
        with st.spinner("Generating answer with Ollama..."):
            logger.info(f"Calling Ollama model: {ollama_model}, temp: {temperature}")
            answer = ask_ollama_with_context(
                question=question,
                contexts=contexts,
                model=ollama_model.strip() or "mistral",
                temperature=temperature,
            )
            logger.info(f"LLM response received: {len(answer)} chars")
        st.success(answer)
    except requests.exceptions.ConnectionError:
        logger.error("Ollama connection failed")
        st.error("Could not connect to Ollama. Is it running at http://localhost:11434 ?")
    except requests.exceptions.ReadTimeout:
        st.error("Ollama timed out. Try a smaller model (mistral) or wait longer.")
    except Exception as e:
        logger.error(f"LLM error: {e}", exc_info=True)
        st.error(f"LLM call failed: {e}")

    # 4) Sources
    st.markdown("### Sources used")
    for c in contexts:
        st.write(f"- {c['source']}")
