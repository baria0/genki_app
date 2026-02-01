# app.py
# Phase 4 (FREE): Embeddings (SentenceTransformers) + Chroma retrieval + Local LLM (Ollama) + Streamlit UI
# change
# Expected folder structure:
# genai_app/
#   app.py
#   data/
#     documents/     <-- put your .txt files here
#     vectorstore/   <-- created automatically
#
# Install deps:
#   pip install streamlit chromadb sentence-transformers requests
#
# Install Ollama + model:
#   ollama pull mistral
#   (optional) ollama pull llama3
#
# Run:
#   streamlit run app.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import logging
from datetime import datetime

import requests
import streamlit as st

# Configure logging
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_dir / f"rag_{datetime.now():%Y%m%d}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import hashlib
from datetime import datetime, timezone

def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()

# ----------------------------
# Phase 2: Load + Chunk
# ----------------------------
@dataclass
class DocChunk:
    doc_name: str
    chunk_id: int
    text: str
    doc_hash: str


def load_txt_documents(doc_dir: str | Path) -> List[tuple[str, str]]:
    """Returns list of (doc_name, full_text) for all .txt files."""
    doc_dir = Path(doc_dir)
    if not doc_dir.exists():
        return []

    docs: List[tuple[str, str]] = []
    for p in sorted(doc_dir.glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append((p.name, text))
    return docs


def chunk_by_paragraph(doc_name: str, text: str, doc_hash: str, min_chars: int = 200) -> List[DocChunk]:
    """
    Chunk by paragraphs. If paragraphs are too short, merge until min_chars is reached.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[DocChunk] = []

    buf = ""
    chunk_id = 0
    for para in paragraphs:
        if not buf:
            buf = para
        else:
            if len(buf) < min_chars:
                buf += "\n\n" + para
            else:
                chunks.append(DocChunk(doc_name=doc_name, chunk_id=chunk_id, text=buf, doc_hash=doc_hash))
                chunk_id += 1
                buf = para

    if buf:
        chunks.append(DocChunk(doc_name=doc_name, chunk_id=chunk_id, text=buf, doc_hash=doc_hash))

    return chunks

def chunk_by_paragraph(doc_name: str, text: str, doc_hash: str, min_chars: int = 200) -> List[DocChunk]:
    """
    Chunk by paragraphs. If paragraphs are too short, merge until min_chars is reached.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[DocChunk] = []

    buf = ""
    chunk_id = 0
    for para in paragraphs:
        if not buf:
            buf = para
        else:
            if len(buf) < min_chars:
                buf += "\n\n" + para
            else:
                chunks.append(DocChunk(doc_name=doc_name, chunk_id=chunk_id, text=buf, doc_hash=doc_hash))
                chunk_id += 1
                buf = para

    if buf:
        chunks.append(DocChunk(doc_name=doc_name, chunk_id=chunk_id, text=buf, doc_hash=doc_hash))

    return chunks


def chunk_with_overlap(
    doc_name: str, 
    text: str, 
    doc_hash: str,
    max_chars: int = 800,
    overlap_chars: int = 100
) -> List[DocChunk]:
    """
    Advanced chunking with sliding window and sentence boundaries.
    
    Args:
        doc_name: Name of the source document
        text: Full text to chunk
        doc_hash: SHA256 hash of the document
        max_chars: Maximum chunk size in characters
        overlap_chars: Number of characters to overlap between chunks
    
    Returns:
        List of DocChunk objects with overlapping context
    """
    # Split into sentences (basic approach)
    # For better results, consider using nltk.sent_tokenize
    text = text.replace('\n', ' ')
    sentences = [s.strip() + '.' for s in text.split('.') if s.strip()]
    
    chunks: List[DocChunk] = []
    current_chunk = ""
    chunk_id = 0
    
    for sentence in sentences:
        # Check if adding this sentence exceeds limit
        if len(current_chunk) + len(sentence) <= max_chars:
            current_chunk += " " + sentence if current_chunk else sentence
        else:
            # Save current chunk if it's not empty
            if current_chunk:
                chunks.append(DocChunk(
                    doc_name=doc_name,
                    chunk_id=chunk_id,
                    text=current_chunk.strip(),
                    doc_hash=doc_hash
                ))
                chunk_id += 1
                
                # Start new chunk with overlap from previous chunk
                # Take last N characters from previous chunk
                overlap = current_chunk[-overlap_chars:] if len(current_chunk) > overlap_chars else current_chunk
                current_chunk = overlap + " " + sentence
            else:
                # First sentence or single very long sentence
                current_chunk = sentence
    
    # Add final chunk
    if current_chunk:
        chunks.append(DocChunk(
            doc_name=doc_name,
            chunk_id=chunk_id,
            text=current_chunk.strip(),
            doc_hash=doc_hash
        ))
    
    logger.info(f"Created {len(chunks)} chunks from {doc_name} with overlap")
    return chunks


def load_and_chunk_txt(doc_dir: str | Path) -> List[DocChunk]:
    docs = load_txt_documents(doc_dir)
    all_chunks: List[DocChunk] = []
    for doc_name, text in docs:
        doc_hash = compute_sha256(text)
        # Use improved chunking with overlap
        all_chunks.extend(chunk_with_overlap(
            doc_name, 
            text, 
            doc_hash=doc_hash,
            max_chars=800,    # Maximum chunk size
            overlap_chars=100  # Overlap for context preservation
        ))
    return all_chunks



# ----------------------------
# Phase 3.5: Embeddings + Chroma
# ----------------------------
@dataclass
class RetrievedChunk:
    doc_name: str
    chunk_id: int
    score: float  # for display only (higher = better, approximate)
    text: str


class ChromaEmbeddingStore:
    def __init__(
        self,
        persist_dir: str = "data/vectorstore",
        collection_name: str = "docs",
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.model = SentenceTransformer(model_name)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )


    def reset_collection(self):
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
    )


    def count(self) -> int:
        return self.collection.count()

    @staticmethod
    def _make_ids(chunks: List[DocChunk]) -> List[str]:
        return [f"{c.doc_name}::chunk_{c.chunk_id}" for c in chunks]

    def upsert_chunks(self, chunks: List[DocChunk]):
        if not chunks:
            return

        ids = self._make_ids(chunks)
        documents = [c.text for c in chunks]
        indexed_at = datetime.now(timezone.utc).isoformat()
        metadatas = [
            {
                "doc_name": c.doc_name,
                "chunk_id": c.chunk_id,
                "doc_hash": c.doc_hash,
                "indexed_at": indexed_at,
            }
            for c in chunks
        ]


        embeddings = self.model.encode(documents, normalize_embeddings=True).tolist()

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        query = query.strip()
        if not query:
            return []

        q_emb = self.model.encode([query], normalize_embeddings=True).tolist()

        res = self.collection.query(
            query_embeddings=q_emb,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        out: List[RetrievedChunk] = []
        for doc_text, meta, dist in zip(docs, metas, dists):
            # NOTE: This "score" is just a display convenience.
            # Chroma often returns distances; smaller is better.
            # We'll convert to a rough similarity-like score.
            score = 1.0 - float(dist)
            out.append(
                RetrievedChunk(
                    doc_name=str(meta.get("doc_name", "unknown")),
                    chunk_id=int(meta.get("chunk_id", -1)),
                    score=score,
                    text=str(doc_text),
                )
            )
        return out

    def list_all_ids(self) -> List[str]:
        """
        Returns all IDs currently stored in the collection.
        """
        data = self.collection.get(include=[])
        return data.get("ids", [])

    def sync_deletions(self, current_chunks: List[DocChunk]) -> int:
        """
        Deletes 'stale' IDs from Chroma that no longer exist in the current filesystem chunks.
        Returns number of deleted items.
        """
        current_ids = set(self._make_ids(current_chunks))
        stored_ids = set(self.list_all_ids())

        to_delete = sorted(stored_ids - current_ids)
        if to_delete:
            self.collection.delete(ids=to_delete)

        return len(to_delete)
    

# ----------------------------
# Phase 4: Local LLM via Ollama (with better errors)
# ----------------------------
def ollama_is_running() -> bool:
    try:
        requests.get("http://localhost:11434", timeout=2)
        return True
    except Exception:
        return False


def ask_ollama_with_context(
    question: str,
    contexts: List[Dict[str, str]],
    model: str = "mistral",
    temperature: float = 0.2,
    timeout_s: int = 300,
) -> str:
    """
    Calls Ollama local server (http://localhost:11434) using /api/generate.
    Raises a clear error if:
    - model doesn't exist
    - server errors
    - empty response
    """
    context_block = ""
    for c in contexts:
        context_block += f"\n\n[EVIDENCE: {c['source']}]\n{c['text']}"


    prompt = f"""
You are a careful engineering assistant.


Use ONLY the information in the evidence blocks below.

IMPORTANT RULES:
- Every factual statement MUST be followed by a citation.
- Citations must use the exact EVIDENCE label.
- Citations must be written exactly as: [EVIDENCE: <label>]
- If multiple facts come from different evidence blocks, cite each one separately.
- Do NOT combine multiple facts under a single citation.
- If a fact is not supported by the evidence, do NOT include it.

If the answer is not fully supported by the evidence, say:
"Insufficient information in the provided documents."

Evidence:
{context_block}

Question:
{question}

Answer (use bullet points, each bullet with its own citation):

""".strip()

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "stream": False,
        },
        timeout=timeout_s,
    )

    if resp.status_code != 200:
        # This will clearly show things like "model not found"
        raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text}")

    data = resp.json()
    answer = (data.get("response") or "").strip()
    if not answer:
        raise RuntimeError(f"Ollama returned empty response. Payload: {data}")

    return answer


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Phase 4: RAG + Ollama", layout="centered")
st.title("Phase 4: RAG Answering with Ollama (Free, Local)")
st.write("Retrieval uses embeddings + Chroma. Answer generation uses a local Ollama model. No API keys.")

# Load + chunk
chunks = load_and_chunk_txt("data/documents")
if not chunks:
    st.warning("No .txt documents found in `data/documents/`. Add at least one .txt file and restart.")
    st.stop()

# Sidebar: KB stats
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

# Index controls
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

# Ask section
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
    contexts: List[Dict[str, str]] = []
    for r in retrieved:
        contexts.append(
            {
                "source": f"{r.doc_name} (chunk {r.chunk_id}, score {r.score:.3f})",
                "text": r.text,
            }
        )

    if show_retrieved:
        st.markdown("### Retrieved sources (used as context)")
        for c in contexts:
            st.markdown(f"**{c['source']}**")
            st.text_area(label=c["source"], value=c["text"], height=140)

    # 3) Ask Ollama (with spinner + clear errors)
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
