from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from rag.loader import DocChunk


@dataclass
class RetrievedChunk:
    doc_name: str
    chunk_id: int
    score: float  # higher = more similar
    text: str


class ChromaEmbeddingStore:
    """
    Local embedding-based retrieval using:
    - SentenceTransformer for embeddings
    - ChromaDB for vector search + persistence
    """

    def __init__(
        self,
        persist_dir: str = "data/vectorstore",
        collection_name: str = "docs",
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Embedding model (local)
        self.model = SentenceTransformer(model_name)

        # Chroma persistent client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def _make_ids(self, chunks: List[DocChunk]) -> List[str]:
        # stable IDs so we can upsert
        return [f"{c.doc_name}::chunk_{c.chunk_id}" for c in chunks]

    def reset_collection(self):
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(name=name)

    def upsert_chunks(self, chunks: List[DocChunk]):
        if not chunks:
            return

        ids = self._make_ids(chunks)
        documents = [c.text for c in chunks]
        metadatas = [{"doc_name": c.doc_name, "chunk_id": c.chunk_id} for c in chunks]

        # compute embeddings
        embeddings = self.model.encode(documents, normalize_embeddings=True).tolist()

        # upsert into chroma
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def count(self) -> int:
        return self.collection.count()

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

        # Chroma returns distances (smaller = closer) for many setups.
        # Because we used normalized embeddings, distance is often related to cosine.
        # We'll convert it into a "score" (higher = better) for easier understanding.
        out: List[RetrievedChunk] = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for doc_text, meta, dist in zip(docs, metas, dists):
            score = 1.0 - float(dist)  # simple conversion for display
            out.append(
                RetrievedChunk(
                    doc_name=meta.get("doc_name", "unknown"),
                    chunk_id=int(meta.get("chunk_id", -1)),
                    score=score,
                    text=doc_text,
                )
            )
        return out
