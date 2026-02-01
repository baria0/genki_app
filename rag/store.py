from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from rag.loader import DocChunk


@dataclass
class RetrievedChunk:
    doc_name: str
    chunk_id: int
    score: float  # display only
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
            score = 1.0 - float(dist)  # display only; can be negative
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
        data = self.collection.get(include=[])
        return data.get("ids", [])

    def sync_deletions(self, current_chunks: List[DocChunk]) -> int:
        current_ids = set(self._make_ids(current_chunks))
        stored_ids = set(self.list_all_ids())
        to_delete = sorted(stored_ids - current_ids)
        if to_delete:
            self.collection.delete(ids=to_delete)
        return len(to_delete)
