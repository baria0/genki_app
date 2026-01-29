from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.loader import DocChunk


@dataclass
class RetrievedChunk:
    doc_name: str
    chunk_id: int
    score: float
    text: str


class TfidfRetriever:
    """
    Simple retrieval over chunks using TF-IDF + cosine similarity.
    Great for Phase 3 because it's easy to understand & debug.
    """

    def __init__(self, chunks: List[DocChunk]):
        self.chunks = chunks
        self.texts = [c.text for c in chunks]

        # Basic, robust TF-IDF settings
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",   # if your docs are German/Turkish we can change this
            ngram_range=(1, 2),
            max_features=30000,
        )
        self.doc_matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        if not query.strip():
            return []

        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix).flatten()

        # get top-k indices
        top_idx = sims.argsort()[::-1][:top_k]

        results: List[RetrievedChunk] = []
        for idx in top_idx:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    doc_name=c.doc_name,
                    chunk_id=c.chunk_id,
                    score=float(sims[idx]),
                    text=c.text,
                )
            )
        return results
