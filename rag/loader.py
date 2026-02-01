from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from rag.utils import compute_sha256


@dataclass
class DocChunk:
    doc_name: str
    chunk_id: int
    text: str
    doc_hash: str


def load_txt_documents(doc_dir: str | Path) -> List[Tuple[str, str]]:
    """Returns list of (doc_name, full_text) for all .txt files."""
    doc_dir = Path(doc_dir)
    if not doc_dir.exists():
        return []

    docs: List[Tuple[str, str]] = []
    for p in sorted(doc_dir.glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append((p.name, text))
    return docs


def chunk_with_overlap(
    doc_name: str,
    text: str,
    doc_hash: str,
    max_chars: int = 800,
    overlap_chars: int = 100,
) -> List[DocChunk]:
    """
    Sliding-window chunking with overlap using a simple sentence split on '.'.
    For production, you can replace sentence splitting with nltk/spacy.
    """
    text = text.replace("\n", " ")
    sentences = [s.strip() + "." for s in text.split(".") if s.strip()]

    chunks: List[DocChunk] = []
    current_chunk = ""
    chunk_id = 0

    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= max_chars:
            current_chunk += (" " + sentence) if current_chunk else sentence
        else:
            if current_chunk:
                chunks.append(
                    DocChunk(
                        doc_name=doc_name,
                        chunk_id=chunk_id,
                        text=current_chunk.strip(),
                        doc_hash=doc_hash,
                    )
                )
                chunk_id += 1

                overlap = (
                    current_chunk[-overlap_chars:]
                    if len(current_chunk) > overlap_chars
                    else current_chunk
                )
                current_chunk = overlap + " " + sentence
            else:
                current_chunk = sentence

    if current_chunk:
        chunks.append(
            DocChunk(
                doc_name=doc_name,
                chunk_id=chunk_id,
                text=current_chunk.strip(),
                doc_hash=doc_hash,
            )
        )

    return chunks


def load_and_chunk_txt(
    doc_dir: str | Path,
    max_chars: int = 800,
    overlap_chars: int = 100,
) -> List[DocChunk]:
    """
    Loads .txt docs and chunks them with overlap.
    Adds SHA256 hash per document for traceability.
    """
    docs = load_txt_documents(doc_dir)
    all_chunks: List[DocChunk] = []

    for doc_name, text in docs:
        doc_hash = compute_sha256(text)
        all_chunks.extend(
            chunk_with_overlap(
                doc_name=doc_name,
                text=text,
                doc_hash=doc_hash,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return all_chunks
