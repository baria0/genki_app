from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class DocChunk:
    doc_name: str
    chunk_id: int
    text: str


def load_txt_documents(doc_dir: str | Path) -> List[tuple[str, str]]:
    """Returns list of (doc_name, full_text)."""
    doc_dir = Path(doc_dir)
    if not doc_dir.exists():
        return []

    docs: List[tuple[str, str]] = []
    for p in sorted(doc_dir.glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append((p.name, text))
    return docs


def chunk_by_paragraph(doc_name: str, text: str, min_chars: int = 200) -> List[DocChunk]:
    """
    Chunk by paragraphs. If paragraphs are too short, merge until min_chars is reached.
    Good for manuals because paragraphs are semantic units.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[DocChunk] = []

    buf = ""
    chunk_id = 0
    for para in paragraphs:
        if not buf:
            buf = para
        else:
            # merge until we have enough content
            if len(buf) < min_chars:
                buf += "\n\n" + para
            else:
                chunks.append(DocChunk(doc_name=doc_name, chunk_id=chunk_id, text=buf))
                chunk_id += 1
                buf = para

    if buf:
        chunks.append(DocChunk(doc_name=doc_name, chunk_id=chunk_id, text=buf))

    return chunks


def load_and_chunk_txt(doc_dir: str | Path) -> List[DocChunk]:
    """Load all .txt docs and return a flat list of chunks."""
    docs = load_txt_documents(doc_dir)
    all_chunks: List[DocChunk] = []
    for doc_name, text in docs:
        all_chunks.extend(chunk_by_paragraph(doc_name, text))
    return all_chunks
