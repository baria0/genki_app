from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

from rag.utils import compute_sha256


@dataclass
class DocChunk:
    doc_name: str
    chunk_id: int
    text: str
    doc_hash: str


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def _load_pdf_pages(path: Path) -> List[Tuple[str, str]]:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Missing dependency: pypdf") from exc

    reader = PdfReader(str(path))
    pages: List[Tuple[str, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((f"{path.name}#page-{i}", text))
    return pages


def _load_docx(path: Path) -> str:
    try:
        import docx
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Missing dependency: python-docx") from exc

    doc = docx.Document(str(path))
    lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(lines).strip()


def _strip_html(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
    except Exception:
        # Fallback: remove obvious tags
        import re
        return re.sub(r"<[^>]+>", " ", html)
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator=" ")
    return " ".join(text.split())


def _load_html(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return _strip_html(raw).strip()


def load_documents(
    doc_dir: str | Path,
    extensions: Iterable[str] = (".txt", ".pdf", ".docx", ".html", ".htm"),
) -> List[Tuple[str, str]]:
    """Returns list of (doc_name, full_text) for supported files."""
    doc_dir = Path(doc_dir)
    if not doc_dir.exists():
        return []

    docs: List[Tuple[str, str]] = []
    allowed = {e.lower() for e in extensions}
    for p in sorted(doc_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in allowed:
            continue

        try:
            if p.suffix.lower() == ".txt":
                text = _load_txt(p)
                if text:
                    docs.append((p.name, text))
            elif p.suffix.lower() == ".pdf":
                docs.extend(_load_pdf_pages(p))
            elif p.suffix.lower() == ".docx":
                text = _load_docx(p)
                if text:
                    docs.append((p.name, text))
            elif p.suffix.lower() in {".html", ".htm"}:
                text = _load_html(p)
                if text:
                    docs.append((p.name, text))
        except Exception:
            # Skip problematic files without taking down the app
            continue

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
    Loads supported docs and chunks them with overlap.
    Adds SHA256 hash per document for traceability.
    """
    docs = load_documents(doc_dir)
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
