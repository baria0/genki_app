from __future__ import annotations
from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


def build_vectorstore(
    docs_dir: str = "data/documents",
    persist_dir: str = "data/vectorstore_lc",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    # 1) Load .txt files
    docs = []
    for p in Path(docs_dir).glob("*.txt"):
        docs.extend(TextLoader(str(p), encoding="utf-8").load())

    # 2) Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = splitter.split_documents(docs)

    # 3) Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    # 4) Vector DB
    vectordb = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    vectordb.persist()

    return vectordb


def load_vectorstore(
    persist_dir: str = "data/vectorstore_lc",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)
