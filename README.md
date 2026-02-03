📘 Document-Grounded RAG Assistant (Local, Free, Reproducible)

This project implements a document-grounded Retrieval-Augmented Generation (RAG) application using a local Large Language Model (LLM).
The system is designed to answer questions strictly based on provided documents, prioritizing correctness, traceability, and safety over general conversational behavior.

The application is implemented as a Streamlit web app and uses local, free tools only (no paid APIs, no cloud inference).

🎯 Project Goal

The goal of this project is to build a minimal but realistic GenAI assistance component that demonstrates:

How LLMs can be integrated into engineering workflows

How hallucinations can be prevented via document grounding

How answers can remain explainable and auditable

How such a system could be extended toward collaborative or regulated environments (e.g., aerospace, manufacturing)

🧠 System Overview

The system follows a strict RAG pipeline:

User Question
     ↓
Document Retrieval (Embeddings + Vector Search)
     ↓
Context Injection (Retrieved Chunks)
     ↓
Local LLM (Ollama)
     ↓
Grounded Answer + Source References


The LLM is not allowed to use its general world knowledge.
If the required information is not present in the documents, the system responds with:

“Insufficient information in the provided documents.”

This behavior is intentional and by design.

🧩 Implemented Phases (What Has Been Done)
✅ Phase 1 — Streamlit User Interface

Set up a Streamlit web application

Text input for user questions

Interactive controls (sliders, expanders, buttons)

✅ Phase 2 — Document Loading & Chunking

Load documents from data/documents/ (TXT, PDF, DOCX, HTML)

Split documents into semantic chunks (paragraph-based)

Each chunk retains:

document name

chunk ID

chunk text

This prepares documents for retrieval without exceeding model context limits.

✅ Phase 3 — Classical Retrieval (TF-IDF) (conceptual step)

Implemented keyword-based retrieval to understand the retrieval pipeline

Later replaced by embedding-based retrieval (Phase 3.5)

✅ Phase 3.5 — Semantic Retrieval with Embeddings

Use SentenceTransformers to generate text embeddings

Store embeddings in a Chroma vector database

Perform semantic similarity search:

User question → embedding

Retrieve top-k most relevant document chunks

Vector store is persistent (data/vectorstore/)

This enables meaning-based retrieval instead of keyword matching.

Optional: Hybrid retrieval (embeddings + TF-IDF) for better recall.

✅ Phase 4 — Local LLM Integration (Ollama)

Integrated Ollama as a local LLM server (localhost:11434)

Uses open-source models (e.g. mistral, llama3)

No API keys, no cost, no data leaving the machine

The LLM:

receives only retrieved document chunks as context

is explicitly instructed not to guess

must refuse when documents are insufficient

🔒 Key Design Decisions
1. Document-Only Answers (Strict RAG)

The assistant depends only on the provided documents.

Why this matters:

Prevents hallucinations

Ensures traceability

Enables auditing and verification

Matches expectations in engineering and safety-critical domains

General conversational questions (e.g. “How are you?”) are intentionally rejected unless supported by documents.

🤝 Collaborative Brainstorming Features

- Multi-session scopes for separate projects and teams
- Multi-user login with roles and shared team history
- Idea Board with voting, tags, status, editing, and merging
- Idea clustering and conflict detection prompts
- Decision log and consensus summaries
- Private global notes per user (not tied to a session)
- Session export to Markdown and PDF
- Manual session archive and restore
- Hybrid retrieval across documents and group ideas (embeddings + TF-IDF)
- Facilitation mode for clarifying questions
- Conclusion mode with stronger evidence guardrails
- Streaming responses and strict citation enforcement
- Optional LangChain integration for non-stream calls
- Multi-format document support (TXT, PDF, DOCX, HTML)

2. Local & Free Tooling

Ollama for LLM inference (local)

Chroma for vector storage (local)

SentenceTransformers for embeddings

Streamlit for UI

This makes the system:

reproducible

privacy-preserving

suitable for academic work

independent of commercial APIs

📂 Project Structure
genai_app/
│
├── app.py                  # Main Streamlit application
│
├── data/
│   ├── documents/          # Input documents (TXT/PDF/DOCX/HTML)
│   └── vectorstore/        # Persistent Chroma embeddings
│
├── README.md               # Project documentation

▶️ How to Run the App
1. Install dependencies
pip install streamlit chromadb sentence-transformers requests

2. Install Ollama and pull a model
ollama pull mistral

3. Add documents

Place one or more files into:

data/documents/

4. Run the app
streamlit run app.py

5. Optional parsing deps (for PDF/DOCX/HTML)
pip install pypdf python-docx beautifulsoup4


Open the browser at:

http://localhost:8501

🧪 Example Behavior

Question (document-related):

What inspection is required after hydraulic pressure loss?

Answer:

According to the maintenance manual, the aircraft must undergo a visual inspection of hydraulic lines and connectors before further operation.

Sources:

maintenance_manual.txt (chunk 0)

Question (not document-related):

How are you?

Answer:

Insufficient information in the provided documents.

✔ This is correct and intended behavior.
