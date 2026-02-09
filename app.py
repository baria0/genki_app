# app.py

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import importlib.util

import streamlit as st
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.utils import compute_sha256, setup_logging
from rag.loader import DocChunk, load_and_chunk_txt
from rag.store import ChromaEmbeddingStore
from rag.llm_ollama import (
    ollama_is_running,
    ask_ollama_with_context,
    stream_ollama_with_context,
    validate_citations,
)
from rag.langchain_bridge import ask_with_langchain
from rag.retriever import TfidfRetriever

from rag.db import (
    get_db,
    init_db,
    list_users,
    list_sessions,
    create_session,
    archive_session,
    restore_session,
    list_chats,
    create_chat,
    set_chat_title,
    add_message,
    get_messages,
    add_run,
    list_runs,
    add_idea,
    list_ideas,
    update_idea,
    add_idea_vote,
    add_decision,
    list_decisions,
    add_summary,
    list_summaries,
    add_private_note,
    list_private_notes,
    update_private_note,
)

logger = setup_logging()

st.set_page_config(page_title="Team RAG + Ollama", layout="centered")

# -----------------------------
# Constants
# -----------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "mistral"

MODERATOR_ROLES = {"Quality", "Engineering"}

ROLES = ["Engineering", "Quality", "Maintenance", "Manufacturing"]

ROLE_TO_COLLECTION = {
    "Engineering": "docs_engineering",
    "Quality": "docs_quality",
    "Maintenance": "docs_maintenance",
    "Manufacturing": "docs_manufacturing",
}

BRAND_DIR = Path("data/branding")
LOGO_PRIMARY = BRAND_DIR / "logo_primary.png"
LOGO_MARK = BRAND_DIR / "logo_mark.png"

# -----------------------------
# DB init (shared across sessions)
# -----------------------------
conn = get_db("data/app.db")
init_db(conn)

# -----------------------------
# Streamlit session routing
# -----------------------------
if "page" not in st.session_state:
    st.session_state.page = "login"

if "user" not in st.session_state:
    st.session_state.user = None  # dict: {username, role}

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None

if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None

if "prev_session_id" not in st.session_state:
    st.session_state.prev_session_id = None

if "facilitation_mode" not in st.session_state:
    st.session_state.facilitation_mode = False

if "conclusion_mode" not in st.session_state:
    st.session_state.conclusion_mode = False


@st.cache_resource
def get_store(collection_name: str) -> ChromaEmbeddingStore:
    return ChromaEmbeddingStore(
        persist_dir="data/vectorstore",
        collection_name=collection_name,
        model_name=EMBED_MODEL_NAME,
    )


def ensure_active_chat(session_id: str) -> str:
    if st.session_state.active_chat_id:
        return st.session_state.active_chat_id
    # create a chat if missing
    chat_id = create_chat(conn, session_id=session_id, title="General")
    st.session_state.active_chat_id = chat_id
    return chat_id


def _missing_optional_deps() -> List[str]:
    missing = []
    if importlib.util.find_spec("pypdf") is None:
        missing.append("pypdf (PDF support)")
    if importlib.util.find_spec("docx") is None:
        missing.append("python-docx (DOCX support)")
    if importlib.util.find_spec("bs4") is None:
        missing.append("beautifulsoup4 (HTML support)")
    return missing


def _save_uploads(files: List[st.runtime.uploaded_file_manager.UploadedFile], dest_dir: Path, overwrite: bool) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for f in files:
        filename = f.name
        target = dest_dir / filename
        if target.exists() and not overwrite:
            stem = target.stem
            suffix = target.suffix
            i = 1
            while True:
                candidate = dest_dir / f"{stem}_{i}{suffix}"
                if not candidate.exists():
                    target = candidate
                    break
                i += 1
        target.write_bytes(f.getbuffer())
        saved += 1
    return saved


@st.cache_data(show_spinner=False)
def get_chunks(doc_dir: str, max_chars: int, overlap_chars: int) -> List[DocChunk]:
    return load_and_chunk_txt(doc_dir, max_chars=max_chars, overlap_chars=overlap_chars)


@st.cache_resource
def get_tfidf_retriever(chunks: Tuple[DocChunk, ...]) -> TfidfRetriever:
    return TfidfRetriever(list(chunks))


def _hybrid_merge(
    dense: List[Tuple[str, int, float, str]],
    sparse: List[Tuple[str, int, float, str]],
    weight_dense: float,
    top_k: int,
) -> List[Tuple[str, int, float, str]]:
    def normalize(scores: List[float]) -> List[float]:
        if not scores:
            return []
        min_s = min(scores)
        max_s = max(scores)
        if max_s == min_s:
            return [1.0 for _ in scores]
        return [(s - min_s) / (max_s - min_s) for s in scores]

    dense_scores = normalize([d[2] for d in dense])
    sparse_scores = normalize([s[2] for s in sparse])

    combined: Dict[Tuple[str, int], Dict[str, float | str]] = {}
    for (doc_name, chunk_id, score, text), norm_s in zip(dense, dense_scores):
        combined[(doc_name, chunk_id)] = {
            "doc_name": doc_name,
            "chunk_id": chunk_id,
            "score": weight_dense * norm_s,
            "text": text,
        }
    for (doc_name, chunk_id, score, text), norm_s in zip(sparse, sparse_scores):
        key = (doc_name, chunk_id)
        if key not in combined:
            combined[key] = {
                "doc_name": doc_name,
                "chunk_id": chunk_id,
                "score": (1.0 - weight_dense) * norm_s,
                "text": text,
            }
        else:
            combined[key]["score"] = float(combined[key]["score"]) + (1.0 - weight_dense) * norm_s

    ranked = sorted(combined.values(), key=lambda x: float(x["score"]), reverse=True)
    return [
        (str(r["doc_name"]), int(r["chunk_id"]), float(r["score"]), str(r["text"]))
        for r in ranked[:top_k]
    ]


def _ideas_to_chunks(ideas: List[Dict[str, str]]) -> List[DocChunk]:
    chunks: List[DocChunk] = []
    for i, idea in enumerate(ideas):
        text = str(idea.get("content", "")).strip()
        if not text:
            continue
        doc_hash = compute_sha256(text)
        chunks.append(
            DocChunk(
                doc_name=f"idea_{idea['id']}",
                chunk_id=i,
                text=text,
                doc_hash=doc_hash,
            )
        )
    return chunks


def _idea_contexts(ideas: List[Dict[str, str]], question: str, top_k: int) -> List[Dict[str, str]]:
    if not ideas:
        return []
    idea_chunks = _ideas_to_chunks(ideas)
    if not idea_chunks:
        return []
    retriever = TfidfRetriever(idea_chunks)
    hits = retriever.search(question, top_k=top_k)
    contexts: List[Dict[str, str]] = []
    for h in hits:
        idea_id = int(h.doc_name.replace("idea_", "")) if "idea_" in h.doc_name else -1
        idea = next((i for i in ideas if int(i["id"]) == idea_id), None)
        if not idea:
            continue
        label = (
            f"IDEA {idea_id} by {idea['author']} ({idea['author_role']}) "
            f"[{idea['status']}] score {h.score:.3f}"
        )
        contexts.append({"source": label, "text": idea["content"]})
    return contexts


def _cluster_ideas(ideas: List[Dict[str, str]], k: int) -> List[Dict[str, str]]:
    texts = [i["content"] for i in ideas if i.get("content")]
    if not texts or k <= 1:
        return []
    k = min(k, len(texts))
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    mat = vectorizer.fit_transform(texts)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(mat)

    clusters: Dict[int, List[int]] = {}
    for idx, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(idx)

    terms = vectorizer.get_feature_names_out()
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]

    out: List[Dict[str, str]] = []
    for cluster_id, indices in clusters.items():
        top_terms = [terms[i] for i in order_centroids[cluster_id][:5]]
        cluster_ideas = [ideas[i] for i in indices]
        out.append(
            {
                "cluster_id": cluster_id,
                "top_terms": ", ".join(top_terms),
                "ideas": cluster_ideas,
            }
        )
    return out


def _detect_conflicts(ideas: List[Dict[str, str]]) -> List[Dict[str, str]]:
    texts = [i["content"] for i in ideas if i.get("content")]
    if len(texts) < 2:
        return []

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    mat = vectorizer.fit_transform(texts)
    sims = cosine_similarity(mat)

    neg_terms = {"not", "no", "never", "without", "cannot", "can't", "won't", "isn't"}
    conflicts: List[Dict[str, str]] = []

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sim = float(sims[i, j])
            if sim < 0.45:
                continue
            a = texts[i].lower()
            b = texts[j].lower()
            a_neg = any(t in a for t in neg_terms)
            b_neg = any(t in b for t in neg_terms)
            if a_neg != b_neg:
                conflicts.append(
                    {
                        "idea_a": ideas[i],
                        "idea_b": ideas[j],
                        "similarity": sim,
                    }
                )
    return conflicts


def inject_corporate_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

        :root {
            --brand-navy: #0F1B2D;
            --brand-steel: #22324C;
            --brand-accent: #2E6BD3;
            --brand-slate: #5C6B80;
            --brand-bg: #F6F8FB;
            --brand-card: #FFFFFF;
        }

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif;
        }

        .stApp {
            background: linear-gradient(180deg, #F9FBFE 0%, var(--brand-bg) 100%);
        }

        .brand-header {
            background: var(--brand-card);
            border: 1px solid #E5EAF2;
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 12px;
            box-shadow: 0 6px 16px rgba(15, 27, 45, 0.06);
        }

        .brand-title {
            font-size: 26px;
            font-weight: 600;
            color: var(--brand-navy);
            margin: 0;
        }

        .brand-subtitle {
            font-size: 14px;
            color: var(--brand-slate);
            margin: 4px 0 0 0;
        }

        .stTabs [data-baseweb="tab"] {
            font-weight: 500;
            color: var(--brand-steel);
        }

        .stButton > button {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header(title: str, subtitle: str) -> None:
    logo_col, text_col, mark_col = st.columns([1, 4, 1])
    with logo_col:
        if LOGO_PRIMARY.exists():
            st.image(str(LOGO_PRIMARY), use_container_width=True)
        else:
            st.write(" ")
    with text_col:
        st.markdown(
            f"""
            <div class="brand-header">
                <div class="brand-title">{title}</div>
                <div class="brand-subtitle">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mark_col:
        if LOGO_MARK.exists():
            st.image(str(LOGO_MARK), use_container_width=True)
        else:
            st.write(" ")


def render_session_selector(username: str) -> None:
    show_archived = st.checkbox("Show archived sessions", value=False)
    sessions = list_sessions(conn, include_archived=show_archived)
    if not sessions:
        session_id = create_session(conn, title="General", created_by=username)
        sessions = list_sessions(conn)
        st.session_state.active_session_id = session_id

    session_labels = [
        f"{s.title} — {s.created_at[:10]} — {s.session_id[:8]}{' (archived)' if s.archived else ''}"
        for s in sessions
    ]
    label_to_session = {lab: s.session_id for lab, s in zip(session_labels, sessions)}

    if st.session_state.active_session_id not in label_to_session.values():
        st.session_state.active_session_id = sessions[0].session_id

    st.subheader("Session")
    col_s1, col_s2 = st.columns([3, 1])
    with col_s1:
        active_idx = session_labels.index(
            next(l for l, sid in label_to_session.items() if sid == st.session_state.active_session_id)
        )
        selected_session_label = st.selectbox("Select session", session_labels, index=active_idx)
        st.session_state.active_session_id = label_to_session[selected_session_label]
    with col_s2:
        new_session_title = st.text_input("New session title", value="New Session")
        if st.button("Create session"):
            new_id = create_session(conn, title=new_session_title.strip() or "New Session", created_by=username)
            st.session_state.active_session_id = new_id
            st.session_state.active_chat_id = None
            st.rerun()
        if st.button("Archive session"):
            archive_session(conn, session_id=st.session_state.active_session_id)
            st.session_state.active_session_id = None
            st.session_state.active_chat_id = None
            st.rerun()
        if show_archived and st.button("Restore session"):
            restore_session(conn, session_id=st.session_state.active_session_id)
            st.rerun()

    if st.session_state.prev_session_id != st.session_state.active_session_id:
        st.session_state.active_chat_id = None
        st.session_state.prev_session_id = st.session_state.active_session_id


def render_knowledge_base() -> List[DocChunk]:
    st.subheader("Knowledge Base")
    missing_deps = _missing_optional_deps()
    if missing_deps:
        st.warning(
            "Optional document parsers missing: "
            + ", ".join(missing_deps)
            + ". Uploads for those formats will be skipped. "
            + "Install with: `pip install pypdf python-docx beautifulsoup4`"
        )

    upload_files = st.file_uploader(
        "Upload documents",
        type=["txt", "pdf", "docx", "html", "htm"],
        accept_multiple_files=True,
    )
    overwrite = st.checkbox("Overwrite existing files", value=False)
    if st.button("Save uploads"):
        if not upload_files:
            st.info("No files selected.")
        else:
            saved = _save_uploads(upload_files, Path("data/documents"), overwrite)
            st.success(f"Saved {saved} file(s).")
            get_chunks.clear()
            get_tfidf_retriever.clear()

    st.divider()
    st.subheader("Indexing")
    max_chars = st.slider("Chunk size (chars)", min_value=300, max_value=2000, value=800, step=100)
    overlap_chars = st.slider("Chunk overlap (chars)", min_value=0, max_value=400, value=100, step=20)

    chunks = get_chunks("data/documents", max_chars=max_chars, overlap_chars=overlap_chars)
    if not chunks:
        st.warning("No supported documents found in `data/documents/`.")
    else:
        st.write(f"Documents loaded: {len(set(c.doc_name for c in chunks))}")
        st.write(f"Chunks: {len(chunks)}")

    st.write("Ollama status:")
    if ollama_is_running():
        st.success("Ollama server detected (localhost:11434).")
    else:
        st.error("Ollama not reachable. Start with: `ollama serve`")

    st.write("Index / Update vector stores (one collection per role):")
    if st.button("Index / Update (ALL roles)"):
        if not chunks:
            st.error("No documents to index.")
        else:
            for r in ROLES:
                col_name = ROLE_TO_COLLECTION[r]
                store = get_store(col_name)
                store.upsert_chunks(chunks)
                store.sync_deletions(chunks)
            st.success("Indexed/updated all role collections.")

    return chunks


def render_messages(active_chat_id: str) -> None:
    msgs = get_messages(conn, active_chat_id)
    for m in msgs:
        if m["msg_type"] == "user":
            with st.chat_message("user"):
                st.markdown(f"**{m['author']} ({m['author_role']})**")
                st.write(m["content"])
        else:
            with st.chat_message("assistant"):
                st.write(m["content"])
                if m.get("meta") and isinstance(m["meta"], dict) and m["meta"].get("sources"):
                    with st.expander("Sources used", expanded=False):
                        for s in m["meta"]["sources"]:
                            st.markdown(f"- {s.get('source')}")


def render_advanced_settings() -> Dict[str, object]:
    with st.expander("Advanced Settings", expanded=False):
        ollama_model = st.text_input("Ollama model", value=DEFAULT_OLLAMA_MODEL)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        top_k = st.slider("Top K", 1, 10, 3, 1)
        retrieval_mode = st.selectbox(
            "Retrieval mode",
            ["Semantic (embeddings)", "Hybrid (embeddings + TF-IDF)"],
            index=1,
        )
        hybrid_weight = st.slider("Hybrid weight (embeddings)", 0.0, 1.0, 0.7, 0.05)
        include_ideas = st.checkbox("Include ideas in retrieval", value=True)
        idea_top_k = st.slider("Idea Top K", 1, 10, 5, 1)
        stream_response = st.checkbox("Stream response", value=True)
        use_langchain = st.checkbox("Use LangChain (non-stream)", value=False)
        facilitation_mode = st.checkbox("Facilitation mode", value=st.session_state.facilitation_mode)
        conclusion_mode = st.checkbox("Conclusion mode", value=st.session_state.conclusion_mode)

        st.session_state.facilitation_mode = facilitation_mode
        st.session_state.conclusion_mode = conclusion_mode

    return {
        "ollama_model": ollama_model,
        "temperature": temperature,
        "top_k": top_k,
        "retrieval_mode": retrieval_mode,
        "hybrid_weight": hybrid_weight,
        "include_ideas": include_ideas,
        "idea_top_k": idea_top_k,
        "stream_response": stream_response,
        "use_langchain": use_langchain,
        "facilitation_mode": facilitation_mode,
        "conclusion_mode": conclusion_mode,
    }


def handle_question(
    question: str,
    username: str,
    role: str,
    active_chat_id: str,
    chunks: List[DocChunk],
    settings: Dict[str, object],
) -> None:
    add_message(
        conn=conn,
        chat_id=active_chat_id,
        author=username,
        author_role=role,
        msg_type="user",
        content=question,
    )

    chats_now = list_chats(conn, session_id=st.session_state.active_session_id)
    current_chat = next((c for c in chats_now if c.chat_id == active_chat_id), None)
    if current_chat and current_chat.title == "New Chat":
        title = question.strip()[:40]
        set_chat_title(conn, active_chat_id, title)

    collection_name = ROLE_TO_COLLECTION.get(role, "docs_general")
    store = get_store(collection_name)

    if store.count() == 0:
        ideas = list_ideas(conn, session_id=st.session_state.active_session_id)
        if not ideas:
            answer_text = (
                "Vector store is empty for your role and no ideas were found. "
                "Open 'Knowledge Base & Settings' and run indexing."
            )
            add_message(
                conn=conn,
                chat_id=active_chat_id,
                author="assistant",
                author_role="system",
                msg_type="assistant",
                content=answer_text,
            )
            st.rerun()

    ideas = list_ideas(conn, session_id=st.session_state.active_session_id)
    retrieved = store.search(question, top_k=int(settings["top_k"]))

    dense_hits: List[Tuple[str, int, float, str]] = [
        (r.doc_name, r.chunk_id, r.score, r.text) for r in retrieved
    ]

    if str(settings["retrieval_mode"]).startswith("Hybrid"):
        if not chunks:
            sparse_hits = []
        else:
            tfidf = get_tfidf_retriever(tuple(chunks))
            sparse = tfidf.search(question, top_k=int(settings["top_k"]))
            sparse_hits = [
                (s.doc_name, s.chunk_id, s.score, s.text) for s in sparse
            ]
        merged = _hybrid_merge(dense_hits, sparse_hits, float(settings["hybrid_weight"]), int(settings["top_k"]))
        contexts = [
            {
                "source": f"{doc_name} (chunk {chunk_id}, score {score:.3f})",
                "text": text,
            }
            for doc_name, chunk_id, score, text in merged
        ]
    else:
        contexts = [
            {
                "source": f"{r.doc_name} (chunk {r.chunk_id}, score {r.score:.3f})",
                "text": r.text,
            }
            for r in retrieved
        ]

    idea_contexts: List[Dict[str, str]] = []
    if settings["include_ideas"]:
        idea_contexts = _idea_contexts(ideas, question, top_k=int(settings["idea_top_k"]))
        contexts = contexts + idea_contexts

    if not contexts:
        answer_text = "Insufficient information in the provided documents."
        add_message(
            conn=conn,
            chat_id=active_chat_id,
            author="assistant",
            author_role="system",
            msg_type="assistant",
            content=answer_text,
        )
        st.rerun()

    if not ollama_is_running():
        answer_text = "Ollama is not running. Start with: `ollama serve`."
        add_message(
            conn=conn,
            chat_id=active_chat_id,
            author="assistant",
            author_role="system",
            msg_type="assistant",
            content=answer_text,
        )
        st.rerun()

    try:
        extra_rules = None
        if settings["conclusion_mode"]:
            if not contexts or (settings["include_ideas"] and not idea_contexts):
                answer_text = "Insufficient information in the provided documents."
                add_message(
                    conn=conn,
                    chat_id=active_chat_id,
                    author="assistant",
                    author_role="system",
                    msg_type="assistant",
                    content=answer_text,
                )
                st.rerun()
            extra_rules = (
                "Conclusion mode: only produce a conclusion if supported by multiple evidence blocks. "
                "If evidence is weak or single-sourced, respond with insufficiency."
            )

        if settings["stream_response"]:
            if settings["use_langchain"]:
                st.info("LangChain mode is non-streaming. Turn off streaming to use it.")
                settings["stream_response"] = False
            if settings["stream_response"]:
                stream_iter, cleanup = stream_ollama_with_context(
                    question=question,
                    contexts=contexts,
                    model=str(settings["ollama_model"]),
                    temperature=float(settings["temperature"]),
                    mode="facilitate" if settings["facilitation_mode"] else "answer",
                    extra_rules=extra_rules,
                )
                with st.chat_message("assistant"):
                    output = st.write_stream(stream_iter)
                cleanup()
                if isinstance(output, list):
                    answer_text = "".join(str(x) for x in output).strip()
                else:
                    answer_text = (output or "").strip()
                if not answer_text or not validate_citations(
                    answer_text, allow_questions=bool(settings["facilitation_mode"])
                ):
                    answer_text = "Insufficient information in the provided documents."

        if not settings["stream_response"]:
            if settings["use_langchain"]:
                answer_text = ask_with_langchain(
                    question=question,
                    contexts=contexts,
                    model=str(settings["ollama_model"]),
                    temperature=float(settings["temperature"]),
                    mode="facilitate" if settings["facilitation_mode"] else "answer",
                    extra_rules=extra_rules,
                )
            else:
                answer_text = ask_ollama_with_context(
                    question=question,
                    contexts=contexts,
                    model=str(settings["ollama_model"]),
                    temperature=float(settings["temperature"]),
                    mode="facilitate" if settings["facilitation_mode"] else "answer",
                    extra_rules=extra_rules,
                )
    except Exception as e:
        logger.exception("Ollama call failed")
        answer_text = f"LLM error: {e}"

    add_message(
        conn=conn,
        chat_id=active_chat_id,
        author="assistant",
        author_role="system",
        msg_type="assistant",
        content=answer_text,
        meta={"sources": [{"source": c["source"]} for c in contexts]},
    )

    add_run(
        conn=conn,
        chat_id=active_chat_id,
        author=username,
        author_role=role,
        question=question,
        answer=answer_text,
        sources=[{"source": c["source"], "text_preview": c["text"][:200]} for c in contexts],
        model=str(settings["ollama_model"]),
        top_k=int(settings["top_k"]),
        temperature=float(settings["temperature"]),
    )

    st.rerun()


def render_chat_tab(username: str, role: str) -> None:
    session_id = st.session_state.get("active_session_id")
    if not session_id:
        st.info("Create or select a session to start chatting.")
        return

    chats = list_chats(conn, session_id=session_id)
    if not chats:
        st.session_state.active_chat_id = create_chat(conn, session_id=session_id, title="General")
        chats = list_chats(conn, session_id=session_id)

    if not chats:
        st.warning("No chats available yet. Try creating a new chat.")
        return

    chat_labels: List[str] = []
    label_to_id: Dict[str, str] = {}
    chat_ids = {c.chat_id for c in chats}
    for c in chats:
        label = f"{c.title} — {c.created_at[:10]} — {c.chat_id[:8]}"
        chat_labels.append(label)
        label_to_id[label] = c.chat_id

    active_chat_id = st.session_state.active_chat_id
    if not active_chat_id or active_chat_id not in chat_ids:
        active_chat_id = chats[0].chat_id
        st.session_state.active_chat_id = active_chat_id

    active_label_idx = 0
    for i, lab in enumerate(chat_labels):
        if label_to_id.get(lab) == active_chat_id:
            active_label_idx = i
            break

    col_a, col_b, col_c = st.columns([3, 1, 1])
    with col_a:
        selected_label = st.selectbox(
            "Select chat",
            chat_labels,
            index=active_label_idx if chat_labels else 0,
        )
        selected_chat_id = label_to_id.get(selected_label)
        if selected_chat_id:
            st.session_state.active_chat_id = selected_chat_id

    with col_b:
        if st.button("New Chat"):
            new_id = create_chat(conn, session_id=session_id, title="New Chat")
            st.session_state.active_chat_id = new_id
            st.rerun()

    with col_c:
        if st.button("Logout"):
            st.session_state.user = None
            st.session_state.page = "login"
            st.rerun()

    st.divider()
    with st.expander("Knowledge Base & Settings", expanded=False):
        chunks = render_knowledge_base()

    active_chat_id = ensure_active_chat(st.session_state.active_session_id)
    render_messages(active_chat_id)

    settings = render_advanced_settings()
    question = st.chat_input("Ask a question...")
    if question:
        handle_question(question, username, role, active_chat_id, chunks, settings)


def render_ideas_tab(username: str, role: str) -> None:
    st.subheader("Idea Board")
    ideas = list_ideas(conn, session_id=st.session_state.active_session_id)

    st.markdown("**Add Idea**")
    new_idea = st.text_area("Idea", height=120, key="new_idea_text")
    new_tags = st.text_input("Tags (comma-separated)", key="new_idea_tags")
    new_status = st.selectbox("Status", ["open", "accepted", "rejected", "needs_followup"], index=0)
    if st.button("Add idea"):
        if not new_idea.strip():
            st.info("Add an idea before submitting.")
        else:
            tags = [t.strip() for t in new_tags.split(",") if t.strip()]
            add_idea(
                conn=conn,
                session_id=st.session_state.active_session_id,
                author=username,
                author_role=role,
                content=new_idea.strip(),
                tags=tags,
                status=new_status,
            )
            st.success("Idea added.")
            st.rerun()

    st.divider()
    st.markdown("**Ideas**")
    if not ideas:
        st.info("No ideas yet for this session.")
    else:
        for idea in ideas:
            with st.expander(
                f"#{idea['id']} • {idea['author']} ({idea['author_role']}) • "
                f"{idea['status']} • score {idea['score']}",
                expanded=False,
            ):
                st.write(idea["content"])
                st.caption(
                    f"Created: {idea['created_at'][:19]} | "
                    f"Updated: {idea['updated_at'][:19]}"
                )
                st.markdown("**Edit**")
                edit_content = st.text_area(
                    "Content",
                    value=idea["content"],
                    key=f"edit_content_{idea['id']}",
                    height=100,
                )
                edit_tags = st.text_input(
                    "Tags",
                    value=", ".join(idea["tags"]),
                    key=f"edit_tags_{idea['id']}",
                )
                edit_status = st.selectbox(
                    "Status",
                    ["open", "accepted", "rejected", "needs_followup"],
                    index=["open", "accepted", "rejected", "needs_followup"].index(idea["status"]),
                    key=f"edit_status_{idea['id']}",
                )
                can_edit = idea["author"] == username
                can_moderate = (role in MODERATOR_ROLES) or can_edit
                if not can_edit:
                    st.info("You can edit only your own ideas. Status changes require moderator or owner.")
                if st.button("Update idea", key=f"update_{idea['id']}", disabled=not can_edit):
                    tags = [t.strip() for t in edit_tags.split(",") if t.strip()]
                    update_idea(conn, idea_id=int(idea["id"]), content=edit_content, tags=tags)
                    st.success("Idea updated.")
                    st.rerun()
                if st.button("Update status", key=f"status_{idea['id']}", disabled=not can_moderate):
                    update_idea(conn, idea_id=int(idea["id"]), status=edit_status)
                    st.success("Status updated.")
                    st.rerun()

                st.markdown("**Vote**")
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    if st.button("Upvote", key=f"up_{idea['id']}"):
                        add_idea_vote(conn, idea_id=int(idea["id"]), voter=username, value=1)
                        st.rerun()
                with col_v2:
                    if st.button("Downvote", key=f"down_{idea['id']}"):
                        add_idea_vote(conn, idea_id=int(idea["id"]), voter=username, value=-1)
                        st.rerun()

    st.divider()
    st.markdown("**Merge Ideas**")
    if ideas:
        idea_options = [f"#{i['id']} • {i['content'][:60]}" for i in ideas]
        selected = st.multiselect("Ideas to merge", idea_options)
        merged_text = st.text_area("Merged idea text", height=100, key="merged_text")
        if st.button("Create merged idea"):
            if not selected or not merged_text.strip():
                st.info("Select ideas and provide merged text.")
            else:
                selected_ids = [int(s.split("•")[0].replace("#", "").strip()) for s in selected]
                add_idea(
                    conn=conn,
                    session_id=st.session_state.active_session_id,
                    author=username,
                    author_role=role,
                    content=merged_text.strip(),
                    tags=[],
                    status="open",
                    merged_from=selected_ids,
                )
                st.success("Merged idea created.")
                st.rerun()

    st.divider()
    st.markdown("**Idea Clusters**")
    if ideas:
        if len(ideas) < 2:
            st.info("Add at least two ideas to enable clustering.")
        else:
            cluster_k = st.slider("Number of clusters", 2, min(6, len(ideas)), 2, 1)
            clusters = _cluster_ideas(ideas, cluster_k)
            if not clusters:
                st.info("Not enough ideas to cluster.")
            else:
                for c in clusters:
                    with st.expander(f"Cluster {c['cluster_id']} • {c['top_terms']}"):
                        for i in c["ideas"]:
                            st.write(f"#{i['id']} • {i['content']}")

    st.divider()
    st.markdown("**Potential Conflicts**")
    conflicts = _detect_conflicts(ideas)
    if not conflicts:
        st.info("No likely conflicts detected.")
    else:
        for idx, conflict in enumerate(conflicts[:10]):
            idea_a = conflict["idea_a"]
            idea_b = conflict["idea_b"]
            st.write(
                f"#{idea_a['id']} vs #{idea_b['id']} | similarity {conflict['similarity']:.2f}"
            )
            st.write(f"A: {idea_a['content']}")
            st.write(f"B: {idea_b['content']}")
            if st.button("Ask to resolve", key=f"resolve_{idx}"):
                active_chat_id = ensure_active_chat(st.session_state.active_session_id)
                add_message(
                    conn=conn,
                    chat_id=active_chat_id,
                    author="assistant",
                    author_role="system",
                    msg_type="assistant",
                    content=(
                        "Potential conflict detected between two ideas. "
                        f"Please clarify or reconcile them:\n"
                        f"- Idea #{idea_a['id']}: {idea_a['content']}\n"
                        f"- Idea #{idea_b['id']}: {idea_b['content']}"
                    ),
                )
                st.rerun()


def render_decisions_tab(username: str, role: str) -> None:
    st.subheader("Decisions & Summaries")
    collection_name = ROLE_TO_COLLECTION.get(role, "docs_general")
    store = get_store(collection_name)
    st.markdown("**Add Decision**")
    decision_summary = st.text_area("Decision summary", height=80, key="decision_summary")
    decision_rationale = st.text_area("Rationale", height=80, key="decision_rationale")
    decision_status = st.selectbox("Decision status", ["proposed", "accepted", "rejected"], index=0)
    if st.button("Add decision"):
        if not decision_summary.strip():
            st.info("Add a decision summary first.")
        else:
            add_decision(
                conn=conn,
                session_id=st.session_state.active_session_id,
                author=username,
                summary=decision_summary.strip(),
                rationale=decision_rationale.strip(),
                status=decision_status,
            )
            st.success("Decision added.")
            st.rerun()

    st.divider()
    st.markdown("**Consensus Summary**")
    if st.button("Generate consensus summary"):
        ideas = list_ideas(conn, session_id=st.session_state.active_session_id)
        summary_question = (
            "Provide a consensus summary of the team's ideas. "
            "Include agreements, disagreements, and next steps."
        )
        idea_contexts = _idea_contexts(ideas, summary_question, top_k=8)
        doc_contexts = store.search(summary_question, top_k=5)
        contexts = idea_contexts + [
            {
                "source": f"{r.doc_name} (chunk {r.chunk_id}, score {r.score:.3f})",
                "text": r.text,
            }
            for r in doc_contexts
        ]
        if not contexts:
            st.info("Not enough evidence to generate a summary.")
        else:
            try:
                summary_text = ask_ollama_with_context(
                    question=summary_question,
                    contexts=contexts,
                    model=DEFAULT_OLLAMA_MODEL,
                    temperature=0.2,
                )
            except Exception as e:
                summary_text = f"LLM error: {e}"
            add_summary(
                conn=conn,
                session_id=st.session_state.active_session_id,
                author=username,
                content=summary_text,
                summary_type="consensus",
            )
            st.success("Summary generated.")
            st.rerun()

    st.divider()
    st.markdown("**Decision Log**")
    decisions = list_decisions(conn, session_id=st.session_state.active_session_id)
    if not decisions:
        st.info("No decisions yet.")
    else:
        for d in decisions:
            with st.expander(
                f"{d['created_at'][:19]} • {d['status']} • {d['summary'][:60]}",
                expanded=False,
            ):
                st.write(d["summary"])
                if d["rationale"]:
                    st.write(d["rationale"])

    st.divider()
    st.markdown("**Summaries**")
    summaries = list_summaries(conn, session_id=st.session_state.active_session_id)
    if not summaries:
        st.info("No summaries yet.")
    else:
        for s in summaries:
            with st.expander(f"{s['created_at'][:19]} • {s['summary_type']}"):
                st.write(s["content"])

    st.divider()
    st.markdown("**Export Session**")
    export_title = st.text_input("Report title", value="Brainstorming Session Report")
    if st.button("Generate export"):
        session_id = st.session_state.active_session_id
        session = next((s for s in list_sessions(conn, include_archived=True) if s.session_id == session_id), None)
        ideas = list_ideas(conn, session_id=session_id)
        decisions = list_decisions(conn, session_id=session_id)
        summaries = list_summaries(conn, session_id=session_id)
        messages = get_messages(conn, chat_id=ensure_active_chat(session_id))

        md_lines = [
            f"# {export_title}",
            "",
            f"Session: {session.title if session else session_id}",
            f"Created: {session.created_at if session else 'unknown'}",
            "",
            "## Ideas",
        ]
        for i in ideas:
            md_lines.append(f"- #{i['id']} ({i['status']}) [{i['author']}]: {i['content']}")
        if not ideas:
            md_lines.append("- None")

        md_lines.append("")
        md_lines.append("## Decisions")
        for d in decisions:
            md_lines.append(f"- {d['status']} [{d['author']}]: {d['summary']}")
            if d["rationale"]:
                md_lines.append(f"  - Rationale: {d['rationale']}")
        if not decisions:
            md_lines.append("- None")

        md_lines.append("")
        md_lines.append("## Summaries")
        for s in summaries:
            md_lines.append(f"- {s['summary_type']} [{s['author']}]: {s['content']}")
        if not summaries:
            md_lines.append("- None")

        md_lines.append("")
        md_lines.append("## Chat Log")
        for m in messages:
            md_lines.append(f"- {m['ts'][:19]} {m['author']} ({m['author_role']}): {m['content']}")
        if not messages:
            md_lines.append("- None")

        md_report = "\n".join(md_lines)
        st.download_button(
            "Download Markdown",
            data=md_report.encode("utf-8"),
            file_name="session_report.md",
            mime="text/markdown",
        )

        try:
            from reportlab.lib.pagesizes import LETTER
            from reportlab.pdfgen import canvas
            from io import BytesIO

            buffer = BytesIO()
            c = canvas.Canvas(buffer, pagesize=LETTER)
            width, height = LETTER
            y = height - 50
            for line in md_lines:
                c.drawString(50, y, line[:120])
                y -= 14
                if y < 50:
                    c.showPage()
                    y = height - 50
            c.save()
            pdf_bytes = buffer.getvalue()
            st.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name="session_report.pdf",
                mime="application/pdf",
            )
        except Exception as e:
            st.warning(f"PDF export unavailable: {e}")


def render_history_tab() -> None:
    st.subheader("Team History (shared across users)")
    st.write("All sessions/users share this history because it is stored in SQLite.")

    runs = list_runs(conn, limit=200)
    if not runs:
        st.info("No history yet.")
    else:
        for r in runs[:50]:
            with st.expander(
                f"{r['ts'][:19]} — {r['author']} ({r['author_role']}) — {r['question'][:60]}",
                expanded=False,
            ):
                st.markdown(f"**Chat ID:** `{r['chat_id']}`")
                st.markdown(f"**Model:** `{r['model']}` | **top_k:** {r['top_k']} | **temp:** {r['temperature']}")
                st.markdown("**Question**")
                st.write(r["question"])
                st.markdown("**Answer**")
                st.write(r["answer"])
                st.markdown("**Sources**")
                for s in r["sources"]:
                    st.markdown(f"- {s.get('source')}")


def render_notes_tab(username: str) -> None:
    st.subheader("Private Notes (Global)")
    st.caption("Only you can see these notes. They are not tied to any session.")
    new_note = st.text_area("New note", height=100, key="new_private_note")
    if st.button("Add note"):
        if not new_note.strip():
            st.info("Add a note before saving.")
        else:
            add_private_note(conn, author=username, content=new_note.strip())
            st.success("Note saved.")
            st.rerun()

    st.divider()
    notes = list_private_notes(conn, author=username)
    if not notes:
        st.info("No notes yet.")
    else:
        for n in notes:
            with st.expander(f"{n['created_at'][:19]} • Note #{n['id']}"):
                edit_note = st.text_area(
                    "Content",
                    value=n["content"],
                    key=f"note_{n['id']}",
                    height=100,
                )
                if st.button("Update note", key=f"note_update_{n['id']}"):
                    update_private_note(conn, note_id=int(n["id"]), content=edit_note.strip())
                    st.success("Note updated.")
                    st.rerun()

def render_login_page():
    inject_corporate_styles()
    render_brand_header(
        "Team GenAI Portal",
        "Secure, document-grounded brainstorming with shared context",
    )
    st.title("Team GenAI Portal")
    st.write("Select your identity to continue.")

    users = list_users(conn)
    if not users:
        st.error("No users found in DB.")
        st.stop()

    # Build label list like: "Alice (Quality)"
    labels = [f"{u['username']} ({u['role']})" for u in users]
    label_to_user = {f"{u['username']} ({u['role']})": u for u in users}

    selected_label = st.selectbox("User", labels, index=0)
    selected_user = label_to_user[selected_label]

    # Role is fixed per user (as requested)
    st.text_input("Role", value=selected_user["role"], disabled=True)

    if st.button("Continue", type="primary"):
        st.session_state.user = {
            "username": selected_user["username"],
            "role": selected_user["role"],
        }

        sessions = list_sessions(conn)
        if sessions:
            st.session_state.active_session_id = sessions[0].session_id
        else:
            st.session_state.active_session_id = create_session(
                conn, title="General", created_by=selected_user["username"]
            )

        # Always start a fresh chat after login
        new_chat_id = create_chat(conn, session_id=st.session_state.active_session_id, title="New Chat")
        st.session_state.active_chat_id = new_chat_id

        st.session_state.page = "chat"
        st.rerun()

def render_chat_page():
    user = st.session_state.user
    if not user:
        st.session_state.page = "login"
        st.rerun()

    username = user["username"]
    role = user["role"]

    inject_corporate_styles()
    render_brand_header(
        "Team RAG Chat",
        f"Logged in as: {username} ({role})",
    )

    render_session_selector(username)

    # Tabs: Chat + Ideas + Decisions + Notes + Team History
    tab_chat, tab_ideas, tab_decisions, tab_notes, tab_history = st.tabs(
        ["Chat", "Ideas", "Decisions", "Notes", "Team History"]
    )

    with tab_chat:
        render_chat_tab(username, role)

    with tab_ideas:
        render_ideas_tab(username, role)

    with tab_decisions:
        render_decisions_tab(username, role)

    with tab_notes:
        render_notes_tab(username)

    with tab_history:
        render_history_tab()

# -----------------------------
# Main router
# -----------------------------
if st.session_state.page == "login":
    render_login_page()
else:
    render_chat_page()
