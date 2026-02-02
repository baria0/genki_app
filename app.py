# app.py..
from __future__ import annotations

from typing import Dict, List

import streamlit as st

from rag.utils import setup_logging
from rag.loader import load_and_chunk_txt
from rag.store import ChromaEmbeddingStore
from rag.llm_ollama import ollama_is_running, ask_ollama_with_context

from rag.db import (
    get_db,
    init_db,
    list_users,
    list_chats,
    create_chat,
    set_chat_title,
    add_message,
    get_messages,
    add_run,
    list_runs,
)

logger = setup_logging()

st.set_page_config(page_title="Team RAG + Ollama", layout="centered")

# -----------------------------
# Constants
# -----------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

ROLES = ["Engineering", "Quality", "Maintenance", "Manufacturing"]

ROLE_TO_COLLECTION = {
    "Engineering": "docs_engineering",
    "Quality": "docs_quality",
    "Maintenance": "docs_maintenance",
    "Manufacturing": "docs_manufacturing",
}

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



@st.cache_resource
def get_store(collection_name: str) -> ChromaEmbeddingStore:
    return ChromaEmbeddingStore(
        persist_dir="data/vectorstore",
        collection_name=collection_name,
        model_name=EMBED_MODEL_NAME,
    )


def ensure_active_chat() -> str:
    if st.session_state.active_chat_id:
        return st.session_state.active_chat_id
    # create a chat if missing
    chat_id = create_chat(conn, title="General")
    st.session_state.active_chat_id = chat_id
    return chat_id


def render_login_page():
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

        # Always start a fresh chat after login
        new_chat_id = create_chat(conn, title="New Chat")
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

    st.title("Team RAG Chat")
    st.caption(f"Logged in as: {username} ({role})")

    # Tabs: Chat + Team History
    tab_chat, tab_history = st.tabs(["Chat", "Team History"])

    with tab_chat:
        # Chat selection + actions
        chats = list_chats(conn)
        chat_labels = []
        label_to_id: Dict[str, str] = {}
        for c in chats:
            label = f"{c.title} — {c.created_at[:10]} — {c.chat_id[:8]}"
            chat_labels.append(label)
            label_to_id[label] = c.chat_id

        if not chats:
            st.session_state.active_chat_id = create_chat(conn, title="General")
            chats = list_chats(conn)

        # Keep current selection stable
        active_chat_id = ensure_active_chat()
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
            st.session_state.active_chat_id = label_to_id[selected_label]

        with col_b:
            if st.button("New Chat"):
                new_id = create_chat(conn, title="New Chat")
                st.session_state.active_chat_id = new_id
                st.rerun()

        with col_c:
            if st.button("Logout"):
                st.session_state.user = None
                st.session_state.page = "login"
                st.rerun()

        st.divider()

        # Knowledge base controls (kept inside expander, not sidebar)
        with st.expander("Knowledge Base & Settings", expanded=False):
            # Load and chunk documents
            chunks = load_and_chunk_txt("data/documents", max_chars=800, overlap_chars=100)
            if not chunks:
                st.warning("No .txt documents found in `data/documents/`.")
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

        # Render existing messages for active chat
        active_chat_id = ensure_active_chat()
        msgs = get_messages(conn, active_chat_id)

        for m in msgs:
            if m["msg_type"] == "user":
                with st.chat_message("user"):
                    st.markdown(f"**{m['author']} ({m['author_role']})**")
                    st.write(m["content"])
            else:
                with st.chat_message("assistant"):
                    st.write(m["content"])
                    # Show sources if stored in meta
                    if m.get("meta") and isinstance(m["meta"], dict) and m["meta"].get("sources"):
                        with st.expander("Sources used", expanded=False):
                            for s in m["meta"]["sources"]:
                                st.markdown(f"- {s.get('source')}")

        # Chat input
        question = st.chat_input("Ask a question...")
        if question:
            # Persist user message
            add_message(
                conn=conn,
                chat_id=active_chat_id,
                author=username,
                author_role=role,
                msg_type="user",
                content=question,
            )

            # Auto-title chat if it's still "New Chat"
            # (We do a very simple heuristic based on first question.)
            chats_now = list_chats(conn)
            current_chat = next((c for c in chats_now if c.chat_id == active_chat_id), None)
            if current_chat and current_chat.title == "New Chat":
                title = question.strip()[:40]
                set_chat_title(conn, active_chat_id, title)

            # Retrieve based on role collection
            collection_name = ROLE_TO_COLLECTION.get(role, "docs_general")
            store = get_store(collection_name)

            # If vector store empty, warn
            if store.count() == 0:
                answer_text = (
                    "Vector store is empty for your role. "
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

            # LLM settings (simple defaults for MVP)
            ollama_model = "mistral"
            temperature = 0.2
            top_k = 3

            # Retrieve
            retrieved = store.search(question, top_k=top_k)

            contexts: List[Dict[str, str]] = [
                {"source": f"{r.doc_name} (chunk {r.chunk_id}, score {r.score:.3f})", "text": r.text}
                for r in retrieved
            ]

            # Ask Ollama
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
                answer_text = ask_ollama_with_context(
                    question=question,
                    contexts=contexts,
                    model=ollama_model,
                    temperature=temperature,
                )
            except Exception as e:
                logger.exception("Ollama call failed")
                answer_text = f"LLM error: {e}"

            # Persist assistant message with sources
            add_message(
                conn=conn,
                chat_id=active_chat_id,
                author="assistant",
                author_role="system",
                msg_type="assistant",
                content=answer_text,
                meta={"sources": [{"source": c["source"]} for c in contexts]},
            )

            # Persist run (audit)
            add_run(
                conn=conn,
                chat_id=active_chat_id,
                author=username,
                author_role=role,
                question=question,
                answer=answer_text,
                sources=[{"source": c["source"], "text_preview": c["text"][:200]} for c in contexts],
                model=ollama_model,
                top_k=top_k,
                temperature=temperature,
            )

            st.rerun()

    with tab_history:
        st.subheader("Team History (shared across users)")
        st.write("All sessions/users share this history because it is stored in SQLite.")

        runs = list_runs(conn, limit=200)
        if not runs:
            st.info("No history yet.")
        else:
            # Show a compact view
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


# -----------------------------
# Main router
# -----------------------------
if st.session_state.page == "login":
    render_login_page()
else:
    render_chat_page()
