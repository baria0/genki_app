# rag/db.py
from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_USERS = [
    {"username": "Alice", "role": "Quality"},
    {"username": "Bob", "role": "Maintenance"},
    {"username": "Charlie", "role": "Engineering"},
    {"username": "Diana", "role": "Manufacturing"},
    {"username": "Ethan", "role": "Maintenance"},
    {"username": "Fiona", "role": "Quality"},
    {"username": "George", "role": "Engineering"},
    {"username": "Hannah", "role": "Manufacturing"},
]


@dataclass
class ChatRow:
    chat_id: str
    title: str
    created_at: str


@dataclass
class SessionRow:
    session_id: str
    title: str
    created_at: str
    created_by: str
    archived: int


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    cur = conn.cursor()
    rows = cur.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r["name"] == column for r in rows)


def get_db(db_path: str = "data/app.db") -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            role TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            created_by TEXT NOT NULL,
            archived INTEGER NOT NULL DEFAULT 0,
            archived_at TEXT
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chats (
            chat_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            author TEXT NOT NULL,
            author_role TEXT NOT NULL,
            msg_type TEXT NOT NULL,  -- 'user' or 'assistant'
            content TEXT NOT NULL,
            meta_json TEXT,
            FOREIGN KEY(chat_id) REFERENCES chats(chat_id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            author TEXT NOT NULL,
            author_role TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            sources_json TEXT NOT NULL,
            model TEXT NOT NULL,
            top_k INTEGER NOT NULL,
            temperature REAL NOT NULL,
            FOREIGN KEY(chat_id) REFERENCES chats(chat_id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS ideas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            author TEXT NOT NULL,
            author_role TEXT NOT NULL,
            content TEXT NOT NULL,
            tags_json TEXT,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            merged_from_json TEXT,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS idea_votes (
            idea_id INTEGER NOT NULL,
            voter TEXT NOT NULL,
            value INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (idea_id, voter),
            FOREIGN KEY(idea_id) REFERENCES ideas(id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            author TEXT NOT NULL,
            summary TEXT NOT NULL,
            rationale TEXT,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            author TEXT NOT NULL,
            content TEXT NOT NULL,
            summary_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS private_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            author TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )

    # Ensure sessions have archived columns
    if not _column_exists(conn, "sessions", "archived"):
        cur.execute("ALTER TABLE sessions ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
    if not _column_exists(conn, "sessions", "archived_at"):
        cur.execute("ALTER TABLE sessions ADD COLUMN archived_at TEXT")

    # Ensure sessions exist
    cur.execute("SELECT COUNT(*) AS c FROM sessions")
    session_count = int(cur.fetchone()["c"])
    if session_count == 0:
        session_id = str(uuid.uuid4())
        cur.execute(
            "INSERT INTO sessions(session_id, title, created_at, created_by, archived) VALUES (?, ?, ?, ?, 0)",
            (session_id, "General", _utc_now_iso(), "system"),
        )

    # Ensure chats have session_id column
    if not _column_exists(conn, "chats", "session_id"):
        cur.execute("ALTER TABLE chats ADD COLUMN session_id TEXT")

    # Ensure at least one chat exists
    # Seed default users if empty
    cur.execute("SELECT COUNT(*) AS c FROM users")
    count = int(cur.fetchone()["c"])
    if count == 0:
        cur.executemany(
            "INSERT INTO users(username, role) VALUES (?, ?)",
            [(u["username"], u["role"]) for u in DEFAULT_USERS],
        )

    # Backfill session_id for existing chats
    cur.execute("SELECT session_id FROM sessions ORDER BY created_at ASC LIMIT 1")
    default_session_id = cur.fetchone()["session_id"]
    cur.execute("UPDATE chats SET session_id = ? WHERE session_id IS NULL", (default_session_id,))

    # Ensure at least one chat exists
    cur.execute("SELECT COUNT(*) AS c FROM chats")
    chat_count = int(cur.fetchone()["c"])
    if chat_count == 0:
        chat_id = str(uuid.uuid4())
        cur.execute(
            "INSERT INTO chats(chat_id, title, created_at, session_id) VALUES (?, ?, ?, ?)",
            (chat_id, "General", _utc_now_iso(), default_session_id),
        )

    conn.commit()


def list_users(conn: sqlite3.Connection) -> List[Dict[str, str]]:
    cur = conn.cursor()
    rows = cur.execute("SELECT username, role FROM users ORDER BY username ASC").fetchall()
    return [{"username": r["username"], "role": r["role"]} for r in rows]


def list_sessions(conn: sqlite3.Connection, include_archived: bool = False) -> List[SessionRow]:
    cur = conn.cursor()
    if include_archived:
        rows = cur.execute(
            "SELECT session_id, title, created_at, created_by, archived FROM sessions ORDER BY created_at DESC"
        ).fetchall()
    else:
        rows = cur.execute(
            "SELECT session_id, title, created_at, created_by, archived FROM sessions WHERE archived = 0 ORDER BY created_at DESC"
        ).fetchall()
    return [
        SessionRow(
            session_id=r["session_id"],
            title=r["title"],
            created_at=r["created_at"],
            created_by=r["created_by"],
            archived=int(r["archived"]),
        )
        for r in rows
    ]


def create_session(conn: sqlite3.Connection, title: str, created_by: str) -> str:
    session_id = str(uuid.uuid4())
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO sessions(session_id, title, created_at, created_by, archived) VALUES (?, ?, ?, ?, 0)",
        (session_id, title, _utc_now_iso(), created_by),
    )
    conn.commit()
    return session_id


def archive_session(conn: sqlite3.Connection, session_id: str) -> None:
    cur = conn.cursor()
    cur.execute(
        "UPDATE sessions SET archived = 1, archived_at = ? WHERE session_id = ?",
        (_utc_now_iso(), session_id),
    )
    conn.commit()


def restore_session(conn: sqlite3.Connection, session_id: str) -> None:
    cur = conn.cursor()
    cur.execute(
        "UPDATE sessions SET archived = 0, archived_at = NULL WHERE session_id = ?",
        (session_id,),
    )
    conn.commit()


def list_chats(conn: sqlite3.Connection, session_id: Optional[str] = None) -> List[ChatRow]:
    cur = conn.cursor()
    if session_id:
        rows = cur.execute(
            "SELECT chat_id, title, created_at FROM chats WHERE session_id = ? ORDER BY created_at DESC",
            (session_id,),
        ).fetchall()
    else:
        rows = cur.execute(
            "SELECT chat_id, title, created_at FROM chats ORDER BY created_at DESC"
        ).fetchall()
    return [ChatRow(chat_id=r["chat_id"], title=r["title"], created_at=r["created_at"]) for r in rows]


def create_chat(conn: sqlite3.Connection, session_id: str, title: str = "New Chat") -> str:
    chat_id = str(uuid.uuid4())
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chats(chat_id, title, created_at, session_id) VALUES (?, ?, ?, ?)",
        (chat_id, title, _utc_now_iso(), session_id),
    )
    conn.commit()
    return chat_id


def set_chat_title(conn: sqlite3.Connection, chat_id: str, title: str) -> None:
    cur = conn.cursor()
    cur.execute("UPDATE chats SET title = ? WHERE chat_id = ?", (title, chat_id))
    conn.commit()


def add_message(
    conn: sqlite3.Connection,
    chat_id: str,
    author: str,
    author_role: str,
    msg_type: str,
    content: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    cur = conn.cursor()
    meta_json = json.dumps(meta) if meta else None
    cur.execute(
        """
        INSERT INTO messages(chat_id, ts, author, author_role, msg_type, content, meta_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (chat_id, _utc_now_iso(), author, author_role, msg_type, content, meta_json),
    )
    conn.commit()


def get_messages(conn: sqlite3.Connection, chat_id: str) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT ts, author, author_role, msg_type, content, meta_json
        FROM messages
        WHERE chat_id = ?
        ORDER BY id ASC
        """,
        (chat_id,),
    ).fetchall()

    out: List[Dict[str, Any]] = []
    for r in rows:
        meta = json.loads(r["meta_json"]) if r["meta_json"] else None
        out.append(
            {
                "ts": r["ts"],
                "author": r["author"],
                "author_role": r["author_role"],
                "msg_type": r["msg_type"],
                "content": r["content"],
                "meta": meta,
            }
        )
    return out


def add_run(
    conn: sqlite3.Connection,
    chat_id: str,
    author: str,
    author_role: str,
    question: str,
    answer: str,
    sources: List[Dict[str, Any]],
    model: str,
    top_k: int,
    temperature: float,
) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO runs(chat_id, ts, author, author_role, question, answer, sources_json, model, top_k, temperature)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            chat_id,
            _utc_now_iso(),
            author,
            author_role,
            question,
            answer,
            json.dumps(sources),
            model,
            int(top_k),
            float(temperature),
        ),
    )
    conn.commit()


def list_runs(conn: sqlite3.Connection, limit: int = 200) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT ts, chat_id, author, author_role, question, answer, sources_json, model, top_k, temperature
        FROM runs
        ORDER BY ts DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()

    out: List[Dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "ts": r["ts"],
                "chat_id": r["chat_id"],
                "author": r["author"],
                "author_role": r["author_role"],
                "question": r["question"],
                "answer": r["answer"],
                "sources": json.loads(r["sources_json"]) if r["sources_json"] else [],
                "model": r["model"],
                "top_k": r["top_k"],
                "temperature": r["temperature"],
            }
        )
    return out


def add_idea(
    conn: sqlite3.Connection,
    session_id: str,
    author: str,
    author_role: str,
    content: str,
    tags: Optional[List[str]] = None,
    status: str = "open",
    merged_from: Optional[List[int]] = None,
) -> int:
    cur = conn.cursor()
    ts = _utc_now_iso()
    cur.execute(
        """
        INSERT INTO ideas(session_id, author, author_role, content, tags_json, status, created_at, updated_at, merged_from_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            author,
            author_role,
            content,
            json.dumps(tags or []),
            status,
            ts,
            ts,
            json.dumps(merged_from or []),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_ideas(conn: sqlite3.Connection, session_id: str) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT i.id, i.author, i.author_role, i.content, i.tags_json, i.status, i.created_at, i.updated_at, i.merged_from_json,
               COALESCE(SUM(v.value), 0) AS score
        FROM ideas i
        LEFT JOIN idea_votes v ON v.idea_id = i.id
        WHERE i.session_id = ?
        GROUP BY i.id
        ORDER BY i.created_at DESC
        """,
        (session_id,),
    ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "id": r["id"],
                "author": r["author"],
                "author_role": r["author_role"],
                "content": r["content"],
                "tags": json.loads(r["tags_json"]) if r["tags_json"] else [],
                "status": r["status"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "merged_from": json.loads(r["merged_from_json"]) if r["merged_from_json"] else [],
                "score": int(r["score"]),
            }
        )
    return out


def update_idea(
    conn: sqlite3.Connection,
    idea_id: int,
    content: Optional[str] = None,
    tags: Optional[List[str]] = None,
    status: Optional[str] = None,
) -> None:
    fields: List[Tuple[str, Any]] = []
    if content is not None:
        fields.append(("content", content))
    if tags is not None:
        fields.append(("tags_json", json.dumps(tags)))
    if status is not None:
        fields.append(("status", status))
    if not fields:
        return

    fields.append(("updated_at", _utc_now_iso()))
    set_clause = ", ".join([f"{f[0]} = ?" for f in fields])
    values = [f[1] for f in fields]
    values.append(idea_id)

    cur = conn.cursor()
    cur.execute(f"UPDATE ideas SET {set_clause} WHERE id = ?", values)
    conn.commit()


def add_idea_vote(conn: sqlite3.Connection, idea_id: int, voter: str, value: int) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO idea_votes(idea_id, voter, value, created_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(idea_id, voter) DO UPDATE SET value = excluded.value, created_at = excluded.created_at
        """,
        (idea_id, voter, int(value), _utc_now_iso()),
    )
    conn.commit()


def add_decision(
    conn: sqlite3.Connection,
    session_id: str,
    author: str,
    summary: str,
    rationale: str,
    status: str = "proposed",
) -> int:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO decisions(session_id, author, summary, rationale, status, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (session_id, author, summary, rationale, status, _utc_now_iso()),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_decisions(conn: sqlite3.Connection, session_id: str) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT id, author, summary, rationale, status, created_at
        FROM decisions
        WHERE session_id = ?
        ORDER BY created_at DESC
        """,
        (session_id,),
    ).fetchall()
    return [
        {
            "id": r["id"],
            "author": r["author"],
            "summary": r["summary"],
            "rationale": r["rationale"],
            "status": r["status"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def add_summary(
    conn: sqlite3.Connection,
    session_id: str,
    author: str,
    content: str,
    summary_type: str,
) -> int:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO summaries(session_id, author, content, summary_type, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (session_id, author, content, summary_type, _utc_now_iso()),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_summaries(conn: sqlite3.Connection, session_id: str) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT id, author, content, summary_type, created_at
        FROM summaries
        WHERE session_id = ?
        ORDER BY created_at DESC
        """,
        (session_id,),
    ).fetchall()
    return [
        {
            "id": r["id"],
            "author": r["author"],
            "content": r["content"],
            "summary_type": r["summary_type"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def add_private_note(conn: sqlite3.Connection, author: str, content: str) -> int:
    cur = conn.cursor()
    ts = _utc_now_iso()
    cur.execute(
        """
        INSERT INTO private_notes(author, content, created_at, updated_at)
        VALUES (?, ?, ?, ?)
        """,
        (author, content, ts, ts),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_private_notes(conn: sqlite3.Connection, author: str) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT id, content, created_at, updated_at
        FROM private_notes
        WHERE author = ?
        ORDER BY created_at DESC
        """,
        (author,),
    ).fetchall()
    return [
        {
            "id": r["id"],
            "content": r["content"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def update_private_note(conn: sqlite3.Connection, note_id: int, content: str) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE private_notes
        SET content = ?, updated_at = ?
        WHERE id = ?
        """,
        (content, _utc_now_iso(), note_id),
    )
    conn.commit()
