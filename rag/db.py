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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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

    # Seed default users if empty
    cur.execute("SELECT COUNT(*) AS c FROM users")
    count = int(cur.fetchone()["c"])
    if count == 0:
        cur.executemany(
            "INSERT INTO users(username, role) VALUES (?, ?)",
            [(u["username"], u["role"]) for u in DEFAULT_USERS],
        )

    # Ensure at least one chat exists
    cur.execute("SELECT COUNT(*) AS c FROM chats")
    chat_count = int(cur.fetchone()["c"])
    if chat_count == 0:
        chat_id = str(uuid.uuid4())
        cur.execute(
            "INSERT INTO chats(chat_id, title, created_at) VALUES (?, ?, ?)",
            (chat_id, "General", _utc_now_iso()),
        )

    conn.commit()


def list_users(conn: sqlite3.Connection) -> List[Dict[str, str]]:
    cur = conn.cursor()
    rows = cur.execute("SELECT username, role FROM users ORDER BY username ASC").fetchall()
    return [{"username": r["username"], "role": r["role"]} for r in rows]


def list_chats(conn: sqlite3.Connection) -> List[ChatRow]:
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT chat_id, title, created_at FROM chats ORDER BY created_at DESC"
    ).fetchall()
    return [ChatRow(chat_id=r["chat_id"], title=r["title"], created_at=r["created_at"]) for r in rows]


def create_chat(conn: sqlite3.Connection, title: str = "New Chat") -> str:
    chat_id = str(uuid.uuid4())
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chats(chat_id, title, created_at) VALUES (?, ?, ?)",
        (chat_id, title, _utc_now_iso()),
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
