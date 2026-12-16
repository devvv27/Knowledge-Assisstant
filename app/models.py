"""SQLite persistence: documents, chunks (+ float32 embeddings), chat sessions.

Select/unselect is a single indexed boolean column on `documents`; retrieval
filters the in-memory index by the selected document ids, so toggling a
resource costs one UPDATE and no re-indexing.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SCHEMA_VERSION = 2


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class DocumentRecord:
    id: str
    name: str
    source_type: str
    source_path: str | None
    source_url: str | None
    is_selected: bool
    status: str
    error: str | None
    chunk_count: int
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LegacyDocument:
    """A document found in a pre-v2 database that needs re-indexing."""

    id: str
    name: str
    source_type: str
    source_path: str | None
    source_url: str | None
    is_selected: bool


class Database:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        # bumped on every change that affects retrieval; the search index
        # compares it to know when to reload.
        self.revision = 0

    # -- plumbing -----------------------------------------------------------
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _bump(self) -> None:
        self.revision += 1

    # -- schema ---------------------------------------------------------------
    def init_schema(self) -> list[LegacyDocument]:
        """Create/upgrade the schema. Returns documents from an old schema that
        must be re-ingested (their chunks/embeddings were dropped)."""
        legacy: list[LegacyDocument] = []
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

            if version < SCHEMA_VERSION and "documents" in tables:
                legacy = self._migrate_from_v1(conn, tables)

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_path TEXT,
                    source_url TEXT,
                    is_selected INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'ready',
                    error TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    quote_text TEXT NOT NULL,
                    location_type TEXT NOT NULL,
                    location_value TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding BLOB
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT,
                    mode TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_docs_selected ON documents(is_selected);
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);
                """
            )
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._bump()
        return legacy

    def _migrate_from_v1(self, conn: sqlite3.Connection, tables: set[str]) -> list[LegacyDocument]:
        rows = conn.execute(
            "SELECT id, name, source_type, source_path, source_url, is_selected FROM documents"
        ).fetchall()
        legacy = [
            LegacyDocument(r["id"], r["name"], r["source_type"], r["source_path"], r["source_url"], bool(r["is_selected"]))
            for r in rows
        ]
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute("DROP TABLE IF EXISTS documents")
        if "sessions" in tables:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
            if "title" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN title TEXT")
            if "updated_at" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN updated_at TEXT")
                conn.execute("UPDATE sessions SET updated_at = created_at")
        if "messages" in tables:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(messages)")}
            if "citations_json" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN citations_json TEXT")
            if "mode" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN mode TEXT")
        return legacy

    # -- documents ----------------------------------------------------------------
    @staticmethod
    def _doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            name=row["name"],
            source_type=row["source_type"],
            source_path=row["source_path"],
            source_url=row["source_url"],
            is_selected=bool(row["is_selected"]),
            status=row["status"],
            error=row["error"],
            chunk_count=row["chunk_count"],
            created_at=row["created_at"],
        )

    def count_documents(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def insert_document(
        self,
        document_id: str,
        name: str,
        source_type: str,
        source_path: str | None,
        source_url: str | None,
        is_selected: bool = True,
        status: str = "processing",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO documents (id, name, source_type, source_path, source_url, is_selected, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (document_id, name, source_type, source_path, source_url, int(is_selected), status, utcnow()),
            )

    def finish_document(self, document_id: str, chunks: list[dict[str, Any]], name: str | None = None) -> None:
        """Atomically store all chunks and mark the document ready."""
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.executemany(
                """INSERT INTO chunks (id, document_id, chunk_index, text, quote_text, location_type,
                                       location_value, metadata_json, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        c["id"],
                        document_id,
                        c["chunk_index"],
                        c["text"],
                        c["quote_text"],
                        c["location_type"],
                        c["location_value"],
                        json.dumps(c.get("metadata", {})),
                        None if c.get("embedding") is None else np.asarray(c["embedding"], dtype=np.float32).tobytes(),
                    )
                    for c in chunks
                ],
            )
            conn.execute(
                "UPDATE documents SET status='ready', error=NULL, chunk_count=?, name=COALESCE(?, name) WHERE id=?",
                (len(chunks), name, document_id),
            )
        self._bump()

    def fail_document(self, document_id: str, error: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("UPDATE documents SET status='error', error=?, chunk_count=0 WHERE id=?", (error[:500], document_id))
        self._bump()

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return self._doc(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC, name").fetchall()
        return [self._doc(r) for r in rows]

    def find_document_by_url(self, url: str) -> DocumentRecord | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE source_url = ?", (url,)).fetchone()
        return self._doc(row) if row else None

    def set_document_selected(self, document_id: str, selected: bool) -> bool:
        with self.connect() as conn:
            cur = conn.execute("UPDATE documents SET is_selected = ? WHERE id = ?", (int(selected), document_id))
            changed = cur.rowcount > 0
        return changed

    def set_all_selected(self, selected: bool) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE documents SET is_selected = ?", (int(selected),))

    def delete_document(self, document_id: str) -> DocumentRecord | None:
        doc = self.get_document(document_id)
        if doc is None:
            return None
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self._bump()
        return doc

    def get_selected_document_ids(self) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT id FROM documents WHERE is_selected = 1 AND status = 'ready'").fetchall()
        return [r["id"] for r in rows]

    def load_all_chunks(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT c.id, c.document_id, c.chunk_index, c.text, c.quote_text, c.location_type,
                          c.location_value, c.metadata_json, c.embedding, d.name AS document_name, d.source_type
                   FROM chunks c JOIN documents d ON d.id = c.document_id
                   WHERE d.status = 'ready'
                   ORDER BY d.created_at, c.chunk_index"""
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "document_id": r["document_id"],
                    "chunk_index": r["chunk_index"],
                    "document_name": r["document_name"],
                    "source_type": r["source_type"],
                    "text": r["text"],
                    "quote_text": r["quote_text"],
                    "location_type": r["location_type"],
                    "location_value": r["location_value"],
                    "metadata": json.loads(r["metadata_json"] or "{}"),
                    "embedding": None if r["embedding"] is None else np.frombuffer(r["embedding"], dtype=np.float32),
                }
            )
        return out

    # -- sessions & messages ------------------------------------------------------
    def ensure_session(self, session_id: str, user_id: str, title: str | None = None) -> None:
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
            now = utcnow()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (session_id, user_id, title, now, now),
                )
            else:
                conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    def set_session_title(self, session_id: str, title: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (title[:80], session_id))

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT s.id, s.title, s.created_at, COALESCE(s.updated_at, s.created_at) AS updated_at,
                          (SELECT content FROM messages m WHERE m.session_id = s.id AND m.role='user'
                           ORDER BY m.created_at LIMIT 1) AS first_question
                   FROM sessions s
                   WHERE EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id)
                   ORDER BY updated_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"] or (r["first_question"] or "New chat")[:60],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def delete_session(self, session_id: str) -> bool:
        with self.connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        message_id: str,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        mode: str | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO messages (id, session_id, role, content, citations_json, mode, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (message_id, session_id, role, content, json.dumps(citations) if citations else None, mode, utcnow()),
            )

    def list_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        sql = "SELECT role, content, citations_json, mode, created_at FROM messages WHERE session_id = ? ORDER BY created_at ASC, rowid ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, (session_id,)).fetchall()
        msgs = [
            {
                "role": r["role"],
                "content": r["content"],
                "citations": json.loads(r["citations_json"]) if r["citations_json"] else [],
                "mode": r["mode"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return msgs[-limit:] if limit else msgs
