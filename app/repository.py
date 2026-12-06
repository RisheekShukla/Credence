"""Plain-SQL persistence for documents and their embedded chunks.

Every function takes an open `psycopg.Connection` (borrowed from
`Database.connection()`), so the caller decides how long it is held. Rows come
back as dicts (the pool sets `dict_row`) and are mapped to small dataclasses.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import psycopg
from pgvector import Vector
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

SHA256_CONSTRAINT = "documents_sha256_key"


class DuplicateDocumentError(Exception):
    """The UNIQUE(sha256) constraint fired: someone stored this PDF first."""

    def __init__(self, sha256: str) -> None:
        super().__init__(f"document with sha256 {sha256} already exists")
        self.sha256 = sha256


@dataclass(frozen=True)
class NewDocument:
    sha256: str
    filename: str | None
    byte_size: int
    page_count: int
    chunking: dict[str, int]
    skipped_pages: list[dict[str, Any]]
    ocr_flagged_pages: list[int]
    model_name: str
    model_revision: str | None
    model_fingerprint: str
    embedding_dimension: int


@dataclass(frozen=True)
class NewChunk:
    chunk_index: int
    text: str
    token_count: int
    page_start: int
    page_end: int
    segments: list[dict[str, Any]]
    headings: list[dict[str, Any]]
    embedding: np.ndarray


@dataclass(frozen=True)
class DocumentRecord:
    id: uuid.UUID
    sha256: str
    filename: str | None
    byte_size: int
    page_count: int
    chunk_count: int
    chunking: dict[str, int]
    skipped_pages: list[dict[str, Any]]
    ocr_flagged_pages: list[int]
    model_name: str
    model_revision: str | None
    model_fingerprint: str
    embedding_dimension: int
    created_at: datetime


@dataclass(frozen=True)
class ChunkRecord:
    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    text: str
    token_count: int
    page_start: int
    page_end: int
    segments: list[dict[str, Any]]
    headings: list[dict[str, Any]]
    embedding: np.ndarray | None  # None when not requested


_DOCUMENT_COLUMNS = (
    "id, sha256, filename, byte_size, page_count, chunk_count, chunking, skipped_pages, "
    "ocr_flagged_pages, model_name, model_revision, model_fingerprint, embedding_dimension, created_at"
)


def _document(row: dict[str, Any]) -> DocumentRecord:
    return DocumentRecord(**row)


def find_document_by_sha(conn: psycopg.Connection, sha256: str) -> DocumentRecord | None:
    row = conn.execute(
        f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE sha256 = %s", (sha256,)
    ).fetchone()
    return _document(row) if row else None


def get_document(conn: psycopg.Connection, document_id: uuid.UUID) -> DocumentRecord | None:
    row = conn.execute(
        f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE id = %s", (document_id,)
    ).fetchone()
    return _document(row) if row else None


def list_documents(conn: psycopg.Connection, limit: int, offset: int) -> list[DocumentRecord]:
    rows = conn.execute(
        f"SELECT {_DOCUMENT_COLUMNS} FROM documents ORDER BY created_at DESC, id LIMIT %s OFFSET %s",
        (limit, offset),
    ).fetchall()
    return [_document(r) for r in rows]


def count_documents(conn: psycopg.Connection) -> int:
    return int(conn.execute("SELECT count(*) AS n FROM documents").fetchone()["n"])


def list_chunks(
    conn: psycopg.Connection, document_id: uuid.UUID, include_embeddings: bool
) -> list[ChunkRecord]:
    embedding_col = "embedding" if include_embeddings else "NULL::vector AS embedding"
    rows = conn.execute(
        "SELECT id, document_id, chunk_index, text, token_count, page_start, page_end, "
        f"segments, headings, {embedding_col} "
        "FROM document_chunks WHERE document_id = %s ORDER BY chunk_index",
        (document_id,),
    ).fetchall()
    return [ChunkRecord(**{**r, "embedding": vector_to_numpy(r["embedding"])}) for r in rows]


def vector_to_numpy(value: Any) -> np.ndarray | None:
    """pgvector's adapter hands back a `Vector` (float32 inside); normalise to
    the numpy array the rest of the code base uses."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, Vector):
        return value.to_numpy()
    raise TypeError(f"vector column came back as {type(value).__name__}; is register_vector missing?")


def insert_document_with_chunks(
    conn: psycopg.Connection, document: NewDocument, chunks: list[NewChunk]
) -> DocumentRecord:
    """One transaction: the document row, then every chunk row. Any failure
    rolls back everything, so a document never exists without its chunks.

    Only a violation of the sha256 UNIQUE constraint is reported as
    `DuplicateDocumentError`; every other database error propagates unchanged.
    """
    try:
        with conn.transaction():
            row = conn.execute(
                "INSERT INTO documents (sha256, filename, byte_size, page_count, chunk_count, "
                " chunking, skipped_pages, ocr_flagged_pages, model_name, model_revision, "
                " model_fingerprint, embedding_dimension) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                f"RETURNING {_DOCUMENT_COLUMNS}",
                (
                    document.sha256, document.filename, document.byte_size, document.page_count,
                    len(chunks), Jsonb(document.chunking), Jsonb(document.skipped_pages),
                    list(document.ocr_flagged_pages), document.model_name, document.model_revision,
                    document.model_fingerprint, document.embedding_dimension,
                ),
            ).fetchone()
            document_id = row["id"]
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO document_chunks (document_id, chunk_index, text, token_count, "
                    " page_start, page_end, segments, headings, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            document_id, c.chunk_index, c.text, c.token_count, c.page_start,
                            c.page_end, Jsonb(c.segments), Jsonb(c.headings), c.embedding,
                        )
                        for c in chunks
                    ],
                )
    except UniqueViolation as exc:
        if exc.diag.constraint_name == SHA256_CONSTRAINT:
            raise DuplicateDocumentError(document.sha256) from exc
        raise
    return _document(row)
