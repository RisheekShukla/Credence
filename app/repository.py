"""Plain-SQL persistence for documents and their embedded chunks.

Every function takes an open `psycopg.Connection` (borrowed from
`Database.connection()`), so the caller decides how long it is held. Rows come
back as dicts (the pool sets `dict_row`) and are mapped to small dataclasses.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import psycopg
from pgvector import Vector
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from app.outbox import enqueue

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
    chunker_version: str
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
    chunker_version: str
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
    "id, sha256, filename, byte_size, page_count, chunk_count, chunking, chunker_version, skipped_pages, "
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
    """One transaction: the document row, every chunk row, then the outbox
    event that asks for the document to be indexed in Elasticsearch. Any
    failure rolls back everything, so a document never exists without its
    chunks, and never without its indexing request (transactional outbox).

    Only a violation of the sha256 UNIQUE constraint is reported as
    `DuplicateDocumentError`; every other database error propagates unchanged.
    """
    try:
        with conn.transaction():
            row = conn.execute(
                "INSERT INTO documents (sha256, filename, byte_size, page_count, chunk_count, "
                " chunking, chunker_version, skipped_pages, ocr_flagged_pages, model_name, model_revision, "
                " model_fingerprint, embedding_dimension) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                f"RETURNING {_DOCUMENT_COLUMNS}",
                (
                    document.sha256, document.filename, document.byte_size, document.page_count,
                    len(chunks), Jsonb(document.chunking), document.chunker_version, Jsonb(document.skipped_pages),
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
            enqueue(conn, document_id)  # same transaction: stored  <=>  queued for indexing
    except UniqueViolation as exc:
        if exc.diag.constraint_name == SHA256_CONSTRAINT:
            raise DuplicateDocumentError(document.sha256) from exc
        raise
    return _document(row)


def find_documents_by_sha256s(conn: psycopg.Connection, sha256s: Sequence[str]) -> list[DocumentRecord]:
    """Documents whose PDF hash is in `sha256s`, in filename order."""
    rows = conn.execute(
        f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE sha256 = ANY(%s) ORDER BY filename, id",
        (list(sha256s),),
    ).fetchall()
    return [_document(r) for r in rows]


def delete_documents_by_sha256s(conn: psycopg.Connection, sha256s: Sequence[str]) -> list[DocumentRecord]:
    """Delete exactly the documents whose hash is in `sha256s` (chunks cascade),
    in one transaction. Scoped by content hash on purpose: it can only ever
    remove documents the caller holds the bytes of, never anything else."""
    with conn.transaction():
        rows = conn.execute(
            f"DELETE FROM documents WHERE sha256 = ANY(%s) RETURNING {_DOCUMENT_COLUMNS}",
            (list(sha256s),),
        ).fetchall()
    return [_document(r) for r in rows]


# --- Retrieval ------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    text: str
    token_count: int
    page_start: int
    page_end: int
    segments: list[dict[str, Any]]
    headings: list[dict[str, Any]]
    score: float  # cosine similarity = 1 - cosine distance
    filename: str | None
    sha256: str
    created_at: datetime


@dataclass(frozen=True)
class CorpusCounts:
    compatible_documents: int  # stored by the loaded model (searchable)
    incompatible_documents: int  # stored by another model (never compared)
    candidate_chunks: int  # chunks that competed for the top_k


@dataclass(frozen=True)
class SearchResult:
    counts: CorpusCounts
    hits: list[SearchHit]
    missing_document_ids: list[uuid.UUID]


_SEARCH_SQL = """
SELECT c.id AS chunk_id, c.document_id, c.chunk_index, c.text, c.token_count,
       c.page_start, c.page_end, c.segments, c.headings,
       d.filename, d.sha256, d.created_at,
       1 - (c.embedding <=> %(query)s) AS score,
       count(*) OVER () AS candidate_chunks
FROM document_chunks c
JOIN documents d ON d.id = c.document_id
WHERE d.model_fingerprint = %(fingerprint)s
  AND (%(ids)s::uuid[] IS NULL OR d.id = ANY(%(ids)s::uuid[]))
ORDER BY c.embedding <=> %(query)s, c.document_id, c.chunk_index
LIMIT %(top_k)s
"""

_CORPUS_SQL = """
SELECT count(*) FILTER (WHERE model_fingerprint =  %(fingerprint)s) AS compatible_documents,
       count(*) FILTER (WHERE model_fingerprint <> %(fingerprint)s) AS incompatible_documents
FROM documents
WHERE (%(ids)s::uuid[] IS NULL OR id = ANY(%(ids)s::uuid[]))
"""


def search(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    fingerprint: str,
    top_k: int,
    document_ids: list[uuid.UUID] | None = None,
) -> SearchResult:
    """Exact cosine search over chunks embedded by `fingerprint`, optionally
    restricted to `document_ids`. The id check, the corpus counts and the
    ranked query all run inside one REPEATABLE READ, read-only transaction, so
    they describe the same snapshot of the database even while ingests commit."""
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        return _search_in_snapshot(conn, query_vector, fingerprint, top_k, document_ids)


def _search_in_snapshot(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    fingerprint: str,
    top_k: int,
    document_ids: list[uuid.UUID] | None,
) -> SearchResult:
    ids = list(document_ids) if document_ids is not None else None
    missing: list[uuid.UUID] = []
    if ids is not None:
        found = {r["id"] for r in conn.execute("SELECT id FROM documents WHERE id = ANY(%s)", (ids,)).fetchall()}
        missing = [i for i in ids if i not in found]
        if missing:
            return SearchResult(CorpusCounts(0, 0, 0), [], missing)

    params = {"query": query_vector, "fingerprint": fingerprint, "ids": ids, "top_k": top_k}
    counts = conn.execute(_CORPUS_SQL, params).fetchone()
    rows = conn.execute(_SEARCH_SQL, params).fetchall()
    hits = [SearchHit(**{k: v for k, v in r.items() if k != "candidate_chunks"}) for r in rows]
    return SearchResult(
        CorpusCounts(
            compatible_documents=int(counts["compatible_documents"]),
            incompatible_documents=int(counts["incompatible_documents"]),
            candidate_chunks=int(rows[0]["candidate_chunks"]) if rows else 0,
        ),
        hits,
        [],
    )


def search_documents_by_sha256(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    fingerprint: str,
    top_k: int,
    sha256s: list[str],
) -> tuple[int, SearchResult]:
    """Exact cosine search restricted to the stored documents whose PDF sha256 is in `sha256s` (the agent's
    policy corpus). Resolving the ids and searching run in ONE read-only REPEATABLE READ transaction, so a
    document deleted meanwhile cannot appear as a missing id. Returns (documents found, result); with no
    document found the result is empty."""
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        ids = [r["id"] for r in conn.execute("SELECT id FROM documents WHERE sha256 = ANY(%s) ORDER BY id", (list(sha256s),)).fetchall()]
        if not ids:
            return 0, SearchResult(CorpusCounts(0, 0, 0), [], [])
        return len(ids), _search_in_snapshot(conn, query_vector, fingerprint, top_k, ids)


# --- Keyword retrieval support (Elasticsearch ranks, PostgreSQL hydrates) ------------------------


@dataclass(frozen=True)
class StoredChunk:
    """A chunk with its document fields, as hydrated for a keyword hit (no score, no vector)."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    text: str
    token_count: int
    page_start: int
    page_end: int
    segments: list[dict[str, Any]]
    headings: list[dict[str, Any]]
    filename: str | None
    sha256: str
    created_at: datetime


@dataclass(frozen=True)
class KeywordCorpusCounts:
    documents: int  # documents within the filter (any model: BM25 does not care about vector spaces)
    stored_chunks: int  # their chunks in PostgreSQL


_STORED_CHUNK_COLUMNS = (
    "c.id AS chunk_id, c.document_id, c.chunk_index, c.text, c.token_count, c.page_start, c.page_end, "
    "c.segments, c.headings, d.filename, d.sha256, d.created_at"
)


def missing_document_ids(conn: psycopg.Connection, document_ids: list[uuid.UUID]) -> list[uuid.UUID]:
    found = {r["id"] for r in conn.execute("SELECT id FROM documents WHERE id = ANY(%s)", (list(document_ids),)).fetchall()}
    return [i for i in document_ids if i not in found]


def keyword_corpus_counts(conn: psycopg.Connection, document_ids: list[uuid.UUID] | None) -> KeywordCorpusCounts:
    ids = list(document_ids) if document_ids is not None else None
    row = conn.execute(
        "SELECT count(DISTINCT d.id) AS documents, count(c.id) AS stored_chunks "
        "FROM documents d LEFT JOIN document_chunks c ON c.document_id = d.id "
        "WHERE (%(ids)s::uuid[] IS NULL OR d.id = ANY(%(ids)s::uuid[]))",
        {"ids": ids},
    ).fetchone()
    return KeywordCorpusCounts(documents=int(row["documents"]), stored_chunks=int(row["stored_chunks"]))


def fetch_chunks_by_ids(conn: psycopg.Connection, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, StoredChunk]:
    """The stored chunks for these ids, keyed by id. Ids that no longer exist are
    simply absent: the caller decides what a stale id means."""
    if not chunk_ids:
        return {}
    rows = conn.execute(
        f"SELECT {_STORED_CHUNK_COLUMNS} FROM document_chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE c.id = ANY(%s)",
        (list(chunk_ids),),
    ).fetchall()
    return {r["chunk_id"]: StoredChunk(**r) for r in rows}


@dataclass(frozen=True)
class IndexRow:
    """Everything scripts/index_chunks.py puts into one Elasticsearch document."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    text: str
    headings: list[str]
    filename: str | None
    sha256: str
    chunker_version: str
    model_fingerprint: str
    token_count: int
    page_start: int
    page_end: int


_INDEX_ROWS_SQL = (
    "SELECT c.id AS chunk_id, c.document_id, c.chunk_index, c.text, c.headings, c.token_count, "
    "       c.page_start, c.page_end, d.filename, d.sha256, d.chunker_version, d.model_fingerprint "
    "FROM document_chunks c JOIN documents d ON d.id = c.document_id "
    "WHERE (%(shas)s::text[] IS NULL OR d.sha256 = ANY(%(shas)s::text[])) "
    "  AND (%(doc)s::uuid IS NULL OR d.id = %(doc)s::uuid) "
    "ORDER BY c.document_id, c.chunk_index"
)


def _index_row(r: dict[str, Any]) -> IndexRow:
    return IndexRow(
        chunk_id=r["chunk_id"], document_id=r["document_id"], chunk_index=r["chunk_index"], text=r["text"],
        headings=[h["text"] for h in r["headings"]], filename=r["filename"], sha256=r["sha256"],
        chunker_version=r["chunker_version"], model_fingerprint=r["model_fingerprint"],
        token_count=r["token_count"], page_start=r["page_start"], page_end=r["page_end"],
    )


def iter_index_rows(conn: psycopg.Connection, sha256s: Sequence[str] | None = None, batch_size: int = 500):
    """Stream chunks (optionally only those of the documents with these PDF
    hashes) in (document_id, chunk_index) order through a server-side cursor,
    so a large table never has to fit in memory at once."""
    with conn.cursor(name="index_rows") as cur:  # named cursor = server-side, fetched in batches
        cur.itersize = batch_size
        cur.execute(_INDEX_ROWS_SQL, {"shas": list(sha256s) if sha256s is not None else None, "doc": None})
        for r in cur:
            yield _index_row(r)


def load_index_rows(conn: psycopg.Connection, document_id: uuid.UUID) -> list[IndexRow]:
    """Every index row of one document, in memory (a 10 MB PDF yields at most a
    few hundred chunks). The outbox worker loads these, returns its connection,
    and only then talks to Elasticsearch."""
    rows = conn.execute(_INDEX_ROWS_SQL, {"shas": None, "doc": document_id}).fetchall()
    return [_index_row(r) for r in rows]


def all_chunk_ids(conn: psycopg.Connection, sha256s: Sequence[str] | None = None) -> set[uuid.UUID]:
    rows = conn.execute(
        "SELECT c.id FROM document_chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE (%(shas)s::text[] IS NULL OR d.sha256 = ANY(%(shas)s::text[]))",
        {"shas": list(sha256s) if sha256s is not None else None},
    ).fetchall()
    return {r["id"] for r in rows}
