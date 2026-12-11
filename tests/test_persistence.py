"""Persistence against the real PostgreSQL + pgvector test database
(pytest -m db). The embedding model is the in-memory fake at the real 384
dimensions, so these run without torch but need `docker compose up -d`."""

import threading
import uuid

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.errors import DataException, UniqueViolation

import app.api
from app.config import CHUNKER_VERSION
from app.db import Database, DatabaseSchemaError, apply_migrations
from pgvector import Vector

from app.repository import (
    DuplicateDocumentError,
    NewChunk,
    NewDocument,
    delete_documents_by_sha256s,
    find_document_by_sha,
    find_documents_by_sha256s,
    insert_document_with_chunks,
    vector_to_numpy,
)
from tests.pdf_builders import build_pdf, sectioned_page, text_page

pytestmark = pytest.mark.db

PROSE = (
    "Income Requirements. Salaried applicants must provide three months of payslips. "
    "Self-employed applicants must provide two years of audited accounts. "
    "Rental income counts at seventy percent of the declared amount."
)
TOKEN_PARAMS = {"target_tokens": 32, "max_tokens": 40, "overlap_tokens": 6}


def policy_pdf() -> bytes:
    return build_pdf(
        sectioned_page(("1. Income Requirements", 18), (PROSE + " " + PROSE, 10)),
        text_page("Term\tRate\n12 months\t8.5%\n24 months\t9.0%"),
    )


def post_pdf(client: TestClient, path: str, pdf: bytes, **params):
    return client.post(path, params=params, files={"file": ("policy.pdf", pdf, "application/pdf")})


def unit(seed: int, dim: int = 384) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def new_document(sha: str = "a" * 64) -> NewDocument:
    return NewDocument(
        sha256=sha, filename="x.pdf", byte_size=10, page_count=1, chunking=TOKEN_PARAMS,
        chunker_version=CHUNKER_VERSION, skipped_pages=[], ocr_flagged_pages=[], model_name="fake", model_revision=None,
        model_fingerprint="0" * 64, embedding_dimension=384,
    )


def new_chunk(index: int, dim: int = 384) -> NewChunk:
    return NewChunk(
        chunk_index=index, text=f"chunk {index}", token_count=4, page_start=1, page_end=1,
        segments=[], headings=[], embedding=unit(index, dim),
    )


# --- Ingestion ----------------------------------------------------------------------------


def test_ingest_stores_the_document_and_every_chunk(db_client: TestClient, db_conn: psycopg.Connection) -> None:
    response = post_pdf(db_client, "/documents/ingest", policy_pdf(), **TOKEN_PARAMS)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["created"] is True and body["note"] is None
    assert body["config"] == TOKEN_PARAMS
    assert body["page_count"] == 2 and body["chunk_count"] >= 3
    assert body["model"] == {"name": "fake", "revision": None, "fingerprint": "0" * 64, "dimension": 384}

    doc = db_conn.execute("SELECT * FROM documents").fetchall()
    assert len(doc) == 1
    assert str(doc[0]["id"]) == body["document_id"]
    assert doc[0]["sha256"] == body["sha256"] and len(body["sha256"]) == 64
    assert doc[0]["chunking"] == TOKEN_PARAMS
    rows = db_conn.execute(
        "SELECT chunk_index, token_count, page_start, vector_dims(embedding) AS dims "
        "FROM document_chunks WHERE document_id = %s ORDER BY chunk_index", (doc[0]["id"],)
    ).fetchall()
    assert [r["chunk_index"] for r in rows] == list(range(1, body["chunk_count"] + 1))
    assert all(r["dims"] == 384 and 0 < r["token_count"] <= 40 for r in rows)


def test_stored_chunks_equal_the_embed_endpoint_output(db_client: TestClient) -> None:
    pdf = policy_pdf()
    embedded = post_pdf(db_client, "/documents/embed", pdf, **TOKEN_PARAMS).json()["chunks"]
    document_id = post_pdf(db_client, "/documents/ingest", pdf, **TOKEN_PARAMS).json()["document_id"]

    stored = db_client.get(f"/documents/{document_id}", params={"include_embeddings": "true"}).json()["chunks"]

    assert len(stored) == len(embedded)
    for s, e in zip(stored, embedded):
        uuid.UUID(s["chunk_id"])  # persistent identity replaces the request-local c0001
        for key in ("index", "text", "page_start", "page_end", "segments", "heuristic_headings", "token_count"):
            assert s[key] == e[key], key
        # VECTOR(384) stores float32; our vectors are float32, so the round trip is exact.
        assert np.array_equal(np.array(s["embedding"], dtype=np.float32), np.array(e["embedding"], dtype=np.float32))
        assert np.isclose(np.linalg.norm(s["embedding"]), 1.0, atol=1e-5)


def test_stored_model_identity_matches_the_loaded_model(db_client: TestClient) -> None:
    ingest = post_pdf(db_client, "/documents/ingest", policy_pdf()).json()
    info = db_client.get("/embeddings/model").json()["model"]

    assert ingest["model"] == {k: info[k] for k in ("name", "revision", "fingerprint", "dimension")}


def test_ingest_with_no_text_stores_a_document_with_zero_chunks(db_client: TestClient) -> None:
    from tests.pdf_builders import blank_page

    body = post_pdf(db_client, "/documents/ingest", build_pdf(blank_page())).json()

    assert body["created"] is True and body["chunk_count"] == 0
    assert body["skipped_pages"] == [{"page_number": 1, "reason": "no_extractable_text", "needs_ocr": True}]
    assert db_client.get(f"/documents/{body['document_id']}").json()["chunks"] == []


# --- Duplicates ---------------------------------------------------------------------------


def test_duplicate_upload_returns_the_existing_document_without_recomputing(db_client: TestClient) -> None:
    backend = db_client.app.state.fake_backend
    pdf = policy_pdf()  # the same bytes; each build embeds a fresh random /ID
    first = post_pdf(db_client, "/documents/ingest", pdf, **TOKEN_PARAMS).json()
    calls_after_first = len(backend.prepare_calls)

    second = post_pdf(db_client, "/documents/ingest", pdf, **TOKEN_PARAMS)

    assert second.status_code == 200
    body = second.json()
    assert body["created"] is False
    assert body["document_id"] == first["document_id"]
    assert body["note"] == "Existing document returned unchanged."
    assert len(backend.prepare_calls) == calls_after_first  # no inference for the duplicate
    assert db_client.get("/documents").json()["total"] == 1


def test_duplicate_with_different_config_says_so_and_keeps_the_stored_config(db_client: TestClient) -> None:
    pdf = policy_pdf()
    post_pdf(db_client, "/documents/ingest", pdf, **TOKEN_PARAMS)

    body = post_pdf(db_client, "/documents/ingest", pdf, target_tokens=400, max_tokens=480, overlap_tokens=50).json()

    assert body["created"] is False
    assert body["config"] == TOKEN_PARAMS  # stored, not requested
    assert body["note"].startswith("Existing document returned unchanged. Requested chunking config")
    assert "'target_tokens': 400" in body["note"]


def test_ingest_stores_the_chunker_version_and_flags_a_stale_duplicate(db_client: TestClient, db_conn: psycopg.Connection) -> None:
    pdf = policy_pdf()
    first = post_pdf(db_client, "/documents/ingest", pdf).json()
    assert first["chunker_version"] == CHUNKER_VERSION
    assert db_conn.execute("SELECT chunker_version FROM documents").fetchone()["chunker_version"] == CHUNKER_VERSION

    db_conn.execute("UPDATE documents SET chunker_version = '1' WHERE id = %s", (first["document_id"],))
    body = post_pdf(db_client, "/documents/ingest", pdf).json()

    assert body["created"] is False and body["chunker_version"] == "1"
    assert f"produced by chunker version 1; this service runs version {CHUNKER_VERSION}" in body["note"]
    assert db_client.get(f"/documents/{first['document_id']}").json()["chunker_version"] == "1"


def test_delete_by_sha256_removes_exactly_those_documents_and_their_chunks(db_url: str, db_conn: psycopg.Connection) -> None:
    for sha in ("a" * 64, "b" * 64, "c" * 64):
        insert_document_with_chunks(db_conn, new_document(sha), [new_chunk(1), new_chunk(2)])
    db_conn.commit()

    found = find_documents_by_sha256s(db_conn, ["a" * 64, "b" * 64, "f" * 64])
    assert sorted(d.sha256 for d in found) == ["a" * 64, "b" * 64]  # unknown hashes are simply absent

    deleted = delete_documents_by_sha256s(db_conn, ["a" * 64, "b" * 64])

    assert sorted(d.sha256 for d in deleted) == ["a" * 64, "b" * 64]
    assert [r["sha256"] for r in db_conn.execute("SELECT sha256 FROM documents").fetchall()] == ["c" * 64]
    assert db_conn.execute("SELECT count(*) AS n FROM document_chunks").fetchone()["n"] == 2  # only c's chunks remain
    assert delete_documents_by_sha256s(db_conn, ["a" * 64]) == []  # already gone: nothing to do


def test_duplicate_embedded_by_another_model_is_flagged(db_client: TestClient, db_conn: psycopg.Connection) -> None:
    pdf = policy_pdf()
    first = post_pdf(db_client, "/documents/ingest", pdf).json()
    db_conn.execute("UPDATE documents SET model_fingerprint = %s WHERE id = %s", ("f" * 64, first["document_id"]))

    body = post_pdf(db_client, "/documents/ingest", pdf).json()

    assert body["created"] is False
    assert body["model"]["fingerprint"] == "f" * 64
    assert "differs from the one that embedded the stored document" in body["note"]


def test_concurrent_duplicate_insert_keeps_one_row(db_url: str, db_conn: psycopg.Connection) -> None:
    """Two threads race the write transaction with identical precomputed data.
    No PyMuPDF involved (its concurrency is deferred): this isolates the
    UNIQUE(sha256) race. Exactly one wins; the other sees DuplicateDocumentError."""
    db = Database(db_url)
    db.open()
    start = threading.Barrier(2)
    outcomes: list[str] = []
    lock = threading.Lock()

    def attempt() -> None:
        with db.connection() as conn:
            start.wait(5)
            try:
                insert_document_with_chunks(conn, new_document(), [new_chunk(1), new_chunk(2)])
                result = "inserted"
            except DuplicateDocumentError:
                result = "duplicate"
        with lock:
            outcomes.append(result)

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    db.close()

    assert sorted(outcomes) == ["duplicate", "inserted"]
    assert db_conn.execute("SELECT count(*) AS n FROM documents").fetchone()["n"] == 1
    assert db_conn.execute("SELECT count(*) AS n FROM document_chunks").fetchone()["n"] == 2


def test_api_handles_losing_the_race_after_the_precheck(db_client: TestClient, monkeypatch) -> None:
    """Simulate the window where the pre-check saw nothing but another request
    committed first: force the pre-check to miss, so the INSERT itself hits
    UNIQUE(sha256). The response must still be the existing row, created=false."""
    pdf = policy_pdf()
    first = post_pdf(db_client, "/documents/ingest", pdf).json()
    monkeypatch.setattr(app.api, "_find_existing", lambda db, sha: (None, None))

    body = post_pdf(db_client, "/documents/ingest", pdf).json()

    assert body["created"] is False and body["document_id"] == first["document_id"]
    assert body["note"] == "Existing document returned unchanged."
    assert db_client.get("/documents").json()["total"] == 1


# --- Transactions and constraints --------------------------------------------------------------


def test_failed_chunk_insert_rolls_back_the_document(db_url: str, db_conn: psycopg.Connection) -> None:
    with psycopg.connect(db_url, row_factory=psycopg.rows.dict_row) as conn:
        from pgvector.psycopg import register_vector

        register_vector(conn)
        with pytest.raises(DataException):  # 383 floats into VECTOR(384)
            insert_document_with_chunks(conn, new_document(), [new_chunk(1), new_chunk(2, dim=383)])
        assert find_document_by_sha(conn, "a" * 64) is None  # nothing half-written
        # the connection is still usable afterwards
        insert_document_with_chunks(conn, new_document(), [new_chunk(1)])
        conn.commit()

    assert db_conn.execute("SELECT count(*) AS n FROM documents").fetchone()["n"] == 1
    assert db_conn.execute("SELECT count(*) AS n FROM document_chunks").fetchone()["n"] == 1


def test_only_the_sha256_constraint_counts_as_a_duplicate(db_url: str, db_conn: psycopg.Connection) -> None:
    with psycopg.connect(db_url, row_factory=psycopg.rows.dict_row) as conn:
        from pgvector.psycopg import register_vector

        register_vector(conn)
        with pytest.raises(UniqueViolation) as err:  # two chunks with the same index
            insert_document_with_chunks(conn, new_document(), [new_chunk(1), new_chunk(1)])
        assert not isinstance(err.value, DuplicateDocumentError)
        assert err.value.diag.constraint_name == "document_chunks_document_id_chunk_index_key"


def test_connection_loss_during_the_write_is_a_503(db_client: TestClient, monkeypatch) -> None:
    """A psycopg OperationalError raised inside Database.connection() (here: from
    the insert itself) is mapped to 503 database_unavailable, and nothing leaks."""

    def broken(conn, document, chunks):
        raise psycopg.OperationalError("server closed the connection unexpectedly")

    monkeypatch.setattr(app.api, "insert_document_with_chunks", broken)
    response = post_pdf(db_client, "/documents/ingest", policy_pdf())

    assert response.status_code == 503
    assert response.json() == {"error": {"code": "database_unavailable", "message": "Database unavailable."}}
    assert response.headers["retry-after"] == "1"
    assert db_client.get("/documents").json()["total"] == 0


# --- Inspection ---------------------------------------------------------------------------


def test_list_and_detail(db_client: TestClient) -> None:
    a = post_pdf(db_client, "/documents/ingest", policy_pdf(), **TOKEN_PARAMS).json()
    b = post_pdf(db_client, "/documents/ingest", build_pdf(text_page("Another policy document.")), **TOKEN_PARAMS).json()

    listing = db_client.get("/documents", params={"limit": 1}).json()
    assert listing["total"] == 2 and len(listing["documents"]) == 1
    assert listing["documents"][0]["document_id"] == b["document_id"]  # newest first
    assert "chunks" not in listing["documents"][0]

    detail = db_client.get(f"/documents/{a['document_id']}").json()
    assert detail["document_id"] == a["document_id"]
    assert [c["index"] for c in detail["chunks"]] == list(range(1, a["chunk_count"] + 1))
    assert all(c["embedding"] is None for c in detail["chunks"])
    assert detail["chunks"][0]["heuristic_headings"][0]["text"] == "1. Income Requirements"


def test_unknown_document_is_404(db_client: TestClient) -> None:
    response = db_client.get(f"/documents/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


# --- Startup checks and migrations ---------------------------------------------------------------


def test_migrations_are_idempotent(db_url: str) -> None:
    assert apply_migrations(db_url) == []  # the session fixture already applied them


def test_startup_refuses_an_unexpected_schema_version(db_url: str, db_conn: psycopg.Connection) -> None:
    db_conn.execute("INSERT INTO schema_migrations (version) VALUES (999)")
    try:
        with pytest.raises(DatabaseSchemaError, match="version 999"):
            Database(db_url).open()
    finally:
        db_conn.execute("DELETE FROM schema_migrations WHERE version = 999")

    db = Database(db_url)
    db.open()  # back to normal
    db.close()


def test_pooled_connections_have_the_vector_adapter(db_url: str, db_conn: psycopg.Connection) -> None:
    db = Database(db_url)
    db.open()
    try:
        with db.connection() as conn:
            insert_document_with_chunks(conn, new_document(), [new_chunk(1)])
            conn.commit()
            row = conn.execute("SELECT embedding FROM document_chunks").fetchone()
            raw = conn.execute("SELECT embedding::text AS t FROM document_chunks").fetchone()["t"]
        # with the adapter registered the column is a pgvector Vector, not the raw text form
        assert isinstance(row["embedding"], Vector) and row["embedding"].dimensions() == 384
        assert np.array_equal(vector_to_numpy(row["embedding"]), unit(1))
        assert raw.startswith("[") and isinstance(raw, str)
    finally:
        db.close()


def test_rebuilt_pdf_with_a_new_id_is_a_different_document(db_client: TestClient) -> None:
    """Duplicate detection is byte-exact by design: the same content re-saved
    with a different PDF /ID (or metadata) hashes differently and is stored again."""
    first = post_pdf(db_client, "/documents/ingest", policy_pdf()).json()
    second = post_pdf(db_client, "/documents/ingest", policy_pdf()).json()

    assert first["sha256"] != second["sha256"]
    assert second["created"] is True
    assert db_client.get("/documents").json()["total"] == 2
