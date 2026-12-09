"""Deterministic correctness of POST /retrieval/search and the search SQL,
against the real PostgreSQL + pgvector test database (pytest -m db) with the
fake 384-d model. Semantic quality is NOT asserted here: see
tests/test_retrieval_model.py (pytest -m model_db) for the smoke report."""

import threading
import uuid

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

import app.api
import app.repository
from app.db import Database
from app.inference import InferenceGate
from app.main import create_app
from app.repository import NewChunk, NewDocument, insert_document_with_chunks, search
from tests.fake_embedding import fake_model
from tests.pdf_builders import build_pdf, text_page

pytestmark = pytest.mark.db

FAKE_FP = "0" * 64  # the fake model's fingerprint
OTHER_FP = "f" * 64


def basis(i: int, dim: int = 384) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


def mix(*parts: tuple[int, float], dim: int = 384) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for i, w in parts:
        v[i] = w
    return v / np.linalg.norm(v)


def store(conn: psycopg.Connection, sha: str, vectors: list[np.ndarray], fingerprint: str = FAKE_FP, filename: str = "x.pdf") -> uuid.UUID:
    doc = NewDocument(
        sha256=sha, filename=filename, byte_size=1, page_count=1,
        chunking={"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50}, chunker_version="2",
        skipped_pages=[], ocr_flagged_pages=[], model_name="fake", model_revision=None,
        model_fingerprint=fingerprint, embedding_dimension=384,
    )
    chunks = [
        NewChunk(chunk_index=i + 1, text=f"{filename} chunk {i + 1}", token_count=5, page_start=1, page_end=1,
                 segments=[], headings=[], embedding=v)
        for i, v in enumerate(vectors)
    ]
    return insert_document_with_chunks(conn, doc, chunks).id


def post_search(client: TestClient, **body):
    return client.post("/retrieval/search", json=body)


# --- SQL ranking with hand-built vectors -------------------------------------------------------


def test_exact_cosine_ranking_and_scores(db_conn: psycopg.Connection) -> None:
    doc = store(db_conn, "a" * 64, [basis(0), basis(1), mix((0, 0.6), (1, 0.8))])

    result = search(db_conn, mix((0, 1.0), (1, 0.0)), FAKE_FP, top_k=3)

    assert [h.chunk_index for h in result.hits] == [1, 3, 2]
    assert [round(h.score, 6) for h in result.hits] == [1.0, 0.6, 0.0]
    assert all(h.document_id == doc for h in result.hits)
    assert result.counts == app.repository.CorpusCounts(compatible_documents=1, incompatible_documents=0, candidate_chunks=3)


def test_ties_are_ordered_by_document_id_then_chunk_index(db_conn: psycopg.Connection) -> None:
    # Identical vectors in two documents and twice within one: ties everywhere.
    first = store(db_conn, "a" * 64, [basis(5), basis(5)])
    second = store(db_conn, "b" * 64, [basis(5)])
    expected = sorted([(first, 1), (first, 2), (second, 1)])  # UUIDs compare as values

    for _ in range(3):  # deterministic across repeated calls
        result = search(db_conn, basis(5), FAKE_FP, top_k=3)
        assert [(h.document_id, h.chunk_index) for h in result.hits] == expected
        assert all(round(h.score, 6) == 1.0 for h in result.hits)


def test_top_k_limits_results_but_not_the_candidate_count(db_conn: psycopg.Connection) -> None:
    store(db_conn, "a" * 64, [basis(i) for i in range(6)])

    result = search(db_conn, basis(2), FAKE_FP, top_k=2)

    assert len(result.hits) == 2 and result.hits[0].chunk_index == 3
    assert result.counts.candidate_chunks == 6


def test_only_the_loaded_models_vectors_are_compared(db_conn: psycopg.Connection) -> None:
    store(db_conn, "a" * 64, [basis(0)], fingerprint=FAKE_FP)
    store(db_conn, "b" * 64, [basis(0), basis(1)], fingerprint=OTHER_FP)  # perfect matches, wrong model

    result = search(db_conn, basis(0), FAKE_FP, top_k=5)

    assert len(result.hits) == 1 and result.hits[0].filename == "x.pdf"
    assert result.counts == app.repository.CorpusCounts(compatible_documents=1, incompatible_documents=1, candidate_chunks=1)


def test_document_filter_restricts_candidates_and_counts(db_conn: psycopg.Connection) -> None:
    keep = store(db_conn, "a" * 64, [basis(0), basis(1)])
    store(db_conn, "b" * 64, [basis(0)])
    store(db_conn, "c" * 64, [basis(0)], fingerprint=OTHER_FP)

    result = search(db_conn, basis(0), FAKE_FP, top_k=5, document_ids=[keep])

    assert [(h.document_id, h.chunk_index) for h in result.hits] == [(keep, 1), (keep, 2)]
    assert result.counts == app.repository.CorpusCounts(compatible_documents=1, incompatible_documents=0, candidate_chunks=2)


def test_unknown_document_ids_are_reported_not_searched(db_conn: psycopg.Connection) -> None:
    keep = store(db_conn, "a" * 64, [basis(0)])
    ghost = uuid.uuid4()

    result = search(db_conn, basis(0), FAKE_FP, top_k=5, document_ids=[keep, ghost])

    assert result.missing_document_ids == [ghost] and result.hits == []


def test_search_runs_in_one_repeatable_read_read_only_snapshot(db_conn: psycopg.Connection, monkeypatch) -> None:
    seen: dict[str, object] = {}
    real = app.repository._search_in_snapshot

    def probe(conn, *args):
        seen["isolation"] = conn.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"]
        seen["read_only"] = conn.execute("SHOW transaction_read_only").fetchone()["transaction_read_only"]
        seen["in_transaction"] = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
        return real(conn, *args)

    monkeypatch.setattr(app.repository, "_search_in_snapshot", probe)
    with psycopg.connect(db_conn.info.dsn, password=db_conn.info.password, row_factory=psycopg.rows.dict_row) as conn:
        from pgvector.psycopg import register_vector

        register_vector(conn)
        search(conn, basis(0), FAKE_FP, top_k=1)
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE  # committed/closed afterwards

    assert seen == {"isolation": "repeatable read", "read_only": "on", "in_transaction": True}


# --- Endpoint -------------------------------------------------------------------------------


def test_empty_database_gives_empty_results_and_zero_counts(db_client: TestClient) -> None:
    response = post_search(db_client, query="refund policy")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["results"] == []
    assert body["corpus"] == {"compatible_documents": 0, "incompatible_documents": 0, "candidate_chunks": 0}
    assert body["top_k"] == 5 and body["document_ids"] is None
    assert body["model"]["fingerprint"] == FAKE_FP
    assert body["query_token_count"] > 0


def test_incompatible_corpus_is_reported_not_searched(db_client: TestClient, db_conn: psycopg.Connection) -> None:
    store(db_conn, "a" * 64, [basis(0)], fingerprint=OTHER_FP)

    body = post_search(db_client, query="refund policy").json()

    assert body["results"] == []
    assert body["corpus"] == {"compatible_documents": 0, "incompatible_documents": 1, "candidate_chunks": 0}


def test_results_carry_the_stored_chunk_and_document_fields(db_client: TestClient) -> None:
    pdf = build_pdf(text_page("Refunds are allowed within thirty days. Sale items are excluded."))
    ingested = db_client.post("/documents/ingest", params={"target_tokens": 16, "max_tokens": 20, "overlap_tokens": 4},
                              files={"file": ("refunds.pdf", pdf, "application/pdf")}).json()
    stored = db_client.get(f"/documents/{ingested['document_id']}").json()["chunks"]

    body = post_search(db_client, query="refund", top_k=10).json()

    assert body["corpus"] == {"compatible_documents": 1, "incompatible_documents": 0, "candidate_chunks": len(stored)}
    assert [h["rank"] for h in body["results"]] == list(range(1, len(stored) + 1))
    scores = [h["score"] for h in body["results"]]
    assert scores == sorted(scores, reverse=True) and all(-1.0 <= s <= 1.0 for s in scores)
    by_id = {c["chunk_id"]: c for c in stored}
    for hit in body["results"]:
        chunk = by_id[hit["chunk_id"]]
        for key in ("index", "text", "token_count", "page_start", "page_end", "segments", "heuristic_headings"):
            assert hit[key] == chunk[key], key
        assert hit["document"] == {"filename": "refunds.pdf", "sha256": ingested["sha256"], "created_at": ingested["created_at"]}
    assert post_search(db_client, query="refund", top_k=10).json()["results"] == body["results"]  # deterministic


def test_document_ids_filter_and_validation(db_client: TestClient, db_conn: psycopg.Connection) -> None:
    keep = store(db_conn, "a" * 64, [basis(0)])
    store(db_conn, "b" * 64, [basis(1)])

    filtered = post_search(db_client, query="refund", document_ids=[str(keep)]).json()
    assert filtered["document_ids"] == [str(keep)]
    assert [h["document_id"] for h in filtered["results"]] == [str(keep)]
    assert filtered["corpus"]["compatible_documents"] == 1

    empty_list = post_search(db_client, query="refund", document_ids=[])
    assert empty_list.status_code == 422  # rejected, never "search everything"

    ghost = str(uuid.uuid4())
    unknown = post_search(db_client, query="refund", document_ids=[str(keep), ghost])
    assert unknown.status_code == 422
    assert unknown.json()["error"] == {"code": "unknown_document_ids", "message": f"Unknown document ids: {ghost}."}

    assert post_search(db_client, query="refund", document_ids=["not-a-uuid"]).status_code == 422
    assert post_search(db_client, query="refund", document_ids=[str(uuid.uuid4()) for _ in range(101)]).status_code == 422


@pytest.mark.parametrize("body", [{"query": "x", "top_k": 0}, {"query": "x", "top_k": 51}, {"query": "x", "top_k": "five"}, {}])
def test_bad_top_k_or_missing_query_is_422(db_client: TestClient, body: dict) -> None:
    assert post_search(db_client, **body).status_code == 422


def test_empty_and_oversized_queries_reuse_the_embedding_errors(db_client: TestClient) -> None:
    empty = post_search(db_client, query="   ")
    assert (empty.status_code, empty.json()["error"]["code"]) == (422, "empty_query")

    long = post_search(db_client, query=" ".join(["word"] * 503))
    assert (long.status_code, long.json()["error"]["code"]) == (422, "query_too_long")


def test_no_database_connection_is_held_during_inference(db_client: TestClient) -> None:
    backend = db_client.app.state.fake_backend
    db: Database = db_client.app.state.db
    observed: list[tuple[int, int]] = []
    real_forward = backend.forward

    def spying_forward(features):
        stats = db.pool.get_stats()
        observed.append((stats["pool_size"], stats["pool_available"]))
        return real_forward(features)

    backend.forward = spying_forward
    assert post_search(db_client, query="refund").status_code == 200

    assert observed, "forward pass did not run"
    size, available = observed[0]
    assert size >= 1 and available == size  # every pooled connection was free while embedding


def test_search_goes_through_the_inference_gate(db_url: str, db_conn: psycopg.Connection) -> None:
    model, backend = fake_model(dim=384, max_tokens=512)
    backend.forward_delay = 0.4
    app_ = create_app(model_loader=lambda: model, inference_gate=InferenceGate(max_waiting=0, wait_timeout=5), database=db_url, elasticsearch=None)
    statuses: list[int] = []
    with TestClient(app_) as client:
        threads = [threading.Thread(target=lambda: statuses.append(post_search(client, query="refund").status_code)) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)

    assert sorted(statuses) == [200, 503, 503]
    assert backend.max_concurrent == 1


def test_database_failure_after_embedding_is_a_503(db_client: TestClient, monkeypatch) -> None:
    def broken(conn, *args, **kwargs):
        raise psycopg.OperationalError("server closed the connection unexpectedly")

    monkeypatch.setattr(app.api, "search", broken)
    response = post_search(db_client, query="refund")

    assert response.status_code == 503
    assert response.json() == {"error": {"code": "database_unavailable", "message": "Database unavailable."}}
    assert response.headers["retry-after"] == "1"


def test_search_without_a_database_is_503(client: TestClient) -> None:
    response = post_search(client, query="refund")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "database_unavailable"
