"""POST /retrieval/keyword against the real PostgreSQL test database with a
fake Elasticsearch client: ranking order and scores come from the fake, every
field comes from PostgreSQL (pytest -m db). The real node is exercised in
tests/test_keyword_index_es.py (pytest -m es)."""

import uuid

import psycopg
import pytest
from elastic_transport import ConnectionError as EsConnectionError
from elasticsearch import ApiError, NotFoundError
from fastapi.testclient import TestClient

from app.keyword_index import MAPPING_FINGERPRINT, KeywordIndex, search_body
from app.main import create_app
from app.repository import fetch_chunks_by_ids, iter_index_rows, keyword_corpus_counts
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.pdf_builders import build_pdf, text_page
from tests.test_keyword_search import FakeSearchClient, api_error
from tests.test_retrieval import basis, store

pytestmark = pytest.mark.db

INDEX = "credence_chunks_test"


def chunk_ids(conn: psycopg.Connection, document_id: uuid.UUID) -> list[uuid.UUID]:
    rows = conn.execute("SELECT id FROM document_chunks WHERE document_id = %s ORDER BY chunk_index", (document_id,)).fetchall()
    return [r["id"] for r in rows]


@pytest.fixture
def keyword_client(db_url: str, db_conn: psycopg.Connection):
    """App on the test database with a fake Elasticsearch client the test fills in."""
    fake = FakeSearchClient()
    model, _ = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex(fake, INDEX))
    with TestClient(app, client=LOOPBACK_CLIENT) as client:
        client.fake = fake
        yield client


def post(client: TestClient, **body):
    return client.post("/retrieval/keyword", json=body)


def test_hits_keep_elasticsearch_order_and_scores_while_stale_ids_are_dropped(keyword_client: TestClient, db_conn) -> None:
    a = store(db_conn, "a" * 64, [basis(0), basis(1), basis(2)], filename="a.pdf")
    b = store(db_conn, "b" * 64, [basis(3)], filename="b.pdf")
    a_ids, b_ids = chunk_ids(db_conn, a), chunk_ids(db_conn, b)
    ghost = str(uuid.uuid4())  # indexed once, deleted from PostgreSQL since
    fake = keyword_client.fake
    fake.hits = [(str(a_ids[2]), 9.1), (str(b_ids[0]), 4.0), (ghost, 3.9), (str(a_ids[0]), 3.9)]
    fake.total, fake.counts = 7, {"all": 11, "filtered": 11}

    body = post(keyword_client, query="processing fee", top_k=4).json()

    assert [h["chunk_id"] for h in body["results"]] == [str(a_ids[2]), str(b_ids[0]), str(a_ids[0])]  # ES order, not PG order
    assert [h["rank"] for h in body["results"]] == [1, 2, 3]  # renumbered after the stale drop
    assert [h["score"] for h in body["results"]] == [9.1, 4.0, 3.9]
    assert [h["index"] for h in body["results"]] == [3, 1, 1]
    assert [h["document"]["filename"] for h in body["results"]] == ["a.pdf", "b.pdf", "a.pdf"]
    assert body["corpus"] == {"documents": 2, "stored_chunks": 4, "indexed_chunks": 11, "index_total_chunks": 11,
                              "matching_hits": 7, "stale_hits_dropped": 1}
    assert body["index"] == {"name": INDEX, "analyzer": "english", "fields": ["text", "headings^2"], "mapping_fingerprint": MAPPING_FINGERPRINT}
    assert body["strategy"] == "bm25" and body["top_k"] == 4 and body["document_ids"] is None


def test_document_filter_is_a_terms_filter_and_the_counts_follow_it(keyword_client: TestClient, db_conn) -> None:
    keep = store(db_conn, "a" * 64, [basis(0), basis(1)])
    store(db_conn, "b" * 64, [basis(2)])
    fake = keyword_client.fake
    fake.hits, fake.counts = [(str(chunk_ids(db_conn, keep)[1]), 2.0)], {"all": 3, "filtered": 2}

    body = post(keyword_client, query="fee", document_ids=[str(keep)]).json()

    assert fake.calls[0] == ("search", INDEX, search_body("fee", 5, [keep]))
    assert fake.calls[0][2]["query"]["bool"]["filter"] == [{"terms": {"document_id": [str(keep)]}}]
    assert fake.calls[1][2] == {"query": {"terms": {"document_id": [str(keep)]}}} and fake.calls[2][2] == {"query": {"match_all": {}}}
    assert body["corpus"] == {"documents": 1, "stored_chunks": 2, "indexed_chunks": 2, "index_total_chunks": 3, "matching_hits": 1, "stale_hits_dropped": 0}
    assert body["document_ids"] == [str(keep)]


def test_validation_mirrors_semantic_search_and_never_reaches_elasticsearch(keyword_client: TestClient, db_conn) -> None:
    keep = store(db_conn, "a" * 64, [basis(0)])
    ghost = str(uuid.uuid4())

    assert post(keyword_client, query="fee", document_ids=[]).status_code == 422
    unknown = post(keyword_client, query="fee", document_ids=[str(keep), ghost])
    assert unknown.status_code == 422
    assert unknown.json()["error"] == {"code": "unknown_document_ids", "message": f"Unknown document ids: {ghost}."}
    blank = post(keyword_client, query=" \n ")
    assert (blank.status_code, blank.json()["error"]["code"]) == (422, "empty_query")
    assert post(keyword_client, query="fee", document_ids=["nope"]).status_code == 422
    assert post(keyword_client, query="fee", top_k=0).status_code == 422
    assert post(keyword_client, query="fee", document_ids=[str(uuid.uuid4()) for _ in range(101)]).status_code == 422
    assert keyword_client.fake.calls == []


def test_long_queries_are_not_token_limited(keyword_client: TestClient) -> None:
    """503 words would be query_too_long for the embedding path; BM25 has no such budget."""
    response = post(keyword_client, query=" ".join(["word"] * 503))
    assert response.status_code == 200 and response.json()["results"] == []


@pytest.mark.parametrize("exc,status,code,message", [
    (api_error(NotFoundError, 404, "index_not_found_exception"), 503, "keyword_index_missing", "Keyword index missing; start the outbox worker and run backfill."),
    (EsConnectionError("refused"), 503, "keyword_search_unavailable", "Keyword search unavailable."),
    (api_error(ApiError, 500, "search_phase_execution_exception"), 500, "keyword_search_error", "Internal keyword search error."),
])
def test_elasticsearch_failures_are_controlled_responses(keyword_client: TestClient, exc, status, code, message) -> None:
    keyword_client.fake.fail = exc

    response = post(keyword_client, query="fee")

    assert response.status_code == status
    assert response.json() == {"error": {"code": code, "message": message}}
    if status == 503:
        assert response.headers["retry-after"] == "1"


def test_results_carry_exactly_the_stored_chunk_fields(keyword_client: TestClient) -> None:
    pdf = build_pdf(text_page("Refunds are allowed within thirty days. Sale items are excluded."))
    ingested = keyword_client.post("/documents/ingest", params={"target_tokens": 16, "max_tokens": 20, "overlap_tokens": 4},
                                   files={"file": ("refunds.pdf", pdf, "application/pdf")}).json()
    stored = keyword_client.get(f"/documents/{ingested['document_id']}").json()["chunks"]
    keyword_client.fake.hits = [(c["chunk_id"], float(10 - i)) for i, c in enumerate(reversed(stored))]

    body = post(keyword_client, query="refund", top_k=10).json()

    assert [h["chunk_id"] for h in body["results"]] == [c["chunk_id"] for c in reversed(stored)]
    by_id = {c["chunk_id"]: c for c in stored}
    for hit in body["results"]:
        chunk = by_id[hit["chunk_id"]]
        for key in ("index", "text", "token_count", "page_start", "page_end", "segments", "heuristic_headings"):
            assert hit[key] == chunk[key], key
        assert hit["document"] == {"filename": "refunds.pdf", "sha256": ingested["sha256"], "created_at": ingested["created_at"]}
    assert body["corpus"]["stored_chunks"] == len(stored) and body["corpus"]["stale_hits_dropped"] == 0


def test_no_database_connection_is_held_while_elasticsearch_is_queried(keyword_client: TestClient, db_conn) -> None:
    store(db_conn, "a" * 64, [basis(0)])
    db = keyword_client.app.state.db
    observed = []
    real_search = keyword_client.fake.search

    def spying_search(**kwargs):
        stats = db.pool.get_stats()
        observed.append((stats["pool_size"], stats["pool_available"]))
        return real_search(**kwargs)

    keyword_client.fake.search = spying_search
    assert post(keyword_client, query="fee").status_code == 200
    size, available = observed[0]
    assert size >= 1 and available == size


# --- repository helpers used by the indexing script -------------------------------------------------


def test_index_rows_stream_in_document_order_with_heading_texts(db_conn) -> None:
    a = store(db_conn, "a" * 64, [basis(0), basis(1)], filename="a.pdf")
    b = store(db_conn, "b" * 64, [basis(2)], filename="b.pdf")
    db_conn.execute("UPDATE document_chunks SET headings = %s WHERE document_id = %s AND chunk_index = 2",
                    (psycopg.types.json.Jsonb([{"text": "Manual", "level": 1}, {"text": "1.2 Fees", "level": 2}]), a))

    with db_conn.transaction():
        rows = list(iter_index_rows(db_conn, None, batch_size=1))
    with db_conn.transaction():
        only_b = list(iter_index_rows(db_conn, ["b" * 64], batch_size=10))

    assert [(r.document_id, r.chunk_index) for r in rows] == sorted([(a, 1), (a, 2), (b, 1)])
    by_key = {(r.document_id, r.chunk_index): r for r in rows}
    assert by_key[(a, 2)].headings == ["Manual", "1.2 Fees"] and by_key[(a, 1)].headings == []
    assert (by_key[(a, 1)].filename, by_key[(a, 1)].sha256, by_key[(a, 1)].chunker_version, by_key[(a, 1)].model_fingerprint) == ("a.pdf", "a" * 64, "2", "0" * 64)
    assert [r.document_id for r in only_b] == [b]

    hydrated = fetch_chunks_by_ids(db_conn, [r.chunk_id for r in rows] + [uuid.uuid4()])
    assert set(hydrated) == {r.chunk_id for r in rows}
    assert keyword_corpus_counts(db_conn, None) == keyword_corpus_counts(db_conn, [a, b])
    assert keyword_corpus_counts(db_conn, [b]).stored_chunks == 1 and fetch_chunks_by_ids(db_conn, []) == {}
