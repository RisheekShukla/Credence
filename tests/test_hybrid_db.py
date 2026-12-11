"""POST /retrieval/hybrid against the test database with the fake model and a
fake Elasticsearch client (pytest -m db): the fused order and contributions
follow from the two single-strategy responses; stale keyword ids are dropped
before ranking; degraded behaviour is limited to the expected availability
failures; the existing endpoints are untouched."""

import uuid

import psycopg
import pytest
from elastic_transport import ConnectionError as EsConnectionError
from elasticsearch import NotFoundError
from fastapi.testclient import TestClient

from app.fusion import RankedCandidate, rrf
from app.keyword_index import KeywordIndex
from app.main import create_app
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.test_keyword_search import FakeSearchClient, api_error
from tests.test_keyword_search_db import INDEX, chunk_ids
from tests.test_retrieval import basis, store

pytestmark = pytest.mark.db


@pytest.fixture
def hybrid_client(db_url: str, db_conn: psycopg.Connection):
    fake = FakeSearchClient()
    model, _ = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex(fake, INDEX))
    with TestClient(app, client=LOOPBACK_CLIENT) as client:
        client.fake = fake
        yield client


def hybrid(client: TestClient, **body):
    return client.post("/retrieval/hybrid", json=body)


def corpus(db_conn: psycopg.Connection) -> tuple[uuid.UUID, uuid.UUID, list[uuid.UUID], list[uuid.UUID]]:
    a = store(db_conn, "a" * 64, [basis(0), basis(1), basis(2)], filename="a.pdf")
    b = store(db_conn, "b" * 64, [basis(3), basis(4)], filename="b.pdf")
    return a, b, chunk_ids(db_conn, a), chunk_ids(db_conn, b)


def test_fused_order_and_contributions_follow_from_the_two_strategies(hybrid_client: TestClient, db_conn) -> None:
    a, b, a_ids, b_ids = corpus(db_conn)
    fake = hybrid_client.fake
    fake.hits = [(str(b_ids[1]), 12.0), (str(a_ids[0]), 9.5), (str(a_ids[2]), 3.1)]
    fake.total, fake.counts = 3, {"all": 5, "filtered": 5}

    semantic = hybrid_client.post("/retrieval/search", json={"query": "refund policy", "top_k": 20}).json()
    body = hybrid(hybrid_client, query="refund policy", top_k=5, candidate_depth=20, rrf_k=60).json()

    # Expected fusion, computed independently with the pure module from the two single-strategy lists.
    sem = [RankedCandidate(uuid.UUID(h["chunk_id"]), h["score"]) for h in semantic["results"]]
    kw = [RankedCandidate(uuid.UUID(i), s) for i, s in fake.hits]
    rows = {uuid.UUID(h["chunk_id"]): (h["document_id"], h["index"]) for h in semantic["results"]}
    expected = rrf({"semantic": sem, "keyword": kw}, 60, tie_break=lambda c: rows[c])
    assert [h["chunk_id"] for h in body["results"]] == [str(f.chunk_id) for f in expected[:5]]
    assert [h["rank"] for h in body["results"]] == [1, 2, 3, 4, 5]
    assert [h["score"] for h in body["results"]] == pytest.approx([f.score for f in expected[:5]])
    assert body["fusion"] == {"method": "rrf", "k": 60, "candidate_depth": 20, "fused_candidates": 5, "both_strategies": 3, "model_fingerprint_filter": True}

    top = body["results"][0]
    assert set(top["contributions"]) == {"semantic", "keyword"}
    for name in ("semantic", "keyword"):
        c = top["contributions"][name]
        if c is not None:
            assert c["rrf"] == pytest.approx(1 / (60 + c["rank"]))
    assert top["score"] == pytest.approx(sum(c["rrf"] for c in top["contributions"].values() if c))
    semantic_only = [h for h in body["results"] if h["contributions"]["keyword"] is None]
    assert len(semantic_only) == 2 and all(h["contributions"]["semantic"]["rank"] >= 1 for h in semantic_only)

    # Every hit carries the stored chunk and document fields, not just ids.
    detail = {c["chunk_id"]: c for c in hybrid_client.get(f"/documents/{a}").json()["chunks"]}
    hit = next(h for h in body["results"] if h["document_id"] == str(a))
    assert hit["text"] == detail[hit["chunk_id"]]["text"] and hit["document"]["filename"] == "a.pdf"
    assert body["degraded"] is False and body["strategies"]["semantic"] == {
        **body["strategies"]["semantic"], "status": "ok", "candidates": 5, "requested_depth": 20, "query_token_count": semantic["query_token_count"]}
    kwb = body["strategies"]["keyword"]
    assert (kwb["status"], kwb["candidates"], kwb["stale_hits_dropped"], kwb["error_code"]) == ("ok", 3, 0, None)
    assert kwb["corpus"] == {"documents": 2, "stored_chunks": 5, "indexed_chunks": 5, "index_total_chunks": 5, "matching_hits": 3, "stale_hits_dropped": 0}
    assert kwb["latency_ms"] >= 0 and body["strategies"]["semantic"]["latency_ms"] > 0

    # The keyword request carried the document filter semantics of hybrid: a model fingerprint term.
    search_call = next(c for c in fake.calls if c[0] == "search")
    filters = search_call[2]["query"]["bool"]["filter"]
    assert {"term": {"model_fingerprint": semantic["model"]["fingerprint"]}} in filters and search_call[2]["size"] == 20

    assert hybrid(hybrid_client, query="refund policy", top_k=5).json()["results"] == body["results"]  # deterministic


def test_stale_and_duplicate_keyword_ids_are_removed_before_ranks_are_assigned(hybrid_client: TestClient, db_conn) -> None:
    a, b, a_ids, b_ids = corpus(db_conn)
    ghost = str(uuid.uuid4())
    fake = hybrid_client.fake
    fake.hits = [(ghost, 30.0), (str(b_ids[0]), 20.0), (str(b_ids[0]), 19.0), (str(a_ids[1]), 5.0)]
    fake.total = 4

    body = hybrid(hybrid_client, query="refund", top_k=10).json()

    kw = body["strategies"]["keyword"]
    assert (kw["candidates"], kw["stale_hits_dropped"], kw["corpus"]["stale_hits_dropped"]) == (2, 1, 1)
    by_id = {h["chunk_id"]: h for h in body["results"]}
    assert by_id[str(b_ids[0])]["contributions"]["keyword"]["rank"] == 1  # not 2: the stale ghost never held a rank
    assert by_id[str(b_ids[0])]["contributions"]["keyword"]["score"] == 20.0  # first copy wins
    assert by_id[str(a_ids[1])]["contributions"]["keyword"]["rank"] == 2
    assert ghost not in by_id


def test_top_k_never_fetches_deeper_than_candidate_depth(hybrid_client: TestClient, db_conn) -> None:
    corpus(db_conn)
    hybrid_client.fake.hits = []
    body = hybrid(hybrid_client, query="refund", top_k=50, candidate_depth=2).json()
    assert body["fusion"]["fused_candidates"] == 2 and len(body["results"]) == 2  # 5 stored chunks, depth 2, top_k 50
    assert body["strategies"]["semantic"]["candidates"] == 2 and body["strategies"]["semantic"]["corpus"]["candidate_chunks"] == 5
    assert hybrid(hybrid_client, query="refund", candidate_depth=0).status_code == 422
    assert hybrid(hybrid_client, query="refund", candidate_depth=101).status_code == 422
    assert hybrid(hybrid_client, query="refund", rrf_k=0).status_code == 422


@pytest.mark.parametrize("failure, status", [
    (EsConnectionError("connection refused"), "unavailable"),
    (api_error(NotFoundError, 404, "index_not_found_exception"), "index_missing"),
])
def test_expected_elasticsearch_failures_degrade_to_semantic_only(hybrid_client: TestClient, db_conn, failure, status) -> None:
    corpus(db_conn)
    hybrid_client.fake.fail = failure

    body = hybrid(hybrid_client, query="refund", top_k=3).json()

    assert body["degraded"] is True and body["strategies"]["keyword"]["status"] == status
    assert body["strategies"]["keyword"]["candidates"] == 0 and body["strategies"]["keyword"]["corpus"] is None
    assert body["strategies"]["keyword"]["error_code"] in ("keyword_search_unavailable", "keyword_index_missing")
    assert body["fusion"]["both_strategies"] == 0 and len(body["results"]) == 3
    assert all(h["contributions"]["keyword"] is None and h["contributions"]["semantic"]["rank"] == h["rank"] for h in body["results"])
    assert [h["score"] for h in body["results"]] == pytest.approx([1 / 61, 1 / 62, 1 / 63])

    strict = hybrid(hybrid_client, query="refund", top_k=3, allow_degraded=False)
    assert strict.status_code == 503 and strict.json()["error"]["code"] == body["strategies"]["keyword"]["error_code"]


def test_unexpected_errors_are_never_degraded(hybrid_client: TestClient, db_conn) -> None:
    corpus(db_conn)
    hybrid_client.fake.fail = ZeroDivisionError("bug in the client wrapper")
    with pytest.raises(ZeroDivisionError):  # surfaces as a server error (TestClient re-raises), never as a degraded 200
        hybrid(hybrid_client, query="refund")

    from elasticsearch import ApiError
    hybrid_client.fake.fail = api_error(ApiError, 400, "search_phase_execution_exception")
    response = hybrid(hybrid_client, query="refund")
    assert response.status_code == 500 and response.json()["error"]["code"] == "keyword_search_error"  # a 500, not a degraded 200


def test_not_configured_is_a_degraded_status_too(db_url: str, db_conn) -> None:
    corpus(db_conn)
    model, _ = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=None)
    with TestClient(app, client=LOOPBACK_CLIENT) as client:
        body = hybrid(client, query="refund", top_k=2).json()
        assert body["degraded"] is True and body["strategies"]["keyword"]["status"] == "not_configured"
        assert body["strategies"]["keyword"]["error_message"] == "Keyword search is not configured (ELASTICSEARCH_URL unset)."
        assert hybrid(client, query="refund", allow_degraded=False).status_code == 503


def test_validation_and_filter_errors_match_the_other_endpoints(hybrid_client: TestClient, db_conn) -> None:
    a, b, _, _ = corpus(db_conn)
    hybrid_client.fake.hits = []
    assert hybrid(hybrid_client, query="   ").json()["error"]["code"] == "empty_query"
    assert hybrid(hybrid_client, query="x", document_ids=[]).status_code == 422
    ghost = str(uuid.uuid4())
    unknown = hybrid(hybrid_client, query="x", document_ids=[str(a), ghost])
    assert unknown.status_code == 422 and unknown.json()["error"] == {"code": "unknown_document_ids", "message": f"Unknown document ids: {ghost}."}
    assert hybrid(hybrid_client, query=" ".join(["word"] * 503)).status_code == 422  # the semantic token budget still applies
    filtered = hybrid(hybrid_client, query="x", document_ids=[str(b)]).json()
    assert {h["document_id"] for h in filtered["results"]} == {str(b)} and filtered["strategies"]["semantic"]["corpus"]["compatible_documents"] == 1
    assert filtered["strategies"]["keyword"]["corpus"]["documents"] == 1
    assert "/retrieval/hybrid" in hybrid_client.get("/openapi.json").json()["paths"]
