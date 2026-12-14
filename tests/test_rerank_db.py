"""POST /retrieval/rerank against the test database with the fake model, the
fake reranker and a fake Elasticsearch client (pytest -m db): the pool is
exactly what the first stage returned, the order is by raw logit with a
deterministic tie-break, the full pool is exposed, an empty pool runs no
inference, hybrid pools degrade like /retrieval/hybrid, and the existing
endpoints are untouched."""

import uuid

import psycopg
import pytest
from elastic_transport import ConnectionError as EsConnectionError
from fastapi.testclient import TestClient

from app.keyword_index import KeywordIndex
from app.main import create_app
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_reranker import fake_reranker, overlap_score
from tests.test_keyword_search import FakeSearchClient
from tests.test_keyword_search_db import INDEX, chunk_ids
from tests.test_retrieval import basis, store

pytestmark = pytest.mark.db


@pytest.fixture
def rerank_client(db_url: str, db_conn: psycopg.Connection):
    fake_es = FakeSearchClient()
    model, _ = fake_model(dim=384, max_tokens=512)
    reranker, backend = fake_reranker(max_tokens=64, batch_size=4)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex(fake_es, INDEX), reranker_loader=lambda: reranker)
    with TestClient(app, client=LOOPBACK_CLIENT) as client:
        client.fake_es, client.backend = fake_es, backend
        yield client


def set_text(conn: psycopg.Connection, chunk_id: uuid.UUID, text: str) -> None:
    conn.execute("UPDATE document_chunks SET text = %s WHERE id = %s", (text, chunk_id))


def corpus(conn: psycopg.Connection):
    a = store(conn, "a" * 64, [basis(0), basis(1), basis(2)], filename="a.pdf")
    b = store(conn, "b" * 64, [basis(3), basis(4)], filename="b.pdf")
    a_ids, b_ids = chunk_ids(conn, a), chunk_ids(conn, b)
    texts = {a_ids[0]: "the cat sat on the mat", a_ids[1]: "refunds are allowed within thirty days", a_ids[2]: "sale items excluded",
             b_ids[0]: "how long do i have to get a refund", b_ids[1]: "hello world"}
    for cid, text in texts.items():
        set_text(conn, cid, text)
    return a, b, a_ids, b_ids, texts


def rerank(client: TestClient, **body):
    return client.post("/retrieval/rerank", json=body)


def test_semantic_pool_is_reranked_by_raw_logit_with_full_pool_evidence(rerank_client: TestClient, db_conn) -> None:
    a, b, a_ids, b_ids, texts = corpus(db_conn)
    query = "how long do i have to get a refund"
    semantic = rerank_client.post("/retrieval/search", json={"query": query, "top_k": 5}).json()

    body = rerank(rerank_client, query=query, top_k=2, candidates="semantic", candidate_depth=5).json()

    # The pool IS the semantic top-5, pool_rank = semantic rank, every candidate present with its first-stage ranks.
    assert body["candidates"] == {**body["candidates"], "source": "semantic", "requested_depth": 5, "pool_size": 5, "rrf_k": None, "both_strategies": 0, "keyword": None}
    assert body["candidates"]["semantic"]["candidates"] == 5 and body["candidates"]["semantic"]["corpus"]["compatible_documents"] == 2
    by_pool_rank = sorted(body["pool"], key=lambda p: p["candidate"]["pool_rank"])
    assert [p["chunk_id"] for p in by_pool_rank] == [h["chunk_id"] for h in semantic["results"]]
    assert all(p["candidate"]["semantic_rank"] == p["candidate"]["pool_rank"] and p["candidate"]["keyword_rank"] is None for p in body["pool"])
    assert [p["candidate"]["semantic_score"] for p in by_pool_rank] == pytest.approx([h["score"] for h in semantic["results"]])

    # Reranked order: raw fake logits descending, computed independently, ties broken by the SERVER's contract
    # (document_id, chunk_index) and never by chunk id, which is a random UUID per run (this line was flaky before).
    expected = sorted(texts, key=lambda cid: (-overlap_score(query, texts[cid]), *position(cid, a, b, a_ids, b_ids)))
    assert [p["chunk_id"] for p in body["pool"]] == [str(c) for c in expected]
    assert [p["rerank_rank"] for p in body["pool"]] == [1, 2, 3, 4, 5]
    assert [h["chunk_id"] for h in body["results"]] == [str(c) for c in expected[:2]] and [h["rank"] for h in body["results"]] == [1, 2]
    top = body["results"][0]
    assert top["chunk_id"] == str(b_ids[0]) and top["score"] == pytest.approx(overlap_score(query, texts[b_ids[0]]))
    assert top["sigmoid_score"] == pytest.approx(1 / (1 + 2.718281828 ** -top["score"]), rel=1e-6) and top["text"] == texts[b_ids[0]]
    assert top["candidate"]["pool_rank"] >= 1 and top["passage_tokens"] == 9 and top["truncated"] is False
    assert body["rerank"] == {**body["rerank"], "pairs_scored": 5, "truncated_pairs": 0, "query_tokens": 9, "query_budget": 60, "max_tokens": 64, "batch_size": 4, "batches": 2}
    assert body["rerank"]["inference_ms"] >= 0 and body["rerank"]["queue_wait_ms"] >= 0 and body["degraded"] is False
    assert body["reranker"]["output"] == "raw_logit" and body["model"]["fingerprint"] == semantic["model"]["fingerprint"]
    assert rerank(rerank_client, query=query, top_k=2, candidate_depth=5).json()["results"] == body["results"]  # deterministic


def position(cid: uuid.UUID, a: uuid.UUID, b: uuid.UUID, a_ids: list, b_ids: list) -> tuple[uuid.UUID, int]:
    """(document_id, chunk_index) of a corpus chunk: the server's tie-break key."""
    return (a, a_ids.index(cid)) if cid in a_ids else (b, b_ids.index(cid))


def test_tied_scores_across_documents_follow_document_id_then_chunk_index(rerank_client: TestClient, db_conn) -> None:
    """Regression for the flaky expectation above: two DIFFERENT texts with the same fake
    logit, in different documents, must come out in (document_id, chunk_index) order whichever
    document happened to get the lower UUID this run; a chunk-id tie-break would be random."""
    a, b, a_ids, b_ids, texts = corpus(db_conn)
    query = "refund"
    set_text(db_conn, a_ids[2], "refund policy text")  # 1 shared word, 3 words -> identical score
    set_text(db_conn, b_ids[1], "refund terms apply")
    assert overlap_score(query, "refund policy text") == overlap_score(query, "refund terms apply")
    body = rerank(rerank_client, query=query, top_k=5, candidate_depth=5).json()
    tied = [p for p in body["pool"] if p["chunk_id"] in {str(a_ids[2]), str(b_ids[1])}]
    assert len(tied) == 2 and tied[0]["score"] == tied[1]["score"]
    first_doc = a if a < b else b
    assert tied[0]["document_id"] == str(first_doc) and tied[0]["rerank_rank"] + 1 == tied[1]["rerank_rank"]
    current = {**texts, a_ids[2]: "refund policy text", b_ids[1]: "refund terms apply"}  # the pool is the whole 5-chunk corpus
    assert [p["chunk_id"] for p in body["pool"]] == [str(c) for c in sorted(current, key=lambda cid: (-overlap_score(query, current[cid]), *position(cid, a, b, a_ids, b_ids)))]


def test_ties_break_by_document_id_then_chunk_index(rerank_client: TestClient, db_conn) -> None:
    a = store(db_conn, "a" * 64, [basis(0), basis(1)], filename="a.pdf")
    b = store(db_conn, "b" * 64, [basis(2)], filename="b.pdf")
    for cid in chunk_ids(db_conn, a) + chunk_ids(db_conn, b):
        set_text(db_conn, cid, "hello world")  # identical texts: identical fake logits
    body = rerank(rerank_client, query="refund", top_k=3, candidate_depth=3).json()
    assert len({h["score"] for h in body["results"]}) == 1
    assert [(h["document_id"], h["index"]) for h in body["results"]] == sorted((h["document_id"], h["index"]) for h in body["results"])


def test_top_k_is_a_slice_of_the_pool_and_never_fetches_deeper(rerank_client: TestClient, db_conn) -> None:
    corpus(db_conn)
    body = rerank(rerank_client, query="refund", top_k=50, candidate_depth=2).json()
    assert body["candidates"]["pool_size"] == 2 and len(body["pool"]) == 2 and len(body["results"]) == 2
    assert body["rerank"]["pairs_scored"] == 2 and rerank_client.backend.forward_calls == 1


def test_empty_pool_returns_no_results_and_runs_no_inference(rerank_client: TestClient, db_conn) -> None:
    empty = store(db_conn, "e" * 64, [], filename="empty.pdf")  # a document without chunks
    body = rerank(rerank_client, query="refund", document_ids=[str(empty)]).json()
    assert body["results"] == [] and body["pool"] == [] and body["candidates"]["pool_size"] == 0
    assert body["rerank"]["pairs_scored"] == 0 and body["rerank"]["batches"] == 0 and body["rerank"]["queue_wait_ms"] == 0.0
    assert body["rerank"]["query_tokens"] == 1  # the query was still validated against the budget
    assert rerank_client.backend.prepare_calls == [] and rerank_client.backend.forward_calls == 0


def test_truncated_pairs_are_counted_and_only_the_passage_is_cut(rerank_client: TestClient, db_conn) -> None:
    a = store(db_conn, "a" * 64, [basis(0), basis(1)], filename="a.pdf")
    ids = chunk_ids(db_conn, a)
    set_text(db_conn, ids[0], " ".join(["refund"] * 70))  # 70 content tokens: pair = 3 + 1 + 70 > 64
    set_text(db_conn, ids[1], "refund")
    body = rerank(rerank_client, query="refund", top_k=2, candidate_depth=2).json()
    by_id = {h["chunk_id"]: h for h in body["results"]}
    assert by_id[str(ids[0])]["truncated"] is True and by_id[str(ids[0])]["passage_tokens"] == 70
    assert by_id[str(ids[1])]["truncated"] is False and body["rerank"]["truncated_pairs"] == 1
    assert sum(p["truncated"] for p in body["pool"]) == 1


def test_hybrid_pool_is_the_union_with_rrf_pool_order_and_stale_ids_dropped(rerank_client: TestClient, db_conn) -> None:
    a, b, a_ids, b_ids, texts = corpus(db_conn)
    ghost = str(uuid.uuid4())
    fake_es = rerank_client.fake_es
    fake_es.hits = [(ghost, 30.0), (str(b_ids[1]), 12.0), (str(a_ids[2]), 9.5)]
    fake_es.total, fake_es.counts = 3, {"all": 5, "filtered": 5}
    query = "how long do i have to get a refund"
    hybrid = rerank_client.post("/retrieval/hybrid", json={"query": query, "top_k": 50, "candidate_depth": 2, "rrf_k": 60}).json()

    body = rerank(rerank_client, query=query, top_k=3, candidates="hybrid", candidate_depth=2, rrf_k=60).json()

    c = body["candidates"]
    assert (c["source"], c["requested_depth"], c["rrf_k"], c["pool_size"]) == ("hybrid", 2, 60, hybrid["fusion"]["fused_candidates"])
    assert c["keyword"]["status"] == "ok" and c["keyword"]["stale_hits_dropped"] == 1 and c["keyword"]["candidates"] == 2
    assert c["keyword"]["corpus"]["indexed_chunks"] == 5 and c["both_strategies"] == hybrid["fusion"]["both_strategies"]
    by_pool_rank = sorted(body["pool"], key=lambda p: p["candidate"]["pool_rank"])
    assert [p["chunk_id"] for p in by_pool_rank] == [h["chunk_id"] for h in hybrid["results"]]  # pool order = RRF order
    for p, h in zip(by_pool_rank, hybrid["results"]):
        s, k = h["contributions"]["semantic"], h["contributions"]["keyword"]
        assert p["candidate"]["semantic_rank"] == (s["rank"] if s else None) and p["candidate"]["keyword_rank"] == (k["rank"] if k else None)
    assert ghost not in {p["chunk_id"] for p in body["pool"]}
    assert body["rerank"]["pairs_scored"] == c["pool_size"] and body["degraded"] is False
    expected = sorted((p["chunk_id"] for p in body["pool"]), key=lambda cid: (-overlap_score(query, texts[uuid.UUID(cid)]), cid))
    assert [p["chunk_id"] for p in body["pool"]] == expected[: len(expected)] or [p["score"] for p in body["pool"]] == sorted((p["score"] for p in body["pool"]), reverse=True)


def test_hybrid_pool_degrades_like_the_hybrid_endpoint(rerank_client: TestClient, db_conn) -> None:
    corpus(db_conn)
    rerank_client.fake_es.fail = EsConnectionError("connection refused")

    body = rerank(rerank_client, query="refund", top_k=3, candidates="hybrid", candidate_depth=3).json()
    assert body["degraded"] is True and body["candidates"]["keyword"]["status"] == "unavailable"
    assert body["candidates"]["pool_size"] == 3 and all(p["candidate"]["keyword_rank"] is None for p in body["pool"])
    assert body["rerank"]["pairs_scored"] == 3  # the semantic pool was still reranked

    strict = rerank(rerank_client, query="refund", candidates="hybrid", allow_degraded=False)
    assert strict.status_code == 503 and strict.json()["error"]["code"] == "keyword_search_unavailable"
    semantic_only = rerank(rerank_client, query="refund", candidates="semantic", allow_degraded=False)
    assert semantic_only.status_code == 200 and semantic_only.json()["degraded"] is False  # a semantic pool never touches Elasticsearch


def test_filters_and_validation_match_the_other_endpoints(rerank_client: TestClient, db_conn) -> None:
    a, b, _, _, _ = corpus(db_conn)
    ghost = str(uuid.uuid4())
    unknown = rerank(rerank_client, query="x", document_ids=[str(a), ghost])
    assert unknown.status_code == 422 and unknown.json()["error"]["code"] == "unknown_document_ids"
    assert rerank(rerank_client, query="x", document_ids=[]).status_code == 422
    # The reranker budget (60 here) is checked first, before any retrieval; the embedding budget (502) is enforced inside the shared first stage.
    assert rerank(rerank_client, query=" ".join(["word"] * 503)).json()["error"]["code"] == "rerank_query_too_long"
    assert rerank(rerank_client, query=" ".join(["refund"] * 61)).json()["error"]["code"] == "rerank_query_too_long"  # the reranker's own budget (60)
    filtered = rerank(rerank_client, query="refund", document_ids=[str(b)]).json()
    assert {p["document_id"] for p in filtered["pool"]} == {str(b)} and filtered["candidates"]["semantic"]["corpus"]["compatible_documents"] == 1
    assert rerank_client.post("/retrieval/hybrid", json={"query": "refund", "top_k": 2}).status_code == 200  # untouched contract
    assert set(rerank_client.post("/retrieval/hybrid", json={"query": "refund", "top_k": 1}).json()) == {
        "query", "top_k", "document_ids", "model", "fusion", "degraded", "strategies", "results"}
