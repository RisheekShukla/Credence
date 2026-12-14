"""POST /rag/answer end to end on the test database with the fake embedding
model, the fake reranker, a fake Elasticsearch client and a scripted fake LLM
(pytest -m db): evidence ids follow the retrieval ranks, the prompt carries
the chunk text as fenced data, citations are resolved from PostgreSQL, a
document deleted during generation is reported, an empty context never calls
the model, invalid model output and provider failures map to their status
codes, and the three strategies all feed the same pipeline."""

import uuid

import psycopg
import pytest
from elastic_transport import ConnectionError as EsConnectionError
from fastapi.testclient import TestClient

from app import api
from app.keyword_index import KeywordIndex
from app.llm import LLMProviderError, LLMQuotaError, LLMTimeoutError
from app.main import create_app
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM, answer
from tests.fake_reranker import fake_reranker
from tests.test_keyword_search import FakeSearchClient
from tests.test_keyword_search_db import INDEX, chunk_ids
from tests.test_retrieval import basis, store

pytestmark = pytest.mark.db

QUESTION = "how long do i have to get a refund"


@pytest.fixture
def rag_client(db_url: str, db_conn: psycopg.Connection):
    fake_es = FakeSearchClient()
    model, _ = fake_model(dim=384, max_tokens=512)
    llm = FakeLLM()
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex(fake_es, INDEX),
                     reranker_loader=lambda: fake_reranker(max_tokens=64, batch_size=4)[0], llm_loader=lambda: llm)
    with TestClient(app, client=LOOPBACK_CLIENT) as client:
        client.llm, client.fake_es = llm, fake_es
        yield client


def corpus(conn: psycopg.Connection):
    a = store(conn, "a" * 64, [basis(0), basis(1), basis(2)], filename="a.pdf")
    b = store(conn, "b" * 64, [basis(3), basis(4)], filename="b.pdf")
    a_ids, b_ids = chunk_ids(conn, a), chunk_ids(conn, b)
    texts = {a_ids[0]: "the cat sat on the mat", a_ids[1]: "refunds are allowed within thirty days", a_ids[2]: "sale items excluded",
             b_ids[0]: "how long do i have to get a refund", b_ids[1]: "hello world"}
    for cid, text in texts.items():
        conn.execute("UPDATE document_chunks SET text = %s WHERE id = %s", (text, cid))
    return a, b, a_ids, b_ids, texts


def ask(client: TestClient, **body):
    return client.post("/rag/answer", json={"question": QUESTION, **body})


def test_answer_is_grounded_in_the_semantic_top_k_and_citations_are_resolved_from_postgres(rag_client: TestClient, db_conn) -> None:
    a, b, a_ids, b_ids, texts = corpus(db_conn)
    semantic = rag_client.post("/retrieval/search", json={"query": QUESTION, "top_k": 5}).json()["results"]
    rank_of = {h["text"]: h["rank"] for h in semantic}
    refund, sale = f"E{rank_of['refunds are allowed within thirty days']}", f"E{rank_of['sale items excluded']}"
    rag_client.llm.responses.append(answer(text=f"You have thirty days [{refund}]; sale items are excluded [{sale}].",
                                           citations=[{"evidence_id": refund, "quote": "within thirty days"}]))

    r = ask(rag_client, top_k=5)
    assert r.status_code == 200, r.text
    body = r.json()

    # Evidence ids = retrieval ranks; the prompt carried every chunk text as fenced data and the question separately.
    assert [e["evidence_id"] for e in body["evidence"]] == ["E1", "E2", "E3", "E4", "E5"] and [e["chunk_id"] for e in body["evidence"]] == [h["chunk_id"] for h in semantic]
    [call] = rag_client.llm.calls
    prompt = call["prompt"]
    for h in semantic:
        assert h["text"] in prompt.evidence
    assert prompt.question == f"QUESTION:\n{QUESTION}" and QUESTION not in prompt.system and call["schema"]["required"] == ["status", "answer", "citations", "missing_information", "conflicts"]
    assert call["max_output_tokens"] == api.LLM_MAX_OUTPUT_TOKENS

    # Validated answer: structured citation (quote verified) + inline-only citation; metadata from PostgreSQL, not from the model.
    assert body["status"] == "answered" and body["answer"].startswith("You have thirty days")
    by_id = {c["evidence_id"]: c for c in body["citations"]}
    c_refund, c_sale = by_id[refund], by_id[sale]
    assert (c_refund["source"], c_refund["quote_verified"], c_refund["resolved"]) == ("both", True, True)
    assert (c_sale["source"], c_sale["quote"], c_sale["quote_verified"]) == ("inline", None, None)
    hit_refund = semantic[int(refund[1:]) - 1]
    assert c_refund["chunk_id"] == hit_refund["chunk_id"] == str(a_ids[1]) and c_refund["document"] == {"filename": "a.pdf", "sha256": hit_refund["document"]["sha256"]}
    assert c_refund["rank"] == hit_refund["rank"] and c_refund["score"] == pytest.approx(hit_refund["score"]) and c_refund["index"] == hit_refund["index"]
    v = body["verification"]
    assert v == {**v, "model_status": "answered", "citations_supplied": 1, "citations_valid": 1, "citations_invalid": [], "inline_references": [refund, sale],
                 "inline_invalid": [], "quotes_checked": 1, "quotes_verified": 1, "quotes_unverified": [], "downgraded": False, "faithfulness": "not_verified"}
    assert {e["evidence_id"] for e in body["evidence"] if e["cited"]} == {refund, sale} and all(e["included"] for e in body["evidence"])
    assert body["context"] == {**body["context"], "retrieved": 5, "included": 5, "omitted": 0}
    assert body["context"]["estimate"]["total"] <= body["context"]["estimate"]["budget_tokens"]
    assert body["retrieval"] == {**body["retrieval"], "strategy": "semantic", "top_k": 5, "returned": 5, "degraded": False} and body["retrieval"]["query_token_count"] > 0
    assert body["generation"]["provider"] == "fake" and body["generation"]["usage"]["prompt_tokens"] > 100 and body["generation"]["finish_reason"] == "STOP"
    t = body["timings_ms"]
    assert t["total"] >= t["retrieval"] + t["context"] + t["generation"] and t["generation_queue"] >= 0
    assert all(e["text"] is None for e in body["evidence"])  # chunk text is not returned unless asked for

    rag_client.llm.responses.append(answer(text=f"You have thirty days [{refund}].", citations=[{"evidence_id": refund, "quote": None}]))
    with_text = ask(rag_client, include_evidence_text=True).json()
    assert [e["text"] for e in with_text["evidence"]] == [h["text"] for h in semantic[:5]]  # the exact chunk text, in evidence order


def test_a_document_deleted_during_generation_is_reported_not_invented(rag_client: TestClient, db_conn, db_url) -> None:
    a, b, a_ids, b_ids, texts = corpus(db_conn)

    def delete_then_answer(prompt):
        with psycopg.connect(db_url, autocommit=True) as conn:
            conn.execute("DELETE FROM documents WHERE id = %s", (b,))
        return answer(text="Thirty days [E1] [E2].", citations=[{"evidence_id": "E1", "quote": None}])

    rag_client.llm.responses.append(delete_then_answer)
    body = ask(rag_client, top_k=2).json()

    assert body["status"] == "answered"
    by_id = {c["evidence_id"]: c for c in body["citations"]}
    gone = [c for c in body["citations"] if str(c["document_id"]) == str(b)]
    assert gone and all(c["resolved"] is False and c["document"] is None for c in gone)
    kept = [c for c in body["citations"] if str(c["document_id"]) == str(a)]
    assert all(c["resolved"] is True and c["document"]["filename"] == "a.pdf" for c in kept)
    assert set(by_id) == {"E1", "E2"}  # the evidence shown to the model is still described (ranks, pages, headings)
    v = body["verification"]
    assert v["citations_unresolved"] == sorted(c["evidence_id"] for c in gone) and v["citations_resolved"] == len(kept)
    assert v["citations_valid"] == 1 and v["inline_invalid"] == []  # validity (the model cited what it was shown) is separate from availability
    for c in gone:  # described from the evidence the model saw, never from a different row
        assert c["page_start"] >= 1 and c["chunk_id"] in {str(i) for i in b_ids}


def test_invalid_references_and_leaky_insufficient_status_are_not_returned(rag_client: TestClient, db_conn) -> None:
    corpus(db_conn)
    rag_client.llm.responses.append(answer(text="Thirty days [E9].", citations=[{"evidence_id": "E1", "quote": None}]))
    body = ask(rag_client, top_k=2).json()
    assert body["status"] == "insufficient_evidence" and body["answer"] is None and body["citations"] == []
    assert body["verification"]["downgraded"] is True and body["verification"]["downgraded_reason"] == "invalid_citations" and body["verification"]["inline_invalid"] == ["E9"]

    rag_client.llm.responses.append(answer("insufficient_evidence", text="Secretly: thirty days.", citations=[{"evidence_id": "E1", "quote": None}], missing="not in the policy"))
    body = ask(rag_client, top_k=2).json()
    assert body["status"] == "insufficient_evidence" and body["answer"] is None and body["citations"] == [] and body["missing_information"] == "not in the policy"
    assert body["verification"]["fields_dropped"] == ["answer", "citations"] and body["verification"]["downgraded"] is False


def test_reported_conflicts_reach_the_response_with_an_adjusted_status(rag_client: TestClient, db_conn) -> None:
    """End to end through the endpoint: a model output that lists two evidence blocks as
    conflicting comes back as partially_answered with the conflict, the reviewer note and
    the adjustment recorded; the cited chunks are still resolved from the database."""
    corpus(db_conn)
    scripted = answer(text="E1 allows thirty days [E1]; E2 allows fourteen [E2].", citations=[{"evidence_id": "E1", "quote": None}, {"evidence_id": "E2", "quote": None}])
    scripted["conflicts"] = [{"evidence_ids": ["E2", "E1"], "description": "The refund window differs."}]
    rag_client.llm.responses.append(scripted)
    body = ask(rag_client, top_k=2).json()
    assert body["status"] == "partially_answered" and body["answer"] == scripted["answer"]
    assert body["conflicts"] == [{"evidence_ids": ["E1", "E2"], "description": "The refund window differs."}]
    assert "human reviewer must determine" in body["missing_information"] and "E1, E2" in body["missing_information"]
    v = body["verification"]
    assert v["model_status"] == "answered" and v["status_adjusted"] is True and v["status_adjusted_reason"] == "conflicting_evidence"
    assert (v["conflicts_reported"], v["conflicts_invalid"], v["conflicts_dropped"], v["downgraded"]) == (1, [], 0, False)
    assert [c["evidence_id"] for c in body["citations"]] == ["E1", "E2"] and all(c["resolved"] for c in body["citations"])

    rag_client.llm.responses.append(answer(text="Thirty days [E1].", citations=[{"evidence_id": "E1", "quote": None}]))
    assert ask(rag_client, top_k=2).json()["conflicts"] == []  # no conflict reported: the field is an empty list, status untouched


def test_empty_context_never_calls_the_model(rag_client: TestClient, db_conn, monkeypatch) -> None:
    a, b, *_ = corpus(db_conn)
    empty = store(db_conn, "c" * 64, [], filename="empty.pdf")  # a document with no chunks
    body = ask(rag_client, document_ids=[str(empty)]).json()
    assert body["status"] == "insufficient_evidence" and body["generation"] is None and body["verification"] is None
    assert body["evidence"] == [] and body["retrieval"]["returned"] == 0 and "No evidence" in body["missing_information"]

    from app import rag as rag_module  # a budget so small that no chunk fits: the handler must short-circuit

    original = rag_module.build_context
    monkeypatch.setattr(api, "build_context", lambda hits, **kw: original(hits, budget=10, **kw))
    body = ask(rag_client, top_k=3).json()
    assert body["status"] == "insufficient_evidence" and body["generation"] is None and body["context"] == {**body["context"], "retrieved": 3, "included": 0, "omitted": 3}
    assert all(e["evidence_id"] is None and e["included"] is False for e in body["evidence"]) and "context budget" in body["missing_information"]
    assert rag_client.llm.calls == []


@pytest.mark.parametrize(
    "scripted, status, code, retry_after",
    [
        ("this is not json", 502, "llm_invalid_response", None),
        ('{"status": "answered", "answer": 5}', 502, "llm_invalid_response", None),
        (LLMTimeoutError("slow"), 504, "llm_timeout", None),
        (LLMQuotaError("429"), 503, "llm_quota_exceeded", "30"),
        (LLMProviderError("boom with secret detail"), 502, "llm_provider_error", None),
    ],
)
def test_bad_output_and_provider_failures_map_to_fixed_safe_errors(rag_client: TestClient, db_conn, scripted, status, code, retry_after) -> None:
    corpus(db_conn)
    rag_client.llm.responses.append(scripted)
    r = ask(rag_client, top_k=2)
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert "secret" not in r.text and "refund" not in r.json()["error"]["message"]
    assert r.headers.get("retry-after") == retry_after
    assert rag_client.get("/rag/status").json()["in_flight"] == 0


def test_hybrid_and_rerank_strategies_feed_the_same_pipeline(rag_client: TestClient, db_conn) -> None:
    corpus(db_conn)
    rag_client.fake_es.fail = EsConnectionError("down")  # keyword side unavailable: hybrid degrades, rerank over the semantic pool does not care
    rag_client.llm.responses += [answer(text="Thirty days [E1].")] * 2

    hybrid = ask(rag_client, strategy="hybrid", top_k=2).json()
    assert hybrid["status"] == "answered" and hybrid["retrieval"] == {**hybrid["retrieval"], "strategy": "hybrid", "degraded": True, "returned": 2}
    rerank = ask(rag_client, strategy="rerank", top_k=2).json()
    assert rerank["status"] == "answered" and rerank["retrieval"] == {**rerank["retrieval"], "strategy": "rerank", "degraded": False, "returned": 2}
    rerank_hits = rag_client.post("/retrieval/rerank", json={"query": QUESTION, "top_k": 2, "candidates": "semantic"}).json()["results"]
    assert [e["chunk_id"] for e in rerank["evidence"]] == [h["chunk_id"] for h in rerank_hits] and rerank["evidence"][0]["score"] == pytest.approx(rerank_hits[0]["score"])
    assert len(rag_client.llm.calls) == 2
    # The existing retrieval endpoints are unchanged by the RAG layer.
    assert rag_client.post("/retrieval/search", json={"query": QUESTION, "top_k": 1}).status_code == 200
