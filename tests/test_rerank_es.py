"""POST /retrieval/rerank with a hybrid pool end to end against the real
Elasticsearch node and the test database (pytest -m es), with the fake
reranker: the pool is the union of the two first stages and every pool entry
carries its real BM25 and cosine ranks."""

import pytest
from fastapi.testclient import TestClient

from app.keyword_index import KeywordIndex
from app.main import create_app
from scripts import index_chunks as script
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_reranker import fake_reranker
from tests.test_keyword_index_es import es, ids_of, policy_corpus, resolve_test_index  # noqa: F401  (fixture)

pytestmark = pytest.mark.es


def test_hybrid_pool_rerank_end_to_end(es, db_url, db_conn) -> None:
    client, index = es
    fees, kyc = policy_corpus(db_conn)
    script.ensure_index(client, index, recreate=False)
    script.index_chunks(db_conn, client, index, None, batch_size=500)
    url, _ = resolve_test_index()
    model, _ = fake_model(dim=384, max_tokens=512)
    reranker, backend = fake_reranker(max_tokens=128)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex.connect(url, index), reranker_loader=lambda: reranker)

    with TestClient(app, client=LOOPBACK_CLIENT) as http:
        hybrid = http.post("/retrieval/hybrid", json={"query": "processing fee", "top_k": 50, "candidate_depth": 2}).json()
        body = http.post("/retrieval/rerank", json={"query": "processing fee", "top_k": 3, "candidates": "hybrid", "candidate_depth": 2}).json()

    fee_chunk = ids_of(db_conn, fees)[1]
    assert body["candidates"]["pool_size"] == hybrid["fusion"]["fused_candidates"] and body["degraded"] is False
    assert body["candidates"]["keyword"]["status"] == "ok" and body["candidates"]["keyword"]["corpus"]["indexed_chunks"] == 3
    entry = next(p for p in body["pool"] if p["chunk_id"] == fee_chunk)
    assert entry["candidate"]["keyword_rank"] == 1 and entry["candidate"]["keyword_score"] > 0  # the only BM25 match
    assert entry["candidate"]["semantic_rank"] is not None
    assert body["results"][0]["chunk_id"] == fee_chunk  # the fake reranker scores shared words: "processing fee" wins
    assert body["rerank"]["pairs_scored"] == len(body["pool"]) and backend.forward_calls == 1
