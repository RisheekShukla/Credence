"""POST /retrieval/hybrid end to end against the real Elasticsearch node and
the test database (pytest -m es): a chunk found by both strategies carries
both contributions, and the fused order follows the rank arithmetic."""

import pytest
from fastapi.testclient import TestClient

from app.keyword_index import KeywordIndex
from app.main import create_app
from scripts import index_chunks as script
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.test_keyword_index_es import es, ids_of, policy_corpus, resolve_test_index  # noqa: F401  (fixture)

pytestmark = pytest.mark.es


def test_hybrid_end_to_end_fuses_real_bm25_ranks_with_the_semantic_ranks(es, db_url, db_conn) -> None:
    client, index = es
    fees, kyc = policy_corpus(db_conn)
    script.ensure_index(client, index, recreate=False)
    script.index_chunks(db_conn, client, index, None, batch_size=500)
    url, _ = resolve_test_index()
    model, _ = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex.connect(url, index))

    with TestClient(app, client=LOOPBACK_CLIENT) as http:
        semantic = http.post("/retrieval/search", json={"query": "processing fee", "top_k": 20}).json()
        keyword = http.post("/retrieval/keyword", json={"query": "processing fee", "top_k": 20}).json()
        body = http.post("/retrieval/hybrid", json={"query": "processing fee", "top_k": 5, "candidate_depth": 20}).json()

    fee_chunk = ids_of(db_conn, fees)[1]
    sem_rank = next(h["rank"] for h in semantic["results"] if h["chunk_id"] == fee_chunk)
    assert [h["chunk_id"] for h in keyword["results"]] == [fee_chunk]  # BM25 matches only the 3.2 chunk
    hit = next(h for h in body["results"] if h["chunk_id"] == fee_chunk)
    assert hit["contributions"]["keyword"] == {"rank": 1, "score": pytest.approx(keyword["results"][0]["score"]), "rrf": pytest.approx(1 / 61)}
    assert hit["contributions"]["semantic"]["rank"] == sem_rank and hit["score"] == pytest.approx(1 / 61 + 1 / (60 + sem_rank))
    assert hit["rank"] == 1  # the only chunk returned by both strategies outranks every semantic-only one (max 1/61)
    assert body["fusion"]["both_strategies"] == 1 and body["fusion"]["fused_candidates"] == 3 and body["degraded"] is False
    kw = body["strategies"]["keyword"]
    assert kw["status"] == "ok" and kw["candidates"] == 1 and kw["corpus"]["indexed_chunks"] == kw["corpus"]["stored_chunks"] == 3
    assert body["strategies"]["semantic"]["candidates"] == 3 and hit["text"].startswith("A processing fee")
