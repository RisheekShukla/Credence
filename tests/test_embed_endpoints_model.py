"""Embedding endpoints with the real model (pytest -m model). The app loads
BAAI/bge-small-en-v1.5 once for the module through the normal lifespan path."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import create_app
from tests.pdf_builders import build_pdf, sectioned_page
from tests.test_chunking_tokens_model import POLICY_PROSE, RATE_ROWS

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(database=None, elasticsearch=None)) as c:  # real EmbeddingModel.load via lifespan
        yield c


@pytest.fixture(scope="module")
def policy_pdf() -> bytes:
    return build_pdf(
        sectioned_page(("1. Income Requirements", 18), (POLICY_PROSE, 10)),
        sectioned_page(("2. Rate Table", 18), ("\n".join(RATE_ROWS), 9)),
    )


def test_model_info_reports_the_verified_pinned_model(client) -> None:
    body = client.get("/embeddings/model").json()

    assert body["model"]["name"] == config.EMBEDDING_MODEL_NAME
    assert body["model"]["revision"] == config.EMBEDDING_MODEL_REVISION
    assert body["model"]["revision_verified"] is True
    assert body["model"]["fingerprint"] == config.EMBEDDING_MODEL_FINGERPRINT
    assert body["model"]["dimension"] == 384
    assert body["limits"] == {
        "passage_content_budget": 510,
        "query_content_budget": 502,
        "batch_size": 32,
        "chunking_defaults": {"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50},
    }


def test_embed_policy_pdf_and_rank_chunks_for_a_query(client, policy_pdf) -> None:
    response = client.post(
        "/documents/embed", files={"file": ("policy.pdf", policy_pdf, "application/pdf")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    chunks = body["chunks"]
    assert len(chunks) >= 3
    assert body["model"]["revision_verified"] is True

    tokenizer = client.app.state.embedder.tokenizer
    for chunk in chunks:
        assert len(chunk["embedding"]) == 384
        assert math.isclose(float(np.linalg.norm(chunk["embedding"])), 1.0, abs_tol=1e-3)
        assert chunk["token_count"] == tokenizer.count(chunk["text"]) <= 480

    query = client.post(
        "/embeddings/query",
        json={"query": "What income proof must a self-employed applicant provide?"},
    ).json()
    assert len(query["embedding"]) == 384
    q = np.array(query["embedding"])
    scores = [float(np.array(c["embedding"]) @ q) for c in chunks]
    best = chunks[int(np.argmax(scores))]
    assert best["page_start"] == 1  # the prose section, not the rate table
    assert "Self-employed" in best["text"]


def test_query_token_count_includes_instruction(client) -> None:
    body = client.post("/embeddings/query", json={"query": "word"}).json()

    assert body["token_count"] == 11  # [CLS] + 8 instruction + 1 + [SEP]
