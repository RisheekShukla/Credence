"""DatabasePolicySource on the test database: the real embed → SQL path, scoped to the committed policy corpus.

The fake 384-dimension model makes the ranking meaningless, so these tests assert scoping and shape, not
relevance: only documents whose PDF sha256 is one of data/synthetic/corpus/pdf/*.pdf are ever searched, an
upload that is not part of the corpus never appears, and an empty corpus is a tool error, not an empty answer."""

import pytest

from app import config
from app.agent.policy import PolicyUnavailableError, corpus_sha256s
from tests.test_persistence import policy_pdf

pytestmark = pytest.mark.db


def ingest(client, pdf: bytes, name: str) -> dict:
    r = client.post("/documents/ingest", files={"file": (name, pdf, "application/pdf")})
    assert r.status_code in (200, 201), r.text
    return r.json()


def test_lookup_searches_only_the_policy_corpus(db_client) -> None:
    other = ingest(db_client, policy_pdf(), "not_policy.pdf")
    corpus = [ingest(db_client, p.read_bytes(), p.name) for p in sorted(config.AGENT_POLICY_CORPUS_DIR.glob("*.pdf"))]
    corpus_ids = {d["document_id"] for d in corpus}
    assert len(corpus_ids) == config.AGENT_POLICY_EXPECTED_DOCUMENTS and other["document_id"] not in corpus_ids

    source = db_client.app.state.policy_source
    assert source is not None, "a configured database gives the agent a policy source"
    hits = source.search("salaried income documentation", 50)
    assert (hits.documents_found, hits.documents_expected) == (8, 8)
    assert hits.chunks and {str(c.document_id) for c in hits.chunks} <= corpus_ids, "the other upload is never searched"
    assert hits.candidate_chunks == sum(d["chunk_count"] for d in corpus) and len(hits.chunks) == min(50, hits.candidate_chunks)
    assert all(c.headings and c.filename.endswith(".pdf") and -1.0 <= c.score <= 1.0 for c in hits.chunks)
    assert [c.score for c in hits.chunks] == sorted((c.score for c in hits.chunks), reverse=True)
    assert hits.query_tokens and hits.query_tokens > 0
    assert len(source.search("salaried income", 3).chunks) == 3


def test_empty_corpus_is_unavailable_not_empty(db_client) -> None:
    ingest(db_client, policy_pdf(), "not_policy.pdf")
    with pytest.raises(PolicyUnavailableError) as err:
        db_client.app.state.policy_source.search("salaried income", 3)
    assert err.value.code == "policy_corpus_unavailable"


def test_corpus_hashes_are_the_committed_pdfs() -> None:
    hashes = corpus_sha256s()
    assert len(hashes) == config.AGENT_POLICY_EXPECTED_DOCUMENTS == len(set(hashes))
