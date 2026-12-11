"""The real cross-encoder (pytest -m model): pinned identity, raw-logit output,
passage-only truncation observed on the real tokenizer, the query budget,
batch/single parity and the service's identity endpoint."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import create_app
from app.reranker import RerankerModel, RerankQueryTooLongError, sigmoid
from tests.fake_embedding import fake_model

pytestmark = pytest.mark.model

QUERY = "Can I pay off part of my loan early without a penalty?"
RELEVANT = "3.6 Prepayment and Foreclosure. Borrowers may prepay part of the outstanding principal at any time. No prepayment penalty applies to floating-rate personal loans."
IRRELEVANT = "6.2 Address Proof. A utility bill not older than three months or a rental agreement is accepted as proof of current address."


@pytest.fixture(scope="module")
def reranker() -> RerankerModel:
    return RerankerModel.load()


def test_pinned_identity_is_verified(reranker: RerankerModel) -> None:
    ident = reranker.identity
    assert ident.name == config.RERANKER_MODEL_NAME and ident.revision == config.RERANKER_MODEL_REVISION and ident.revision_verified
    assert ident.fingerprint == config.RERANKER_MODEL_FINGERPRINT and {f.path for f in ident.files} == set(config.RERANKER_MODEL_FILES)
    assert ident.max_tokens == 512 and ident.special_tokens_per_pair == 3 and ident.output == "raw_logit"
    assert reranker.query_budget == 508


def test_scores_are_raw_logits_not_probabilities(reranker: RerankerModel) -> None:
    result = reranker.score(QUERY, [RELEVANT, IRRELEVANT])
    relevant, irrelevant = result.scores
    assert relevant > irrelevant
    assert irrelevant < -1.0, irrelevant  # a sigmoid output could never be below 0: this is the raw head output
    assert all(math.isfinite(s) for s in result.scores) and result.truncated_pairs == 0
    assert 0 < sigmoid(irrelevant) < 0.01 < sigmoid(relevant) < 1
    single = reranker.score(QUERY, [RELEVANT]).scores[0]
    assert single == pytest.approx(relevant, abs=1e-3)  # batch padding does not change a pair's logit


def test_passage_only_truncation_on_the_real_tokenizer(reranker: RerankerModel) -> None:
    long_passage = " ".join(["processing fee"] * 600)
    result = reranker.score(QUERY, [long_passage, RELEVANT])
    assert result.truncated == (True, False) and result.pair_tokens[0] > 512 and result.passage_tokens[0] >= 1200
    features = reranker.backend.prepare(QUERY, [long_passage])
    row = reranker.backend.input_ids(features)[0]
    query_ids = list(reranker.tokenizer.content_ids(QUERY))
    assert len(row) == 512 and row[1 : 1 + len(query_ids)] == query_ids  # the query survived; the passage was cut


def test_query_budget_is_enforced_before_inference(reranker: RerankerModel) -> None:
    budget = reranker.query_budget
    ok = " ".join(["loan"] * budget)
    assert reranker.count_query_tokens(ok) == budget and reranker.check_query(ok) == budget
    with pytest.raises(RerankQueryTooLongError, match=f"{budget + 1} tokens; the reranker allows at most {budget}"):
        reranker.score(ok + " loan", [RELEVANT])
    result = reranker.score(ok, [RELEVANT])  # a maximal query leaves exactly one passage token
    assert result.truncated == (True,) and result.scores[0] is not None


def test_batches_match_single_pair_scores(reranker: RerankerModel) -> None:
    passages = [RELEVANT, IRRELEVANT] * 9  # 18 pairs -> 2 batches of 16 + 2
    result = reranker.score(QUERY, passages)
    assert result.batches == 2 and result.batch_size == 16
    assert np.allclose(result.scores[::2], result.scores[0], atol=1e-3) and np.allclose(result.scores[1::2], result.scores[1], atol=1e-3)


def test_reranker_info_endpoint_reports_the_real_model(reranker: RerankerModel) -> None:
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None, reranker_loader=lambda: reranker)
    with TestClient(app) as client:
        body = client.get("/retrieval/reranker").json()
    assert body["model"]["revision_verified"] is True and body["model"]["fingerprint"] == config.RERANKER_MODEL_FINGERPRINT
    assert body["limits"]["query_content_budget"] == 508 and body["limits"]["batch_size"] == 16
    assert body["model"]["library_versions"]["transformers"]
